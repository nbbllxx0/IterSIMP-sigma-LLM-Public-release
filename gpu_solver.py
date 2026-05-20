"""
gpu_solver.py
-------------
Linear solver wrapper for AutoSIMP topology optimisation.

IMPORTANT — GPU ACCELERATION NOTE:
    GPU sparse direct solvers (cuSOLVER) are only faster than scipy spsolve
    for problems with >200k DOF. Our benchmark problems (8k-38k DOF) are in
    the range where scipy spsolve (SuiteSparse CHOLMOD) is already optimal.
    
    Benchmark results on RTX 4090:
        n=36k DOF:  spsolve=0.15s  PyAMG=0.20s  cuSOLVER=0.99s
    
    Conclusion: DO NOT USE --gpu for this paper's problem sizes.
    scipy spsolve is the correct default. The GPU path is provided for
    future use with larger meshes (>200k elements, >600k DOF).

    For this paper:
        - 2D problems (3-7k DOF): spsolve in <0.05s — no bottleneck
        - 3D problems (10-40k DOF): spsolve in 0.1-1.2s — 15-40 min total
        - Total benchmark runtime: ~55 min (LLM) + ~55 min (ablation)

Integration (if you still want to try GPU for larger meshes):
    from gpu_solver import patch_solver
    patch_solver()   # patches _AMGSolver.solve in pub_simp_solver
    from design_iterator import design_iterate

Usage:
    python gpu_solver.py --test
    python gpu_solver.py --benchmark --n 36000
    python gpu_solver.py --info
"""

from __future__ import annotations
import os
import numpy as np
from scipy.sparse import csc_matrix, csr_matrix
from scipy.sparse.linalg import spsolve
import time

# ── Backend detection ────────────────────────────────────────────────────────

_CUPY_AVAILABLE  = False
_PYAMG_AVAILABLE = False
_gpu_name        = "none"
_CUPY_PROBE_ENABLED = os.environ.get("AUTOSIMP_ENABLE_CUPY", "").lower() in {"1", "true", "yes"}

if _CUPY_PROBE_ENABLED:
    try:
        import cupy as cp
        import cupyx.scipy.sparse as cpsp
        import cupyx.scipy.sparse.linalg as cpspla
        _CUPY_AVAILABLE = True
        _gpu_name = cp.cuda.runtime.getDeviceProperties(0)["name"].decode()
        # Pre-warm JIT only when explicitly requested.  On some Windows/CUDA
        # environments this probe can hang, so CPU benchmark imports must not
        # touch CuPy by default.
        _w = cp.zeros(10, dtype=cp.float64) + 1.0
        cp.cuda.Stream.null.synchronize()
        del _w
    except Exception:
        pass

try:
    import pyamg
    _PYAMG_AVAILABLE = True
except ImportError:
    pass


def backend_info() -> str:
    parts = []
    if _CUPY_AVAILABLE: parts.append(f"CuPy ({_gpu_name})")
    if _PYAMG_AVAILABLE: parts.append("PyAMG")
    parts.append("scipy spsolve")
    return " | ".join(parts) + "  [default: spsolve]"


# ── Core solve ───────────────────────────────────────────────────────────────

def gpu_solve(
    K,
    F: np.ndarray,
    tol: float = 1e-5,
    maxiter: int = 800,
    verbose: bool = False,
    force_gpu: bool = False,
) -> np.ndarray:
    """
    Solve K x = F.

    Default: scipy spsolve (fastest for <200k DOF problems).
    Set force_gpu=True only for problems with >200k DOF.
    """
    ndof = K.shape[0]
    t0 = time.time()

    if force_gpu and _CUPY_AVAILABLE:
        x = _solve_cusolver(K, F)
        backend = "cuSOLVER"
    else:
        # scipy spsolve: SuiteSparse CHOLMOD, optimal for <200k DOF
        x = spsolve(csc_matrix(K), F)
        backend = "spsolve"

    if verbose:
        print(f"[gpu_solve] {backend}  ndof={ndof:,}  t={time.time()-t0:.3f}s")
    return x


def _solve_cusolver(K, F: np.ndarray) -> np.ndarray:
    """cuSOLVER direct sparse Cholesky — only faster above ~200k DOF."""
    try:
        K_csr = csr_matrix(K)
        K_gpu = cpsp.csc_matrix(
            (cp.asarray(K_csr.data),
             cp.asarray(K_csr.indices),
             cp.asarray(K_csr.indptr)),
            shape=K_csr.shape)
        F_gpu = cp.asarray(F)
        x_gpu = cpspla.spsolve(K_gpu, F_gpu)
        cp.cuda.Stream.null.synchronize()
        return cp.asnumpy(x_gpu)
    except Exception:
        return spsolve(csc_matrix(K), F)


# Solver patch

def patch_solver(verbose: bool = True, force_gpu: bool = False) -> None:
    """
    Patch pub_simp_solver._AMGSolver to use this module's gpu_solve.

    For reported-result problem sizes, this defaults to scipy spsolve (same as the
    existing solver but without the PyAMG overhead).

    Set force_gpu=True only if your problems have >200k DOF.

    Usage:
        from gpu_solver import patch_solver
        patch_solver()          # CPU spsolve (default, fastest for our sizes)
        patch_solver(force_gpu=True)  # GPU cuSOLVER (only for >200k DOF)
    """
    try:
        import pub_simp_solver as _pss
        import numpy as _np
        from scipy.sparse import csc_matrix as _csc

        def _patched_amg_solve(self, K_csc, F, free, E_e, ndof):
            U = _np.zeros(ndof)
            Kff = K_csc[free][:, free]
            Ff  = F[free]
            U[free] = gpu_solve(Kff, Ff,
                                 tol=self.cg_tol,
                                 maxiter=self.cg_maxiter,
                                 force_gpu=force_gpu,
                                 verbose=False)
            return U

        _pss._AMGSolver.solve = _patched_amg_solve
        # Also patch module-level spsolve fallback
        _pss.spsolve = lambda K, F: gpu_solve(_csc(K), F, force_gpu=force_gpu)

        mode = "cuSOLVER (GPU)" if force_gpu and _CUPY_AVAILABLE else "spsolve (CPU)"
        if verbose:
            print(f"[gpu_solver] Patched pub_simp_solver → {mode}")
            if force_gpu and not _CUPY_AVAILABLE:
                print("[gpu_solver] WARNING: CuPy not available, using spsolve")

    except ImportError:
        if verbose:
            print("[gpu_solver] pub_simp_solver not found — patch skipped")
    except Exception as e:
        if verbose:
            print(f"[gpu_solver] Patch failed: {e}")


# ── Test / benchmark ─────────────────────────────────────────────────────────

def _make_fea_matrix(n: int):
    """2D structured FEA-like stiffness matrix (Poisson on grid)."""
    from scipy.sparse import lil_matrix
    nx = int(n**0.5); ny = n // nx; N = nx * ny
    K = lil_matrix((N, N))
    for j in range(ny):
        for i in range(nx):
            idx = j*nx + i
            K[idx, idx] = 4.0
            if i > 0:      K[idx, idx-1]  = -1.0
            if i < nx-1:   K[idx, idx+1]  = -1.0
            if j > 0:      K[idx, idx-nx] = -1.0
            if j < ny-1:   K[idx, idx+nx] = -1.0
    return K.tocsc(), np.ones(N)


def _run_test():
    print(f"gpu_solver — {backend_info()}")
    for n in [1000, 5000, 20000]:
        K, F = _make_fea_matrix(n)
        t0 = time.time()
        x = gpu_solve(K, F)
        elapsed = time.time() - t0
        residual = float(np.linalg.norm(K @ x - F) / np.linalg.norm(F))
        status = "PASS" if residual < 1e-8 else "FAIL"
        print(f"  n={n:>6,}  t={elapsed:.3f}s  residual={residual:.2e}  {status}")
    print("Test complete.")


def _run_benchmark(n: int):
    print(f"gpu_solver benchmark — n={n:,}")
    print(f"Note: GPU wins only above ~200k DOF. For <40k DOF, spsolve is fastest.")
    print()
    K, F = _make_fea_matrix(n)

    t0 = time.time()
    x1 = spsolve(K, F)
    t_sp = time.time() - t0
    r1 = np.linalg.norm(K @ x1 - F) / np.linalg.norm(F)
    print(f"  scipy spsolve:      {t_sp:.3f}s  residual={r1:.2e}  (baseline)")

    if _PYAMG_AVAILABLE:
        K_csr = csr_matrix(K)
        ml = pyamg.smoothed_aggregation_solver(K_csr)
        from scipy.sparse.linalg import cg
        t0 = time.time()
        x2, _ = cg(K_csr, F, M=ml.aspreconditioner(), tol=1e-5, maxiter=800, rtol=1e-5)
        t_amg = time.time() - t0
        sp = t_sp / t_amg
        print(f"  PyAMG + CG:         {t_amg:.3f}s  ({sp:.1f}x vs spsolve)")

    if _CUPY_AVAILABLE:
        t0 = time.time()
        x3 = _solve_cusolver(K, F)
        t_gpu = time.time() - t0
        sp = t_sp / t_gpu
        r3 = np.linalg.norm(K @ x3 - F) / np.linalg.norm(F)
        print(f"  cuSOLVER (GPU):     {t_gpu:.3f}s  ({sp:.1f}x vs spsolve)  residual={r3:.2e}")
        if t_gpu > t_sp:
            print(f"  → GPU slower: problem too small. GPU wins above ~200k DOF.")

    print()
    print("Benchmark complete.")
    print(f"Recommendation: use spsolve for n<200k, cuSOLVER for n>200k.")


# ── Stress field computation ─────────────────────────────────────────────────

# 2D plane stress B-matrix for a bilinear quad element (2×2 Gauss quadrature).
# Each element has 8 DOFs. We evaluate at the element centroid (xi=eta=0),
# which gives the mean stress — adequate for identifying stress concentrations.

def _gauss_B_matrix(x_e: np.ndarray, y_e: np.ndarray) -> np.ndarray:
    """
    Compute the strain-displacement matrix B at centroid (xi=eta=0)
    for a 4-node bilinear quad element.

    Parameters
    ----------
    x_e : (4,) node x-coordinates in element order [0:BL, 1:BR, 2:TR, 3:TL]
    y_e : (4,) node y-coordinates

    Returns
    -------
    B : (3, 8) strain-displacement matrix  [eps_xx; eps_yy; gamma_xy] = B @ u_e
    """
    xi, eta = 0.0, 0.0
    # Shape function derivatives w.r.t. (xi, eta)
    dN_dxi  = 0.25 * np.array([-(1-eta),  (1-eta), (1+eta), -(1+eta)])
    dN_deta = 0.25 * np.array([-(1-xi),  -(1+xi),  (1+xi),   (1-xi)])
    # Jacobian
    J = np.array([[dN_dxi @ x_e,  dN_dxi @ y_e],
                  [dN_deta @ x_e, dN_deta @ y_e]])
    Jinv = np.linalg.inv(J)
    dN_dx = Jinv[0, 0] * dN_dxi + Jinv[0, 1] * dN_deta
    dN_dy = Jinv[1, 0] * dN_dxi + Jinv[1, 1] * dN_deta
    # Assemble B (3×8): DOF order [u0,v0, u1,v1, u2,v2, u3,v3]
    B = np.zeros((3, 8))
    for k in range(4):
        B[0, 2*k]   = dN_dx[k]
        B[1, 2*k+1] = dN_dy[k]
        B[2, 2*k]   = dN_dy[k]
        B[2, 2*k+1] = dN_dx[k]
    return B


def solve_for_displacements(
    rho: np.ndarray,
    nelx: int,
    nely: int,
    free: np.ndarray,
    F: np.ndarray,
    E0: float = 1.0,
    Emin: float = 1e-9,
    penal: float = 3.0,
) -> np.ndarray:
    """
    Reconstruct the global stiffness matrix from rho_final and solve K U = F
    for the displacement field U. This is one cheap FEA pass (same cost as a
    single solver iteration) needed to extract U after run_simp() completes,
    since pub_simp_solver does not return U in its result dict.

    Parameters
    ----------
    rho   : (nelx*nely,) final density field (rho_final from run_simp)
    nelx, nely : mesh dimensions
    free  : free DOF indices (from bc_generator / generate_bc)
    F     : global force vector  (ndof,)
    E0, Emin, penal : SIMP parameters (use penal=3.0 for post-solve stress)

    Returns
    -------
    U : (ndof,) displacement vector, zeros at fixed DOFs
    """
    try:
        from pub_simp_solver import (
            _edof_table_2d, _build_sparse_indices, KE_UNIT_2D,
        )
    except ImportError as e:
        raise ImportError(
            "solve_for_displacements requires pub_simp_solver.py on sys.path"
        ) from e

    ndof = 2 * (nelx + 1) * (nely + 1)
    edof = _edof_table_2d(nelx, nely)
    row_idx, col_idx = _build_sparse_indices(edof)

    # SIMP-penalized element stiffnesses
    E_e = Emin + (E0 - Emin) * rho ** penal
    KE_vals = (E_e[:, None] * KE_UNIT_2D.ravel()[None, :]).ravel()
    K = csc_matrix((KE_vals, (row_idx, col_idx)), shape=(ndof, ndof))

    U = np.zeros(ndof)
    U[free] = spsolve(K[free][:, free], F[free])
    return U


def compute_stress_field(
    U: np.ndarray,
    rho: np.ndarray,
    nelx: int,
    nely: int,
    E0: float = 1.0,
    nu: float = 0.3,
    Emin: float = 1e-9,
    penal: float = 3.0,
) -> np.ndarray:
    """
    Compute element von Mises stress from displacement field U.

    Uses SIMP-penalized modulus: E_e = Emin + rho_e^penal * (E0 - Emin).
    Evaluates strains at element centroid via the B-matrix.
    Returns σ_vm per element, shape (nelx*nely,), in the same element ordering
    as rho (column-major: element index = col*nely + row).

    Parameters
    ----------
    U    : (ndof,) global displacement vector  (DOF ordering from pub_simp_solver)
    rho  : (nelx*nely,) density field
    nelx, nely : mesh dimensions
    E0, nu, Emin, penal : material / SIMP parameters

    Returns
    -------
    sigma_vm : (nelx*nely,) von Mises stress per element
    """
    # Plane-stress constitutive matrix C
    fac = E0 / (1.0 - nu**2)
    C = fac * np.array([
        [1.0,  nu,          0.0        ],
        [nu,   1.0,         0.0        ],
        [0.0,  0.0,  (1.0 - nu) / 2.0 ],
    ])

    # Node coordinates: pub_simp_solver lays out a unit square per element
    # Grid: node (i,j) is at x=i/nelx, y=j/nely (scaled by domain size = 1 here)
    hx = 1.0 / nelx   # element width  (normalised to unit domain)
    hy = 1.0 / nely   # element height

    sigma_vm = np.zeros(nelx * nely)

    for col in range(nelx):       # x-direction
        for row in range(nely):   # y-direction
            e = col * nely + row  # element index (column-major)
            rho_e = rho[e]
            E_e = Emin + rho_e**penal * (E0 - Emin)

            # Node indices (pub_simp_solver convention):
            # node numbering: n1=col*(nely+1)+row (BL), n2=(col+1)*(nely+1)+row (BR)
            #                 n3=(col+1)*(nely+1)+row+1 (TR), n4=col*(nely+1)+row+1 (TL)
            n1 = col * (nely + 1) + row
            n2 = (col + 1) * (nely + 1) + row
            n3 = (col + 1) * (nely + 1) + row + 1
            n4 = col * (nely + 1) + row + 1

            # DOF indices (2 per node: ux, uy)
            dofs = np.array([2*n1, 2*n1+1, 2*n2, 2*n2+1,
                             2*n3, 2*n3+1, 2*n4, 2*n4+1])

            # Node coordinates (BL, BR, TR, TL)
            x_e = np.array([col*hx, (col+1)*hx, (col+1)*hx, col*hx])
            y_e = np.array([row*hy, row*hy, (row+1)*hy, (row+1)*hy])

            # Guard against out-of-range DOFs (shouldn't happen but be safe)
            if dofs.max() >= len(U):
                continue

            u_e = U[dofs]
            B = _gauss_B_matrix(x_e, y_e)

            # Element stress: sigma = (E_e/E0) * C @ B @ u_e
            # (E_e/E0 scales C by SIMP density)
            eps = B @ u_e
            sig = (E_e / E0) * (C @ eps)   # [sigma_xx, sigma_yy, tau_xy]

            # Von Mises
            sxx, syy, txy = sig
            sigma_vm[e] = np.sqrt(sxx**2 + syy**2 - sxx*syy + 3.0*txy**2)

    return sigma_vm


def render_stress_field(
    sigma_vm: np.ndarray,
    rho: np.ndarray,
    nelx: int,
    nely: int,
    colormap: str = "jet",
    void_threshold: float = 0.3,
) -> bytes:
    """
    Render the von Mises stress field as a colour PNG (blue=low, red=high,
    white=void). Returns raw PNG bytes.

    Parameters
    ----------
    sigma_vm : (nelx*nely,) von Mises stress values
    rho      : (nelx*nely,) density field (elements with rho < void_threshold shown as white)
    nelx, nely : mesh dimensions
    colormap : matplotlib colormap name (default 'jet': blue→green→red)
    void_threshold : elements with rho < this are rendered as void (white)

    Returns
    -------
    PNG bytes
    """
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import matplotlib.cm as cm
        import io

        # Reshape to 2D grid (nelx × nely), transpose for image convention
        stress_2d = sigma_vm.reshape(nelx, nely)
        rho_2d    = rho.reshape(nelx, nely)
        void_mask = rho_2d < void_threshold

        # Normalise stress to [0, 1] over solid elements
        solid_stress = sigma_vm[rho > void_threshold]
        if solid_stress.size > 0 and solid_stress.max() > 0:
            s_max = solid_stress.max()
        else:
            s_max = 1.0
        stress_norm = np.clip(stress_2d / s_max, 0.0, 1.0)

        # Apply colormap
        cmap = cm.get_cmap(colormap)
        rgba = cmap(stress_norm)                 # (nelx, nely, 4)
        rgba[void_mask] = [1.0, 1.0, 1.0, 1.0]  # void → white

        # Transpose + flip y so image matches domain orientation (y=0 at bottom)
        img_arr = (rgba.transpose(1, 0, 2)[::-1, :, :3] * 255).astype(np.uint8)

        # Scale up for visibility
        scale = max(1, min(4, 400 // max(nelx, nely)))
        img_arr = np.repeat(np.repeat(img_arr, scale, axis=0), scale, axis=1)

        try:
            from PIL import Image
            img = Image.fromarray(img_arr, mode="RGB")
            buf = io.BytesIO()
            img.save(buf, format="PNG")
            return buf.getvalue()
        except ImportError:
            fig, ax = plt.subplots(figsize=(6, 3), dpi=100)
            ax.imshow(img_arr, origin="upper")
            ax.axis("off")
            buf = io.BytesIO()
            fig.savefig(buf, format="png", bbox_inches="tight", pad_inches=0)
            plt.close(fig)
            return buf.getvalue()

    except ImportError:
        return b""


def save_stress_field_png(
    sigma_vm: np.ndarray,
    rho: np.ndarray,
    nelx: int,
    nely: int,
    path: str,
    colormap: str = "jet",
) -> bool:
    """
    Save stress field as a PNG file. Returns True on success.
    """
    png_bytes = render_stress_field(sigma_vm, rho, nelx, nely, colormap)
    if not png_bytes:
        return False
    try:
        with open(path, "wb") as f:
            f.write(png_bytes)
        return True
    except Exception:
        return False


# ── 3D stress field computation (CMAME extension) ───────────────────────────

def solve_for_displacements_3d(
    rho: np.ndarray,
    nelx: int,
    nely: int,
    nelz: int,
    free: np.ndarray,
    F: np.ndarray,
    E0: float = 1.0,
    Emin: float = 1e-9,
    penal: float = 3.0,
) -> np.ndarray:
    """
    Reconstruct global stiffness matrix from rho_final for a 3D mesh and
    solve K U = F for the displacement field U.

    Uses pub_simp_solver's 3D edof table and KE_UNIT_3D.
    Element ordering: e = col*nely*nelz + row*nelz + layer (column-major xyz).

    Parameters
    ----------
    rho          : (nelx*nely*nelz,) final density field
    nelx,nely,nelz : mesh dimensions
    free         : free DOF indices
    F            : global force vector  (ndof,)
    E0, Emin, penal : SIMP parameters

    Returns
    -------
    U : (ndof,) displacement vector
    """
    try:
        from pub_simp_solver import _edof_table_3d, _build_sparse_indices, KE_UNIT_3D
    except ImportError as e:
        raise ImportError(
            "solve_for_displacements_3d requires pub_simp_solver.py with 3D support"
        ) from e

    ndof = 3 * (nelx + 1) * (nely + 1) * (nelz + 1)
    edof = _edof_table_3d(nelx, nely, nelz)
    row_idx, col_idx = _build_sparse_indices(edof)

    E_e = Emin + (E0 - Emin) * rho ** penal
    KE_vals = (E_e[:, None] * KE_UNIT_3D.ravel()[None, :]).ravel()
    K = csc_matrix((KE_vals, (row_idx, col_idx)), shape=(ndof, ndof))

    U = np.zeros(ndof)
    U[free] = spsolve(K[free][:, free], F[free])
    return U


def compute_stress_field_3d(
    U: np.ndarray,
    rho: np.ndarray,
    nelx: int,
    nely: int,
    nelz: int,
    E0: float = 1.0,
    nu: float = 0.3,
    Emin: float = 1e-9,
    penal: float = 3.0,
) -> np.ndarray:
    """
    Compute element von Mises stress from 3D displacement field U.

    Uses trilinear 8-node hexahedral elements. Evaluates strains at element
    centroid (xi=eta=zeta=0) via the 3D B-matrix. SIMP-penalized modulus.

    Returns sigma_vm per element, shape (nelx*nely*nelz,), in the same
    column-major element ordering as rho.

    Parameters
    ----------
    U             : (ndof,) global displacement vector (3 DOF/node)
    rho           : (nelx*nely*nelz,) density field
    nelx,nely,nelz : mesh dimensions
    E0, nu, Emin, penal : material / SIMP parameters

    Returns
    -------
    sigma_vm : (nelx*nely*nelz,) von Mises stress per element
    """
    hx = 1.0 / nelx
    hy = 1.0 / nely
    hz = 1.0 / nelz

    # 3D constitutive matrix C (6×6 isotropic linear elastic)
    lam = E0 * nu / ((1 + nu) * (1 - 2 * nu))
    mu  = E0 / (2 * (1 + nu))
    C = np.array([
        [lam + 2*mu, lam,        lam,        0,  0,  0 ],
        [lam,        lam + 2*mu, lam,        0,  0,  0 ],
        [lam,        lam,        lam + 2*mu, 0,  0,  0 ],
        [0,          0,          0,          mu, 0,  0 ],
        [0,          0,          0,          0,  mu, 0 ],
        [0,          0,          0,          0,  0,  mu],
    ])

    sigma_vm = np.zeros(nelx * nely * nelz)
    ndof = len(U)

    for col in range(nelx):
        for row in range(nely):
            for lay in range(nelz):
                e = col * nely * nelz + row * nelz + lay
                rho_e = rho[e]
                E_e = Emin + rho_e**penal * (E0 - Emin)

                # 8 corner nodes of the hex element
                # Node ordering: (col,row,lay) combinations in standard FEA order
                n_ids = []
                for dc in [0, 1]:
                    for dr in [0, 1]:
                        for dl in [0, 1]:
                            n_ids.append(
                                (col + dc) * (nely + 1) * (nelz + 1)
                                + (row + dr) * (nelz + 1)
                                + (lay + dl)
                            )
                # DOFs: 3 per node (ux, uy, uz)
                dofs = np.array([3*n + d for n in n_ids for d in range(3)])
                if dofs.max() >= ndof:
                    continue
                u_e = U[dofs]   # (24,)

                # Node coordinates (centred at element centroid)
                x_e = np.array([col*hx, (col+1)*hx] * 4)
                y_e = np.array([row*hy]*2 + [(row+1)*hy]*2 + [row*hy]*2 + [(row+1)*hy]*2)
                z_e = np.array([lay*hz, lay*hz, lay*hz, lay*hz,
                                (lay+1)*hz, (lay+1)*hz, (lay+1)*hz, (lay+1)*hz])

                B = _gauss_B_matrix_3d(x_e, y_e, z_e)   # (6, 24)
                eps = B @ u_e                              # (6,)
                sig = (E_e / E0) * (C @ eps)              # (6,) [sxx,syy,szz,txy,tyz,txz]

                sxx, syy, szz, txy, tyz, txz = sig
                sigma_vm[e] = np.sqrt(0.5 * (
                    (sxx - syy)**2 + (syy - szz)**2 + (szz - sxx)**2
                    + 6.0 * (txy**2 + tyz**2 + txz**2)
                ))

    return sigma_vm


def _gauss_B_matrix_3d(
    x_e: np.ndarray,
    y_e: np.ndarray,
    z_e: np.ndarray,
) -> np.ndarray:
    """
    Compute the 3D strain-displacement matrix B at centroid (xi=eta=zeta=0)
    for an 8-node trilinear hex element.

    Node ordering matches pub_simp_solver's 3D edof convention.
    DOF layout: [u0,v0,w0, u1,v1,w1, ..., u7,v7,w7]

    Returns
    -------
    B : (6, 24)  [eps_xx; eps_yy; eps_zz; gamma_xy; gamma_yz; gamma_xz]
    """
    xi = eta = zeta = 0.0

    # Shape function derivatives w.r.t. (xi, eta, zeta) at centroid
    # Standard trilinear: N_k = 1/8 * (1±xi)(1±eta)(1±zeta)
    # Signs follow node ordering: (col,row,lay) with dc,dr,dl in [0,1]
    s = [(-1, -1, -1), (1, -1, -1), (-1, 1, -1), (1, 1, -1),
         (-1, -1,  1), (1, -1,  1), (-1, 1,  1), (1, 1,  1)]
    dN_dxi   = np.array([0.125 * a * (1 + b*eta) * (1 + c*zeta) for a,b,c in s])
    dN_deta  = np.array([0.125 * (1 + a*xi) * b * (1 + c*zeta)  for a,b,c in s])
    dN_dzeta = np.array([0.125 * (1 + a*xi) * (1 + b*eta) * c   for a,b,c in s])

    J = np.array([
        [dN_dxi   @ x_e, dN_dxi   @ y_e, dN_dxi   @ z_e],
        [dN_deta  @ x_e, dN_deta  @ y_e, dN_deta  @ z_e],
        [dN_dzeta @ x_e, dN_dzeta @ y_e, dN_dzeta @ z_e],
    ])
    Jinv = np.linalg.inv(J)

    dN_dx = Jinv[0, 0]*dN_dxi + Jinv[0, 1]*dN_deta + Jinv[0, 2]*dN_dzeta
    dN_dy = Jinv[1, 0]*dN_dxi + Jinv[1, 1]*dN_deta + Jinv[1, 2]*dN_dzeta
    dN_dz = Jinv[2, 0]*dN_dxi + Jinv[2, 1]*dN_deta + Jinv[2, 2]*dN_dzeta

    B = np.zeros((6, 24))
    for k in range(8):
        B[0, 3*k]   = dN_dx[k]            # eps_xx
        B[1, 3*k+1] = dN_dy[k]            # eps_yy
        B[2, 3*k+2] = dN_dz[k]            # eps_zz
        B[3, 3*k]   = dN_dy[k]            # gamma_xy (u part)
        B[3, 3*k+1] = dN_dx[k]            # gamma_xy (v part)
        B[4, 3*k+1] = dN_dz[k]            # gamma_yz (v part)
        B[4, 3*k+2] = dN_dy[k]            # gamma_yz (w part)
        B[5, 3*k]   = dN_dz[k]            # gamma_xz (u part)
        B[5, 3*k+2] = dN_dx[k]            # gamma_xz (w part)
    return B


def render_stress_field_3d(
    sigma_vm: np.ndarray,
    rho: np.ndarray,
    nelx: int,
    nely: int,
    nelz: int,
    colormap: str = "jet",
    void_threshold: float = 0.3,
    slice_axis: str = "z",
    slice_idx: int = -1,
) -> bytes:
    """
    Render a 2D slice of the 3D von Mises stress field as a colour PNG.

    Parameters
    ----------
    sigma_vm     : (nelx*nely*nelz,) stress values
    rho          : (nelx*nely*nelz,) density field
    nelx,nely,nelz : mesh dimensions
    colormap     : matplotlib colormap name
    void_threshold : elements below this density shown as white
    slice_axis   : 'x', 'y', or 'z' — which axis to slice along
    slice_idx    : index of the slice (-1 = midplane)

    Returns
    -------
    PNG bytes
    """
    s3d = sigma_vm.reshape(nelx, nely, nelz)
    r3d = rho.reshape(nelx, nely, nelz)

    if slice_axis == "z":
        idx = nelz // 2 if slice_idx < 0 else slice_idx
        s2d = s3d[:, :, idx]
        r2d = r3d[:, :, idx]
    elif slice_axis == "y":
        idx = nely // 2 if slice_idx < 0 else slice_idx
        s2d = s3d[:, idx, :]
        r2d = r3d[:, idx, :]
    else:
        idx = nelx // 2 if slice_idx < 0 else slice_idx
        s2d = s3d[idx, :, :]
        r2d = r3d[idx, :, :]

    # Reuse 2D renderer on the extracted slice
    return render_stress_field(
        s2d.ravel(), r2d.ravel(),
        s2d.shape[0], s2d.shape[1],
        colormap=colormap, void_threshold=void_threshold,
    )


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--test",      action="store_true")
    ap.add_argument("--benchmark", action="store_true")
    ap.add_argument("--n",         type=int, default=36000)
    ap.add_argument("--info",      action="store_true")
    args = ap.parse_args()

    if args.info:
        print(f"Backend: {backend_info()}")
    elif args.benchmark:
        _run_benchmark(args.n)
    else:
        _run_test()
