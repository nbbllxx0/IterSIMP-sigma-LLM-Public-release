"""Release smoke tests.

These tests stay intentionally small so they can run before launching expensive
benchmark jobs. They validate importability, density-image rendering, and a tiny
CPU-only optimization path.
"""

from __future__ import annotations

import numpy as np


def test_core_modules_import() -> None:
    import auto_simp  # noqa: F401
    import bc_generator  # noqa: F401
    import design_iterator  # noqa: F401
    import interpreter_agent  # noqa: F401
    import problem_spec  # noqa: F401
    import run_benchmark  # noqa: F401
    import run_revision_experiments  # noqa: F401


def test_density_image_encoding() -> None:
    from interpreter_agent import _load_image_as_b64

    nelx, nely = 12, 6
    rho = np.linspace(0.2, 0.8, nelx * nely)
    encoded, mime = _load_image_as_b64(None, rho, nelx, nely)

    assert mime == "image/png"
    assert encoded
    assert len(encoded) > 100


def test_tiny_cpu_optimization_smoke() -> None:
    from auto_simp import run_optimization
    from bc_generator import generate_bc
    from problem_spec import DistributedLoad, PointSupport, ProblemSpec

    spec = ProblemSpec(
        Lx=4.0,
        Ly=1.0,
        nelx=12,
        nely=4,
        volfrac=0.3,
        supports=[
            PointSupport(x=0.0, y=0.0, constraint="fixed"),
            PointSupport(x=4.0, y=0.0, constraint="roller_x"),
        ],
        loads=[DistributedLoad(edge="top", magnitude=-1.0)],
    )
    result = run_optimization(
        spec,
        generate_bc(spec),
        controller_name="schedule",
        max_iter=2,
        verbose=False,
    )

    rho = result.get("rho_final")
    assert rho is not None
    assert rho.shape == (spec.nelx * spec.nely,)
    assert np.isfinite(result["final_compliance"])
