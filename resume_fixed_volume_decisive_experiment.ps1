param(
    [string]$ResultsDir = "results\fixed_volume_decisive_20260503_full",
    [int]$Repeat = 3,
    [string[]]$Seeds = @("42", "123", "7"),
    [switch]$DryRun
)

$ErrorActionPreference = "Stop"

$ProblemOrder = @(
    "bridge_sparse",
    "bridge_with_hole",
    "cantilever_two_holes",
    "cantilever_15pct",
    "asymmetric_low_vf",
    "frame_structure",
    "l_bracket",
    "t_bracket",
    "simply_supported_beam",
    "portal_frame",
    "mbb_asymmetric",
    "deep_beam",
    "michell_truss",
    "cantilever_basic",
    "mbb_beam",
    "dual_load"
)

$seedArgs = @()
foreach ($seed in $Seeds) {
    foreach ($part in ($seed -split ",")) {
        $trimmed = $part.Trim()
        if ($trimmed.Length -gt 0) {
            $seedArgs += [string]([int]$trimmed)
        }
    }
}
if ($seedArgs.Count -eq 0) {
    throw "No seeds were provided."
}

if (-not $env:GEMINI_API_KEY) {
    $localEnv = Join-Path $PSScriptRoot ".env.local"
    if (-not (Test-Path $localEnv)) {
        throw "Set GEMINI_API_KEY or create .env.local before running API-backed LLM conditions."
    }
}

function Invoke-Step {
    param(
        [string]$Title,
        [string[]]$CommandArgs
    )
    Write-Host ""
    Write-Host $Title
    Write-Host "python $($CommandArgs -join ' ')"
    if (-not $DryRun) {
        & python @CommandArgs
        if ($LASTEXITCODE -ne 0) {
            throw "$Title failed with exit code $LASTEXITCODE"
        }
    }
}

function Test-RepeatSummary {
    param([string]$ConditionDir)
    if (-not (Test-Path $ConditionDir)) {
        return $false
    }
    $matches = Get-ChildItem -Path $ConditionDir -Filter "repeat_summary_*.json" -File -ErrorAction SilentlyContinue
    return ($matches.Count -gt 0)
}

function Get-CompletedSeeds {
    param(
        [string]$ConditionDir,
        [string[]]$Problems
    )
    $out = @()
    if (-not (Test-Path $ConditionDir)) {
        return $out
    }
    Get-ChildItem -Path $ConditionDir -Recurse -Filter "benchmark_summary.json" -File -ErrorAction SilentlyContinue | ForEach-Object {
        try {
            $data = Get-Content -Raw -Path $_.FullName | ConvertFrom-Json
            $complete = $true
            foreach ($problem in $Problems) {
                if ($null -eq $data.results.$problem) {
                    $complete = $false
                    break
                }
            }
            if ($null -ne $data.seed -and $null -ne $data.results -and $complete) {
                $out += [string]([int]$data.seed)
            }
        } catch {
        }
    }
    return ($out | Select-Object -Unique)
}

function Get-SigmaYield {
    param([string]$ConditionDir)
    if (-not (Test-Path $ConditionDir)) {
        return $null
    }
    $files = @(Get-ChildItem -Path $ConditionDir -Recurse -Filter "calibration.json" -File -ErrorAction SilentlyContinue |
        Sort-Object LastWriteTime -Descending)
    foreach ($file in $files) {
        try {
            $data = Get-Content -Raw -Path $file.FullName | ConvertFrom-Json
            if ($null -ne $data.sigma_yield) {
                return ([string]([double]$data.sigma_yield))
            }
        } catch {
        }
    }
    return $null
}

function Test-RunDirHasObservedEval {
    param(
        [string]$Dir,
        [string[]]$Problems
    )
    foreach ($problem in $Problems) {
        if (Test-Path (Join-Path $Dir "$problem\_observed_eval.json")) {
            return $true
        }
    }
    return $false
}

function Get-SeedRunDirs {
    param(
        [string]$ConditionDir,
        [string]$Seed,
        [string[]]$Problems
    )
    $out = @()
    if (-not (Test-Path $ConditionDir)) {
        return $out
    }
    Get-ChildItem -Path $ConditionDir -Directory -Recurse -ErrorAction SilentlyContinue | ForEach-Object {
        $dir = $_.FullName
        if (Test-RunDirHasObservedEval -Dir $dir -Problems $Problems) {
            $leaf = $_.Name
            $hasBenchmark = Test-Path (Join-Path $dir "benchmark_summary.json")
            $inResumeRoot = ($dir -match ("resume_seed_" + [regex]::Escape($Seed) + "($|\\)"))
            $taggedSeed = ($leaf -match ("s" + [regex]::Escape($Seed) + "$"))
            if ($inResumeRoot -or $taggedSeed -or (-not $hasBenchmark)) {
                $out += $dir
            }
        }
    }
    return ($out | Sort-Object | Select-Object -Unique)
}

function Get-CompletedProblemsForSeed {
    param(
        [string]$ConditionDir,
        [string]$Seed,
        [string[]]$Problems
    )
    $done = @{}
    $seedRunDirs = @(Get-SeedRunDirs -ConditionDir $ConditionDir -Seed $Seed -Problems $Problems)
    foreach ($dir in $seedRunDirs) {
        foreach ($problem in $Problems) {
            if (Test-Path (Join-Path $dir "$problem\_observed_eval.json")) {
                $done[$problem] = $true
            }
        }
    }
    $out = @()
    foreach ($problem in $Problems) {
        if ($done.ContainsKey($problem)) {
            $out += $problem
        }
    }
    return $out
}

Write-Host "Resuming fixed-volume decisive experiment"
Write-Host "  ResultsDir: $ResultsDir"
Write-Host "  Repeat:     $Repeat"
Write-Host "  Seeds:      $($seedArgs -join ', ')"
Write-Host "  DryRun:     $DryRun"

$llmDir = Join-Path $ResultsDir "2d\v2_llm_soft_seed"
if (Test-RepeatSummary $llmDir) {
    Write-Host "LLM soft-seed repeat summary already exists; skipping LLM resume."
} else {
    $doneSeeds = Get-CompletedSeeds -ConditionDir $llmDir -Problems $ProblemOrder
    $missingSeeds = @($seedArgs | Where-Object { $doneSeeds -notcontains $_ })
    Write-Host "LLM completed seeds: $($doneSeeds -join ', ')"
    Write-Host "LLM missing seeds:   $($missingSeeds -join ', ')"
    foreach ($seed in $missingSeeds) {
        $completedProblems = @(Get-CompletedProblemsForSeed -ConditionDir $llmDir -Seed $seed -Problems $ProblemOrder)
        $missingProblems = @($ProblemOrder | Where-Object { $completedProblems -notcontains $_ })
        $seedRunRoot = Join-Path $llmDir ("resume_seed_" + $seed)
        $sigmaYield = Get-SigmaYield $llmDir
        Write-Host "Seed $seed completed problems: $($completedProblems.Count)/$($ProblemOrder.Count)"
        if ($completedProblems.Count -gt 0) {
            Write-Host "Seed $seed will resume remaining problems: $($missingProblems -join ', ')"
        }
        if (-not $sigmaYield) {
            Write-Host "No prior sigma_yield found; the runner will recalibrate."
        } else {
            Write-Host "Reusing sigma_yield=$sigmaYield for resumed seed $seed."
        }

        $argsList = @(
            ".\run_benchmark.py",
            "--stress",
            "--max-iters", "5",
            "--solver-iters", "120",
            "--problem-timeout-s", "1800",
            "--results-dir", $seedRunRoot,
            "--model", "gemini-3.1-flash-lite-preview",
            "--fixed-volume",
            "--repeat", "1",
            "--seeds", $seed,
            "--skip-3d",
            "--interpreter-mode", "llm",
            "--require-llm-success"
        )
        if ($sigmaYield) {
            $argsList += @("--sigma-yield", $sigmaYield)
        } else {
            $argsList += @("--stress-percentile", "50", "--stress-calibration-dim", "2d")
        }
        if ($missingProblems.Count -gt 0 -and $missingProblems.Count -lt $ProblemOrder.Count) {
            $argsList += @("--problems") + $missingProblems
        }
        if ($missingProblems.Count -gt 0) {
            Invoke-Step -Title "Running missing LLM seed $seed problems" -CommandArgs $argsList
        }

        $seedRunDirs = @(Get-SeedRunDirs -ConditionDir $llmDir -Seed $seed -Problems $ProblemOrder)
        Write-Host "Seed $seed recovery run dirs:"
        foreach ($dir in $seedRunDirs) {
            Write-Host "  $dir"
        }
        $recoverArgs = @(
            ".\recover_seed_benchmark_summary.py",
            "--condition-dir", $llmDir,
            "--seed", $seed,
            "--seed-run-dir"
        ) + $seedRunDirs + @("--problems") + $ProblemOrder
        Invoke-Step -Title "Recovering LLM seed $seed summary" -CommandArgs $recoverArgs
    }

    $mergeArgs = @(
        ".\merge_condition_repeat_summary.py",
        "--condition-dir", $llmDir,
        "--condition", "LLM",
        "--seeds"
    ) + $seedArgs + @("--stress-mode")
    Invoke-Step -Title "Merging LLM repeat summary" -CommandArgs $mergeArgs
}

$remainingConditions = @(
    @{ Key = "hotspot"; Dir = "exact_hotspot_spatial" },
    @{ Key = "rule"; Dir = "rule_based" },
    @{ Key = "random"; Dir = "random_spatial_matched" },
    @{ Key = "density"; Dir = "density_only_llm" },
    @{ Key = "stress"; Dir = "stress_only_llm" },
    @{ Key = "numeric"; Dir = "numeric_only_llm" },
    @{ Key = "global"; Dir = "global_action_only_llm" }
)

foreach ($cond in $remainingConditions) {
    $condDir = Join-Path $ResultsDir ("2d\" + $cond.Dir)
    if (Test-RepeatSummary $condDir) {
        Write-Host "$($cond.Key) repeat summary already exists; skipping."
        continue
    }
    $argsList = @(
        ".\run_revision_experiments.py",
        "--suite", "2d",
        "--conditions", $cond.Key,
        "--fixed-volume",
        "--repeat-2d", [string]$Repeat,
        "--seeds-2d"
    ) + $seedArgs + @(
        "--stress-percentile-2d", "50",
        "--results-dir", $ResultsDir,
        "--execute",
        "--job-timeout-s", "7200"
    )
    Invoke-Step -Title "Running missing condition: $($cond.Key)" -CommandArgs $argsList
}

$analyzeArgs = @(
    ".\analyze_fixed_volume_experiment.py",
    "--results-dir", $ResultsDir,
    "--out-dir", ".\paper_outputs"
)
Invoke-Step -Title "Analyzing resumed fixed-volume outputs" -CommandArgs $analyzeArgs

if (-not $DryRun) {
    $incomplete = Join-Path $ResultsDir "INCOMPLETE_PRE_PARSER_FIX_DO_NOT_ANALYZE.txt"
    if (Test-Path $incomplete) {
        Remove-Item -LiteralPath $incomplete -Force
    }
    $stamp = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
    "Resumed fixed-volume full suite completed at $stamp." |
        Set-Content -Path (Join-Path $ResultsDir "RESUMED_COMPLETED.txt") -Encoding UTF8
}

Write-Host "Resume workflow complete."
