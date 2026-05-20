param(
    [string]$ResultsDir = "results\fixed_volume_decisive_20260503_full",
    [int]$Repeat = 3,
    [string[]]$Seeds = @("42", "123", "7"),
    [switch]$FullAblations,
    [switch]$DryRun
)

$ErrorActionPreference = "Stop"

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

$conditions = @("llm", "hotspot", "rule", "random")
if ($FullAblations) {
    $conditions = @(
        "llm",
        "hotspot",
        "rule",
        "random",
        "density",
        "stress",
        "numeric",
        "global"
    )
}

Write-Host "Starting fixed-volume decisive experiment"
Write-Host "  ResultsDir: $ResultsDir"
Write-Host "  Repeat:     $Repeat"
Write-Host "  Seeds:      $($seedArgs -join ', ')"
Write-Host "  Conditions: $($conditions -join ', ')"
Write-Host "  DryRun:     $DryRun"

$runnerArgs = @(
    ".\run_revision_experiments.py",
    "--suite", "2d",
    "--conditions"
) + $conditions + @(
    "--fixed-volume",
    "--repeat-2d", [string]$Repeat,
    "--seeds-2d"
) + $seedArgs + @(
    "--stress-percentile-2d", "50",
    "--results-dir", $ResultsDir
)
if (-not $DryRun) {
    $runnerArgs += "--execute"
}
$runnerArgs += @("--job-timeout-s", "7200")

if ($DryRun) {
    Write-Host "Writing dry-run manifest..."
} else {
    Write-Host "Running experiment matrix..."
}
Write-Host "python $($runnerArgs -join ' ')"
& python @runnerArgs
if ($LASTEXITCODE -ne 0) {
    throw "Experiment runner failed with exit code $LASTEXITCODE"
}

if ($DryRun) {
    Write-Host "Dry run complete. Inspect the manifest under $ResultsDir before launching without -DryRun."
    exit 0
}

$analyzerArgs = @(
    ".\analyze_fixed_volume_experiment.py",
    "--results-dir", $ResultsDir,
    "--out-dir", ".\paper_outputs"
)

Write-Host "Analyzing fixed-volume outputs..."
Write-Host "python $($analyzerArgs -join ' ')"
& python @analyzerArgs
if ($LASTEXITCODE -ne 0) {
    throw "Analyzer failed with exit code $LASTEXITCODE"
}

Write-Host "Done. Summary files were written under paper_outputs."
