<#
.SYNOPSIS
Build and optionally install Python wheels from local techdeveloper-org/openvino and openvino.genai forks.

.DESCRIPTION
Packages the patched C++/Python builds from sibling ../openvino and ../openvino.genai checkouts into
dist/vendor-wheels/ and installs them into the active Python environment with --force-reinstall --no-deps.
#>
[CmdletBinding()]
param(
    [string]$OpenVinoDir = "",
    [string]$GenAiDir = "",
    [string]$OutDir = "",
    [switch]$SkipOpenVINO,
    [switch]$SkipGenAI,
    [switch]$Install,
    [switch]$DryRun
)

$ErrorActionPreference = "Stop"

$repoRoot = Split-Path -Parent $PSScriptRoot
$workspaceRoot = Split-Path -Parent $repoRoot
if ([string]::IsNullOrWhiteSpace($OpenVinoDir)) { $OpenVinoDir = Join-Path $workspaceRoot "openvino" }
if ([string]::IsNullOrWhiteSpace($GenAiDir)) { $GenAiDir = Join-Path $workspaceRoot "openvino.genai" }
if ([string]::IsNullOrWhiteSpace($OutDir)) { $OutDir = Join-Path $repoRoot "dist\vendor-wheels" }

if (-not (Test-Path -LiteralPath $OutDir)) {
    New-Item -ItemType Directory -Path $OutDir -Force | Out-Null
}

$resolvedOutDir = (Resolve-Path -LiteralPath $OutDir).Path
$builtWheels = @()

if (-not $SkipOpenVINO) {
    if (-not (Test-Path -LiteralPath $OpenVinoDir)) {
        Write-Error "OpenVINO directory not found: $OpenVinoDir"
        exit 1
    }
    $ovBuildDir = Join-Path $OpenVinoDir "build"
    Write-Host "[1/2] Building openvino wheel from $OpenVinoDir ..." -ForegroundColor Cyan
    if (-not $DryRun) {
        cmake -S $OpenVinoDir -B $ovBuildDir -DENABLE_PYTHON=ON -DENABLE_WHEEL=ON -DENABLE_INTEL_CPU=ON -DENABLE_INTEL_GPU=ON -DENABLE_INTEL_NPU=ON -DENABLE_OV_GGUF_FRONTEND=ON
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
        cmake --build $ovBuildDir --config Release --target ie_wheel --parallel 4
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
        $ovWheels = Get-ChildItem -Path $ovBuildDir -Filter "openvino-*.whl" -Recurse | Sort-Object LastWriteTime -Descending
        if ($ovWheels.Count -eq 0) {
            Write-Error "No openvino-*.whl produced in $ovBuildDir"
            exit 1
        }
        $destOv = Join-Path $resolvedOutDir $ovWheels[0].Name
        Copy-Item -LiteralPath $ovWheels[0].FullName -Destination $destOv -Force
        $builtWheels += $destOv
        Write-Host "  Built: $destOv" -ForegroundColor Green
    }
}

if (-not $SkipGenAI) {
    if (-not (Test-Path -LiteralPath $GenAiDir)) {
        Write-Error "OpenVINO GenAI directory not found: $GenAiDir"
        exit 1
    }
    Write-Host "[2/2] Building openvino-genai wheel from $GenAiDir ..." -ForegroundColor Cyan
    if (-not $DryRun) {
        $ovBuildCmake = Join-Path $OpenVinoDir "build"
        $prevOvDir = $env:OpenVINO_DIR
        if (Test-Path -LiteralPath $ovBuildCmake) {
            $env:OpenVINO_DIR = $ovBuildCmake
        }
        try {
            python -m pip wheel $GenAiDir --no-deps --wheel-dir $resolvedOutDir
            if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
        } finally {
            if ($null -ne $prevOvDir) {
                $env:OpenVINO_DIR = $prevOvDir
            } else {
                Remove-Item Env:OpenVINO_DIR -ErrorAction SilentlyContinue
            }
        }
        $genaiWheels = Get-ChildItem -Path $resolvedOutDir -Filter "openvino_genai-*.whl" | Sort-Object LastWriteTime -Descending
        if ($genaiWheels.Count -gt 0) {
            $builtWheels += $genaiWheels[0].FullName
            Write-Host "  Built: $($genaiWheels[0].FullName)" -ForegroundColor Green
        }
    }
}

if ($Install -and -not $DryRun) {
    foreach ($whl in $builtWheels) {
        Write-Host "Installing $whl ..." -ForegroundColor Yellow
        python -m pip install --force-reinstall --no-deps $whl
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    }
}

Write-Host "Done." -ForegroundColor Green
