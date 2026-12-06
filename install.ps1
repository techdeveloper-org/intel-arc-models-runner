# Intel Arc Models Runner - Automated Windows Installer
# Usage: .\install.bat (works when PowerShell script execution is restricted)
#        .\install.ps1 (when the current PowerShell policy allows scripts)

$ErrorActionPreference = "Stop"

Write-Host ""
Write-Host "=================================================================" -ForegroundColor Cyan
Write-Host "       Intel Arc Models Runner - Automated Windows Setup         " -ForegroundColor White
Write-Host "       Target Silicon: Intel Arc GPUs & Intel AI Boost NPUs      " -ForegroundColor DarkCyan
Write-Host "=================================================================" -ForegroundColor Cyan
Write-Host ""

# 1. Verify Python
Write-Host "[1/4] Checking Python runtime..." -ForegroundColor Yellow
try {
    $pythonVersion = python --version 2>&1
    Write-Host "  Found: $pythonVersion" -ForegroundColor Green
} catch {
    Write-Host "  ERROR: Python is not installed or not available in PATH." -ForegroundColor Red
    Write-Host "  Please install Python 3.10+ from https://www.python.org/" -ForegroundColor Yellow
    exit 1
}

# 2. Check Pip
Write-Host "[2/4] Checking pip package manager..." -ForegroundColor Yellow
try {
    $pipVersion = python -m pip --version 2>&1
    Write-Host "  Found: $pipVersion" -ForegroundColor Green
} catch {
    Write-Host "  ERROR: pip is not available." -ForegroundColor Red
    exit 1
}

# 3. Install Package
Write-Host "[3/4] Installing Intel Arc Models Runner..." -ForegroundColor Yellow
$pythonScriptsDir = (python -c "import sysconfig; print(sysconfig.get_path('scripts'))").Trim()
if (-not [string]::IsNullOrWhiteSpace($pythonScriptsDir)) {
    $pythonScriptsDir = [System.IO.Path]::GetFullPath($pythonScriptsDir)
    $processHasScripts = @($env:Path -split ';' | Where-Object {
        [string]::Equals($_.TrimEnd('\'), $pythonScriptsDir.TrimEnd('\'), [StringComparison]::OrdinalIgnoreCase)
    })
    if ($processHasScripts.Count -eq 0) {
        $env:Path = "$env:Path;$pythonScriptsDir"
    }
}
$pipBootstrap = "import runpy, sys; sys.base_prefix=sys.prefix; sys.base_exec_prefix=sys.exec_prefix; sys.argv=['pip'] + sys.argv[1:]; runpy.run_module('pip', run_name='__main__')"
# This Python runtime can report a different base_prefix without having a
# pyvenv.cfg. Normalize only pip's process so it installs into this interpreter
# without emitting pip's misleading broken-virtualenv warning.
python -c $pipBootstrap install --upgrade pip --quiet
if ($LASTEXITCODE -ne 0) {
    Write-Host "  ERROR: pip upgrade failed." -ForegroundColor Red
    exit 1
}
python -c $pipBootstrap install -e . --quiet
if ($LASTEXITCODE -ne 0) {
    Write-Host "  ERROR: Package installation failed." -ForegroundColor Red
    exit 1
}
Write-Host "  Package installed successfully in editable mode." -ForegroundColor Green

$pyTag = (python -c "import sys, platform; print(f'{sys.version_info.major}.{sys.version_info.minor}:{platform.machine()}')").Trim()
if ($env:ARC_USE_PYPI_OPENVINO -eq "1") {
    Write-Host "  ARC_USE_PYPI_OPENVINO=1 set; keeping PyPI OpenVINO wheels." -ForegroundColor Yellow
} elseif ($pyTag -eq "3.13:AMD64") {
    Write-Host "  Installing patched techdeveloper-org OpenVINO, GenAI, and Tokenizers wheels (Python 3.13 x64)..." -ForegroundColor Yellow
    $customWheels = @(
        "https://github.com/techdeveloper-org/openvino/releases/download/v2026.5.0-arc.2/openvino-2026.5.0-21-cp313-cp313-win_amd64.whl",
        "https://github.com/techdeveloper-org/openvino.genai/releases/download/v2026.5.0.0-arc.1/openvino_genai-2026.5.0.0-cp313-cp313-win_amd64.whl",
        "https://github.com/techdeveloper-org/openvino.genai/releases/download/v2026.5.0.0-arc.1/openvino_tokenizers-2026.5.0.0-py3-none-win_amd64.whl"
    )
    python -c $pipBootstrap install --force-reinstall --no-deps --quiet @customWheels
    if ($LASTEXITCODE -ne 0) {
        Write-Host "  WARNING: Custom release wheel install failed; falling back to PyPI OpenVINO." -ForegroundColor Yellow
    } else {
        Write-Host "  Patched techdeveloper-org OpenVINO wheels installed." -ForegroundColor Green
    }
} else {
    Write-Host "  Python target '$pyTag' uses PyPI OpenVINO wheels (custom release wheels target 3.13:AMD64)." -ForegroundColor Gray
}

# 3b. Make installed CLI commands available permanently on Windows.
# Resolve the actual Scripts directory used by this Python interpreter so this
# works for both virtual environments and global Python installations.
Write-Host "  Configuring command-line PATH..." -ForegroundColor Yellow
$scriptsDir = (python -c "import sysconfig; print(sysconfig.get_path('scripts'))").Trim()
if ([string]::IsNullOrWhiteSpace($scriptsDir)) {
    Write-Host "  WARNING: Could not determine Python Scripts directory." -ForegroundColor Yellow
} else {
    $scriptsDir = [System.IO.Path]::GetFullPath($scriptsDir)
    $userPath = [Environment]::GetEnvironmentVariable("Path", "User")
    $pathEntries = @()
    if (-not [string]::IsNullOrWhiteSpace($userPath)) {
        $pathEntries = $userPath -split ';' | Where-Object { -not [string]::IsNullOrWhiteSpace($_) }
    }

    $alreadyConfigured = $pathEntries | Where-Object {
        [string]::Equals($_.TrimEnd('\'), $scriptsDir.TrimEnd('\'), [StringComparison]::OrdinalIgnoreCase)
    }
    if (-not $alreadyConfigured) {
        $newUserPath = (($pathEntries + $scriptsDir) -join ';')
        [Environment]::SetEnvironmentVariable("Path", $newUserPath, "User")
        Write-Host "  Added '$scriptsDir' to your permanent User PATH." -ForegroundColor Green
    } else {
        Write-Host "  Python Scripts directory is already in your User PATH." -ForegroundColor Green
    }

    # Also update this installer process so the command can be used immediately.
    $currentPathEntries = $env:Path -split ';'
    $currentPathHasScripts = $currentPathEntries | Where-Object {
        [string]::Equals($_.TrimEnd('\'), $scriptsDir.TrimEnd('\'), [StringComparison]::OrdinalIgnoreCase)
    }
    if (-not $currentPathHasScripts) {
        $env:Path = "$env:Path;$scriptsDir"
    }

    # Notify Windows apps (including Explorer) that the persistent User PATH
    # changed, so terminals opened afterward inherit the updated value.
    if (-not ([System.Management.Automation.PSTypeName]'ArcRunner.EnvironmentBroadcast').Type) {
        Add-Type -TypeDefinition @"
using System;
using System.Runtime.InteropServices;
namespace ArcRunner {
    public static class EnvironmentBroadcast {
        [DllImport("user32.dll", CharSet = CharSet.Auto, SetLastError = true)]
        public static extern IntPtr SendMessageTimeout(IntPtr hWnd, uint Msg, UIntPtr wParam,
            string lParam, uint fuFlags, uint uTimeout, out UIntPtr lpdwResult);
    }
}
"@
    }
    $broadcastResult = [UIntPtr]::Zero
    [void][ArcRunner.EnvironmentBroadcast]::SendMessageTimeout(
        [IntPtr]0xffff, 0x001A, [UIntPtr]::Zero, "Environment", 0x0002, 5000,
        [ref]$broadcastResult
    )
}

# 4. Hardware Self-Test
Write-Host "[4/4] Executing hardware discovery self-test..." -ForegroundColor Yellow
Write-Host ""
python -m arc_runner.cli.main devices

if ($LASTEXITCODE -eq 0) {
    Write-Host "  Verifying installed CLI command..." -ForegroundColor Yellow
    arc-runner --version
    if ($LASTEXITCODE -ne 0) {
        Write-Host "  ERROR: arc-runner CLI verification failed." -ForegroundColor Red
        exit 1
    }
    Write-Host ""
    Write-Host "=================================================================" -ForegroundColor Green
    Write-Host "  Setup Complete! Intel Arc Models Runner is ready for local AI.  " -ForegroundColor White
    Write-Host "  Run 'python -m arc_runner.cli.main devices' anytime to test.    " -ForegroundColor Cyan
    Write-Host "=================================================================" -ForegroundColor Green
    Write-Host ""
} else {
    Write-Host "  Warning: Hardware probe returned an exit code of $LASTEXITCODE." -ForegroundColor Yellow
}
