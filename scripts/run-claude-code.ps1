<#
.SYNOPSIS
Launch Claude Code against a local Intel Arc Models Runner server without modifying existing Claude Code login or global settings.

.DESCRIPTION
Scoping all environment overrides to the current execution block and passing an ephemeral
--settings JSON file avoids touching ~/.claude/settings.json, ~/.claude/.credentials.json,
or persistent user environment variables. Original shell variables are restored on exit.
#>
[CmdletBinding(PositionalBinding = $false)]
param(
    [string]$Model = "qwen-2.5-3b",
    [string]$HaikuModel = "",
    [string]$HostAddr = "127.0.0.1",
    [int]$Port = 11434,
    [string]$BaseUrl = "",
    [int]$MaxTokens = 2048,
    [string]$ProjectDir = "",
    [string]$Tools = "Read,Edit,Write,Bash,Glob,Grep",
    [ValidateSet("low", "medium", "high", "xhigh", "max")]
    [string]$Effort = "low",
    [string]$SettingSources = "project,local",
    [switch]$AllowSlashCommands,
    [string]$McpConfig = "",
    [int]$StartupTimeoutSeconds = 180,
    [int]$ContextWindow = 0,
    [string]$Device = "HETERO:GPU,CPU",
    [switch]$StartServer,
    [switch]$DryRun,
    [switch]$Help,
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$ClaudeArgs
)

$ErrorActionPreference = "Stop"

if ($Help) {
    Write-Output @"
Usage: .\scripts\run-claude-code.ps1 [options] [-- <extra claude args>]

Options:
  -Model <name>                  Model name or alias (default: qwen-2.5-3b)
  -HaikuModel <name>             Background Haiku model override (default: same as -Model)
  -HostAddr <addr>               Runner host (default: 127.0.0.1)
  -Port <port>                   Runner port (default: 11434)
  -BaseUrl <url>                 Full runner URL override (default: http://127.0.0.1:11434)
  -MaxTokens <n>                 CLAUDE_CODE_MAX_OUTPUT_TOKENS value (default: 2048)
  -ProjectDir <path>             Directory in which to launch Claude Code
  -Tools <list>                  Built-in tools exposed to the model (default: Read,Edit,Write,Bash,Glob,Grep)
  -Effort <level>                Session effort: low, medium, high, xhigh, max (default: low)
  -SettingSources <sources>      Claude setting sources to load (default: project,local)
  -AllowSlashCommands            Include slash command/skill prompts (disabled by default)
  -McpConfig <path>              Optional MCP config JSON; without it no MCP servers are loaded
  -StartupTimeoutSeconds <n>     Wait timeout for -StartServer health check (default: 180)
  -ContextWindow <n>             ARC_CONTEXT_WINDOW for the server (default: read from model metadata)
  -Device <spec>                 ARC_DEFAULT_DEVICE for the server (default: HETERO:GPU,CPU)
  -StartServer                   Start arc-runner serve automatically and stop it on exit
  -DryRun                        Validate server and print isolated launch configuration without starting claude
  -Help                          Show this help message
"@
    exit 0
}

function Test-RunnerHealth {
    param([string]$Url)
    try {
        $resp = Invoke-WebRequest -Uri "$Url/health" -Method Get -TimeoutSec 3 -UseBasicParsing
        return ($resp.StatusCode -eq 200)
    } catch {
        return $false
    }
}

function Get-RunnerModels {
    param([string]$Url)
    try {
        $data = Invoke-RestMethod -Uri "$Url/v1/models" -Method Get -TimeoutSec 3
        if ($null -ne $data -and $null -ne $data.data) {
            return @($data.data | ForEach-Object { $_.id } | Where-Object { $_ })
        }
    } catch {
        return @()
    }
    return @()
}

if ([string]::IsNullOrWhiteSpace($BaseUrl)) {
    $resolvedBaseUrl = "http://${HostAddr}:${Port}"
} else {
    $resolvedBaseUrl = $BaseUrl.TrimEnd("/")
}

if ([string]::IsNullOrWhiteSpace($HaikuModel)) {
    $resolvedHaikuModel = "claude-3-5-haiku-20241022"
} else {
    $resolvedHaikuModel = $HaikuModel
}

if (-not [string]::IsNullOrWhiteSpace($ProjectDir)) {
    if (-not (Test-Path -LiteralPath $ProjectDir -PathType Container)) {
        Write-Error "Project directory does not exist: $ProjectDir"
        exit 1
    }
    $resolvedProjectDir = (Resolve-Path -LiteralPath $ProjectDir).Path
} else {
    $resolvedProjectDir = (Get-Location).Path
}

$managedEnvNames = @(
    "ANTHROPIC_BASE_URL",
    "ANTHROPIC_AUTH_TOKEN",
    "ANTHROPIC_API_KEY",
    "ANTHROPIC_MODEL",
    "ANTHROPIC_DEFAULT_HAIKU_MODEL",
    "CLAUDE_CODE_MAX_OUTPUT_TOKENS",
    "CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS",
    "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC",
    "CLAUDE_CODE_ATTRIBUTION_HEADER"
)

$savedEnv = @{}
foreach ($name in $managedEnvNames) {
    $item = Get-Item -Path "Env:$name" -ErrorAction SilentlyContinue
    if ($null -ne $item) {
        $savedEnv[$name] = @{ Exists = $true; Value = $item.Value }
    } else {
        $savedEnv[$name] = @{ Exists = $false; Value = $null }
    }
}

$resolvedContextWindow = $ContextWindow
if ($resolvedContextWindow -le 0) {
    $modelsDir = $env:ARC_RUNNER_MODELS_DIR
    if (-not [string]::IsNullOrWhiteSpace($modelsDir)) {
        $configPath = Join-Path (Join-Path $modelsDir $Model) "config.json"
        if (Test-Path -LiteralPath $configPath) {
            $configText = Get-Content -LiteralPath $configPath -Raw
            if ($configText -match '"max_position_embeddings"\s*:\s*(\d+)') {
                $resolvedContextWindow = [int]$Matches[1]
            }
        }
    }
}
$resolvedModelAliases = "claude-sonnet-4-5=$Model,claude-3-5-haiku-20241022=$Model,claude-sonnet-4-5-20250929=$Model"
$env:ARC_CONTEXT_WINDOW = "$resolvedContextWindow"
$env:ARC_MODEL_ALIASES = "$resolvedModelAliases"
$env:ARC_DEFAULT_DEVICE = "$Device"
$resolvedClaudeModel = "claude-sonnet-4-5"
$env:ANTHROPIC_MODEL = "$resolvedClaudeModel"

$startedServerProcess = $null
$tempSettingsPath = $null
$locationPushed = $false

try {
    if (-not (Test-RunnerHealth -Url $resolvedBaseUrl)) {
        if (-not $StartServer) {
            Write-Error "arc-runner server is not reachable at $resolvedBaseUrl. Start it with 'arc-runner serve' or pass -StartServer."
            exit 1
        }

        $runnerCmd = Get-Command arc-runner -ErrorAction SilentlyContinue
        if ($null -eq $runnerCmd) {
            $pythonCmd = Get-Command python -ErrorAction SilentlyContinue
            if ($null -eq $pythonCmd) {
                Write-Error "Neither 'arc-runner' nor 'python' was found in PATH to start the server."
                exit 1
            }
            $startedServerProcess = Start-Process -FilePath $pythonCmd.Source `
                -ArgumentList @("-m", "arc_runner.cli.main", "serve", "--host", $HostAddr, "--port", "$Port", "--default-model", $Model) `
                -PassThru -WindowStyle Hidden
        } else {
            $startedServerProcess = Start-Process -FilePath $runnerCmd.Source `
                -ArgumentList @("serve", "--host", $HostAddr, "--port", "$Port", "--default-model", $Model) `
                -PassThru -WindowStyle Hidden
        }

        $deadline = (Get-Date).AddSeconds($StartupTimeoutSeconds)
        $healthy = $false
        while ((Get-Date) -lt $deadline) {
            if ($startedServerProcess.HasExited) {
                Write-Error "arc-runner serve exited prematurely with code $($startedServerProcess.ExitCode)."
                exit 1
            }
            if (Test-RunnerHealth -Url $resolvedBaseUrl) {
                $healthy = $true
                break
            }
            Start-Sleep -Milliseconds 500
        }
        if (-not $healthy) {
            Write-Error "Timed out waiting for arc-runner serve at $resolvedBaseUrl after $StartupTimeoutSeconds seconds."
            exit 1
        }
    }

    $availableModels = Get-RunnerModels -Url $resolvedBaseUrl
    if ($availableModels.Count -eq 0) {
        Write-Warning "No models reported at $resolvedBaseUrl/v1/models. Pull one first: arc-runner pull $Model"
    } elseif ($availableModels -notcontains $Model) {
        Write-Warning "Model '$Model' was not listed in /v1/models ($($availableModels -join ', ')). If needed, run: arc-runner pull $Model"
    }

    # Unset ANTHROPIC_API_KEY only in this process so ANTHROPIC_AUTH_TOKEN=local activates cleanly
    Remove-Item -Path "Env:ANTHROPIC_API_KEY" -ErrorAction SilentlyContinue

    $isolatedEnv = [ordered]@{
        ANTHROPIC_BASE_URL                       = $resolvedBaseUrl
        ANTHROPIC_AUTH_TOKEN                     = "local"
        ANTHROPIC_MODEL                          = $resolvedClaudeModel
        ANTHROPIC_DEFAULT_HAIKU_MODEL            = $resolvedHaikuModel
        CLAUDE_CODE_MAX_OUTPUT_TOKENS            = "$MaxTokens"
        CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS   = "1"
        CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC = "1"
        CLAUDE_CODE_ATTRIBUTION_HEADER           = "0"
    }

    foreach ($entry in $isolatedEnv.GetEnumerator()) {
        Set-Item -Path ("Env:" + $entry.Key) -Value $entry.Value
    }

    # Use a temporary --settings JSON file to avoid PowerShell 5.1 native-command quote stripping
    # and override any user ~/.claude/settings.json env block without modifying disk state.
    $tempSettingsPath = Join-Path ([System.IO.Path]::GetTempPath()) ("arc-claude-settings-" + [guid]::NewGuid().ToString("N") + ".json")
    $settingsJson = @{ env = $isolatedEnv } | ConvertTo-Json -Depth 4 -Compress
    [System.IO.File]::WriteAllText($tempSettingsPath, $settingsJson, (New-Object System.Text.UTF8Encoding($false)))

    if ($DryRun) {
        Write-Output "DRY_RUN=true"
        Write-Output "BASE_URL=$resolvedBaseUrl"
        Write-Output "MODEL=$Model"
        Write-Output "HAIKU_MODEL=$resolvedHaikuModel"
        Write-Output "PROJECT_DIR=$resolvedProjectDir"
        Write-Output "TOOLS=$Tools"
        Write-Output "EFFORT=$Effort"
        Write-Output "STRICT_MCP_CONFIG=true"
        Write-Output "MCP_CONFIG=$McpConfig"
        Write-Output "TEMP_SETTINGS=$tempSettingsPath"
        Write-Output "CONTEXT_WINDOW=$resolvedContextWindow"
    Write-Output "MODEL_ALIASES=$resolvedModelAliases"
    Write-Output "DEVICE=$Device"
    Write-Output "CLAUDE_MODEL=$resolvedClaudeModel"
    Write-Output "GLOBAL_CLAUDE_CONFIG_UNTOUCHED=true"
        exit 0
    }

    $claudeCmd = Get-Command claude -ErrorAction SilentlyContinue
    if ($null -eq $claudeCmd) {
        Write-Error "Claude Code CLI ('claude') was not found in PATH. Install it first, then re-run this script."
        exit 1
    }

    Push-Location -LiteralPath $resolvedProjectDir
    $locationPushed = $true

    Write-Host "Launching Claude Code (isolated local session)" -ForegroundColor Cyan
    Write-Host "  Endpoint : $resolvedBaseUrl" -ForegroundColor Gray
    Write-Host "  Model    : $Model as $resolvedClaudeModel (Haiku: $resolvedHaikuModel)" -ForegroundColor Gray
    Write-Host "  Project  : $resolvedProjectDir" -ForegroundColor Gray
    Write-Host "  Tools    : $Tools (effort: $Effort, MCP servers: disabled unless -McpConfig)" -ForegroundColor Gray
    Write-Host "  Login    : Existing ~/.claude login/config remains untouched" -ForegroundColor Green

    $launchArgs = @(
        "--settings", $tempSettingsPath,
        "--model", $resolvedClaudeModel,
        "--strict-mcp-config",
        "--tools", $Tools,
        "--effort", $Effort,
        "--setting-sources", $SettingSources,
        "--exclude-dynamic-system-prompt-sections"
    )
    if (-not $AllowSlashCommands) {
        $launchArgs += "--disable-slash-commands"
    }
    if (-not [string]::IsNullOrWhiteSpace($McpConfig)) {
        $launchArgs += @("--mcp-config", $McpConfig)
    }
    if ($null -ne $ClaudeArgs) {
        $launchArgs += $ClaudeArgs
    }

    & $claudeCmd.Source @launchArgs
    $claudeExitCode = if ($null -ne $LASTEXITCODE) { $LASTEXITCODE } else { 0 }
    exit $claudeExitCode
}
finally {
    if ($locationPushed) {
        Pop-Location
    }
    if ($null -ne $tempSettingsPath -and (Test-Path -LiteralPath $tempSettingsPath)) {
        Remove-Item -LiteralPath $tempSettingsPath -Force -ErrorAction SilentlyContinue
    }
    if ($null -ne $startedServerProcess -and -not $startedServerProcess.HasExited) {
        Stop-Process -Id $startedServerProcess.Id -Force -ErrorAction SilentlyContinue
    }
    foreach ($name in $managedEnvNames) {
        $prev = $savedEnv[$name]
        if ($prev.Exists) {
            Set-Item -Path "Env:$name" -Value $prev.Value
        } else {
            Remove-Item -Path "Env:$name" -ErrorAction SilentlyContinue
        }
    }
}
