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
    [string]$Model = "",
    [string]$HaikuModel = "",
    [string]$ModelsDir = "",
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
    [ValidateRange(0, 2147483647)]
    [int]$StartupTimeoutSeconds = 0,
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
  -Model <name>                  Model name or alias; omit it to pick interactively from installed models
  -HaikuModel <name>             Background Haiku model override (default: same as -Model)
  -ModelsDir <path>              Models directory used by -StartServer and offline listing
                                 (default: ARC_RUNNER_MODELS_DIR, D:\ai-models\arc-runner, project models, then user models)
  -HostAddr <addr>               Runner host (default: 127.0.0.1)
  -Port <port>                   Runner port (default: 11434)
  -BaseUrl <url>                 Full runner URL override (default: http://127.0.0.1:11434)
  -MaxTokens <n>                 CLAUDE_CODE_MAX_OUTPUT_TOKENS value (default: 2048, capped to window minus 12288 reserved prompt tokens)
  -ProjectDir <path>             Directory in which to launch Claude Code
  -Tools <list>                  Built-in tools exposed to the model (default: Read,Edit,Write,Bash,Glob,Grep)
  -Effort <level>                Session effort: low, medium, high, xhigh, max (default: low)
  -SettingSources <sources>      Claude setting sources to load (default: project,local)
  -AllowSlashCommands            Include slash command/skill prompts (disabled by default)
  -McpConfig <path>              Optional MCP config JSON; without it no MCP servers are loaded
  -StartupTimeoutSeconds <n>     Server startup limit in seconds (default: 0 = wait until ready)
  -ContextWindow <n>             ARC_CONTEXT_WINDOW for the server (default: read from model metadata)
  -Device <spec>                 ARC_DEFAULT_DEVICE for the server (default: HETERO:GPU,CPU)
  -StartServer                   Start arc-runner serve and stop it on exit (automatic for the default local URL)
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
        $data = Invoke-RestMethod -Uri "$Url/v1/models" -Method Get -TimeoutSec 15
        if ($null -ne $data -and $null -ne $data.data) {
            return @($data.data | ForEach-Object { $_.id } | Where-Object { $_ })
        }
    } catch {
        Write-Warning "Could not read model list from ${Url}: $($_.Exception.Message)"
        return @()
    }
    return @()
}

function Get-DiskModels {
    param([string]$Dir)
    if ([string]::IsNullOrWhiteSpace($Dir) -or -not (Test-Path -LiteralPath $Dir -PathType Container)) {
        return @()
    }
    return @(Get-ChildItem -LiteralPath $Dir -Directory -ErrorAction SilentlyContinue |
        Where-Object {
            $configPath = Join-Path $_.FullName "config.json"
            if (Test-Path -LiteralPath $configPath) {
                try {
                    $config = Get-Content -LiteralPath $configPath -Raw | ConvertFrom-Json
                    ($config.architectures -join ',') -match 'ForCausalLM|Gemma3ForConditionalGeneration' -and
                        @(Get-ChildItem -LiteralPath $_.FullName -Filter "*.xml" -File).Count -gt 0
                } catch { $false }
            }
        } |
        ForEach-Object { $_.Name } | Sort-Object)
}

function Select-RunnerModel {
    param([string[]]$Models, [bool]$NonInteractive = $false)
    $defaultName = if ($Models -contains "qwen3-4b") { "qwen3-4b" } else { $Models[0] }
    if ($NonInteractive) {
        Write-Host "MODEL_SELECTED=$defaultName (auto default; pass -Model to override)"
        return $defaultName
    }
    Write-Host ""
    Write-Host "Installed models:" -ForegroundColor Cyan
    for ($i = 0; $i -lt $Models.Count; $i++) {
        $marker = if ($Models[$i] -eq $defaultName) { "  <- default" } else { "" }
        Write-Host ("  [{0}] {1}{2}" -f ($i + 1), $Models[$i], $marker) -ForegroundColor Gray
    }
    while ($true) {
        $choice = Read-Host "Select model [1-$($Models.Count)] (Enter = $defaultName)"
        if ([string]::IsNullOrWhiteSpace($choice)) { return $defaultName }
        $idx = 0
        if ([int]::TryParse($choice, [ref]$idx)) {
            if ($idx -ge 1 -and $idx -le $Models.Count) { return $Models[$idx - 1] }
            Write-Warning "Number out of range: $choice"
            continue
        }
        $match = $Models | Where-Object { $_ -ieq $choice } | Select-Object -First 1
        if ($null -ne $match) { return $match }
        Write-Warning "Unknown model '$choice'; type a number from the list or an exact name."
    }
}

if ([string]::IsNullOrWhiteSpace($BaseUrl)) {
    $resolvedBaseUrl = "http://${HostAddr}:${Port}"
} else {
    $resolvedBaseUrl = $BaseUrl.TrimEnd("/")
}

if ([string]::IsNullOrWhiteSpace($ModelsDir)) {
    $resolvedModelsDir = $env:ARC_RUNNER_MODELS_DIR
} else {
    $resolvedModelsDir = $ModelsDir
}
if ([string]::IsNullOrWhiteSpace($resolvedModelsDir)) {
    $projectModels = Join-Path (Split-Path -Parent $PSScriptRoot) "models"
    if (Test-Path -LiteralPath "D:\ai-models\arc-runner" -PathType Container) {
        $resolvedModelsDir = "D:\ai-models\arc-runner"
    } elseif (Test-Path -LiteralPath $projectModels -PathType Container) {
        $resolvedModelsDir = $projectModels
    } else {
        $resolvedModelsDir = Join-Path $HOME ".arc-runner\models"
    }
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
    "CLAUDE_CODE_ATTRIBUTION_HEADER",
    "ARC_RUNNER_MODELS_DIR",
    "ARC_CONTEXT_WINDOW",
    "ARC_MODEL_ALIASES",
    "ARC_DEFAULT_DEVICE"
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

$startedServerProcess = $null
$tempSettingsPath = $null
$locationPushed = $false

try {
    $serverHealthy = Test-RunnerHealth -Url $resolvedBaseUrl
    $shouldStartServer = $StartServer -or ([string]::IsNullOrWhiteSpace($BaseUrl) -and -not $DryRun -and $HostAddr -in @('127.0.0.1', 'localhost', '::1'))
    if (-not $serverHealthy -and -not $shouldStartServer) {
        throw "arc-runner server is not reachable at $resolvedBaseUrl. Start it with 'arc-runner serve' or pass -StartServer."
    }
    $diskModels = @(Get-DiskModels -Dir $resolvedModelsDir)
    $availableModels = @()
    if ($serverHealthy) {
        $availableModels = @(Get-RunnerModels -Url $resolvedBaseUrl)
        if ($availableModels.Count -eq 0 -and ([uri]$resolvedBaseUrl).IsLoopback) {
            Write-Warning "Local server returned no model IDs; using installed models from $resolvedModelsDir."
            $availableModels = $diskModels
        }
    } else {
        $availableModels = $diskModels
    }
    if ([string]::IsNullOrWhiteSpace($Model)) {
        if ($availableModels.Count -eq 0) { throw "No installed chat models found in $resolvedModelsDir or at $resolvedBaseUrl." }
        $Model = Select-RunnerModel -Models $availableModels -NonInteractive ([bool]$DryRun)
    }
    if ($availableModels -notcontains $Model) {
        throw "Model '$Model' is not available. Installed models: $($availableModels -join ', ')"
    }
    # Gemma's multimodal export is verified on GPU; keep an explicit device override.
    if (-not $PSBoundParameters.ContainsKey('Device') -and
        $Model -like 'gemma*' -and
        (Test-Path -LiteralPath (Join-Path (Join-Path $resolvedModelsDir $Model) 'openvino_text_embeddings_model.xml'))) {
        $Device = 'GPU'
    }
    $resolvedContextWindow = $ContextWindow
    if ($resolvedContextWindow -eq 0) {
        $configPath = Join-Path (Join-Path $resolvedModelsDir $Model) "config.json"
        if (Test-Path -LiteralPath $configPath) {
            $config = Get-Content -LiteralPath $configPath -Raw | ConvertFrom-Json
            if ($config.text_config.max_position_embeddings) {
                $resolvedContextWindow = [int]$config.text_config.max_position_embeddings
            } elseif ($config.max_position_embeddings) {
                $resolvedContextWindow = [int]$config.max_position_embeddings
            }
        }
    }
    # Claude Code 2.1.353 sends a 12,166-12,374-token trimmed request in a clean project directory (measured
    # 2026-12-20); 12,288 tokens of the window are reserved before choosing max_tokens.
    $reservedPromptTokens = 12288
    $minMaxTokens = 256
    if ($resolvedContextWindow -gt 0) {
        $maxTokensCap = [Math]::Max($minMaxTokens, $resolvedContextWindow - $reservedPromptTokens)
        if ($MaxTokens -gt $maxTokensCap) {
            Write-Warning "MaxTokens capped from $MaxTokens to ${maxTokensCap}: $resolvedContextWindow-token window minus $reservedPromptTokens reserved prompt tokens"
            $MaxTokens = $maxTokensCap
        }
    }
    $resolvedModelAliases = "claude-sonnet-4-5=$Model,claude-3-5-haiku-20241022=$Model,claude-haiku-4-5-20251001=$Model"
    # Existing servers cannot inherit new aliases; use their advertised model ID directly.
    $resolvedClaudeModel = if ($serverHealthy) { $Model } else { "claude-sonnet-4-5" }
    if ([string]::IsNullOrWhiteSpace($HaikuModel) -and $serverHealthy) { $resolvedHaikuModel = $Model }

    if (-not $serverHealthy) {
        $env:ARC_RUNNER_MODELS_DIR = $resolvedModelsDir
        $env:ARC_DEFAULT_DEVICE = "$Device"
        $env:ARC_MODEL_ALIASES = $resolvedModelAliases
        if ($resolvedContextWindow -gt 0) { $env:ARC_CONTEXT_WINDOW = "$resolvedContextWindow" }
        else { Remove-Item Env:ARC_CONTEXT_WINDOW -ErrorAction SilentlyContinue }
        $runnerCmd = Get-Command arc-runner -ErrorAction SilentlyContinue
        if ($null -eq $runnerCmd) {
            $pythonCmd = Get-Command python -ErrorAction SilentlyContinue
            if ($null -eq $pythonCmd) {
                Write-Error "Neither 'arc-runner' nor 'python' was found in PATH to start the server."
                exit 1
            }
            $serverExecutable = $pythonCmd.Source
            $serverArgs = @("-m", "arc_runner.cli.main", "serve", "--host", $HostAddr, "--port", "$Port", "--default-model", $Model)
        } else {
            $serverExecutable = $runnerCmd.Source
            $serverArgs = @("serve", "--host", $HostAddr, "--port", "$Port", "--default-model", $Model)
        }
        # A separate visible CMD shows server logs. Encode the inner invocation so
        # paths/model names cannot be interpreted as CMD metacharacters.
        $serverInvocation = '& ' + "'" + $serverExecutable.Replace("'", "''") + "' " +
            (($serverArgs | ForEach-Object { "'" + $_.Replace("'", "''") + "'" }) -join ' ') + '; exit $LASTEXITCODE'
        $encodedInvocation = [Convert]::ToBase64String([Text.Encoding]::Unicode.GetBytes($serverInvocation))
        $startedServerProcess = Start-Process -FilePath $env:ComSpec `
            -ArgumentList "/d /c powershell.exe -NoProfile -EncodedCommand $encodedInvocation" `
            -WorkingDirectory (Split-Path -Parent $PSScriptRoot) -PassThru -WindowStyle Normal

        $startupWatch = [Diagnostics.Stopwatch]::StartNew()
        $nextProgressSeconds = 0
        $healthy = $false
        while ($StartupTimeoutSeconds -eq 0 -or $startupWatch.Elapsed.TotalSeconds -lt $StartupTimeoutSeconds) {
            if ($startedServerProcess.HasExited) {
                Write-Error "arc-runner serve exited prematurely with code $($startedServerProcess.ExitCode)."
                exit 1
            }
            if (Test-RunnerHealth -Url $resolvedBaseUrl) {
                $healthy = $true
                break
            }
            if ($startupWatch.Elapsed.TotalSeconds -ge $nextProgressSeconds) {
                Write-Host ("Waiting for {0} to load/compile ({1:N0}s elapsed). Server logs are in the CMD window. Ctrl+C to cancel." -f $Model, $startupWatch.Elapsed.TotalSeconds) -ForegroundColor Yellow
                $nextProgressSeconds = $startupWatch.Elapsed.TotalSeconds + 15
            }
            Start-Sleep -Milliseconds 500
        }
        if (-not $healthy) {
            Write-Error "Timed out waiting for arc-runner serve at $resolvedBaseUrl after $StartupTimeoutSeconds seconds."
            exit 1
        }
    }

    $availableModels = @(Get-RunnerModels -Url $resolvedBaseUrl)
    if ($availableModels.Count -eq 0) {
        Write-Warning "Server model listing is unavailable or empty; continuing with selected model '$Model'."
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
        Write-Output "MAX_TOKENS=$MaxTokens"
        Write-Output "MODEL_ALIASES=$resolvedModelAliases"
        Write-Output "MODELS_DIR=$resolvedModelsDir"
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
        # Stop CMD and its PowerShell/runner descendants, not unrelated servers.
        & taskkill.exe /PID $startedServerProcess.Id /T /F 2>$null | Out-Null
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
