#!/usr/bin/env bash
# Launch Claude Code against a local Intel Arc Models Runner server without touching
# ~/.claude/settings.json, ~/.claude/.credentials.json, or persistent shell config.

set -euo pipefail

MODEL="qwen-2.5-coder-3b"
HAIKU_MODEL=""
HOST_ADDR="127.0.0.1"
PORT="11434"
BASE_URL=""
MAX_TOKENS="2048"
# Claude Code 2.1.353 sends a 12,166-12,374-token trimmed request in a clean project directory (measured
# 2026-12-20); 12,288 tokens of the window are reserved before choosing max_tokens. A directory with a
# large CLAUDE.md can reach ~31.5k tokens: lower --max-tokens by hand there.
RESERVED_PROMPT_TOKENS=12288
MIN_MAX_TOKENS=256
PROJECT_DIR=""
TOOLS="Read,Edit,Write,Bash,Glob,Grep"
EFFORT="low"
SETTING_SOURCES="project,local"
ALLOW_SLASH_COMMANDS="false"
MCP_CONFIG=""
STARTUP_TIMEOUT="180"
START_SERVER="false"
DRY_RUN="false"
CONTEXT_WINDOW=""
DEVICE="HETERO:GPU,CPU"
CLAUDE_ARGS=()

print_usage() {
  cat <<'EOF'
Usage: ./scripts/run-claude-code.sh [options] [-- <extra claude args>]

Options:
  --model <name>            Model name or alias (default: qwen-2.5-coder-3b)
  --haiku-model <name>      Background Haiku model override (default: same as --model)
  --host <addr>             Runner host (default: 127.0.0.1)
  --port <port>             Runner port (default: 11434)
  --base-url <url>          Full runner URL override (default: http://127.0.0.1:11434)
  --max-tokens <n>          CLAUDE_CODE_MAX_OUTPUT_TOKENS value (default: 2048, capped to window minus 12288 reserved prompt tokens)
  --project <path>          Directory in which to launch Claude Code
  --tools <list>            Built-in tools exposed to the model (default: Read,Edit,Write,Bash,Glob,Grep)
  --effort <level>          Session effort: low, medium, high, xhigh, max (default: low)
  --setting-sources <list>  Claude setting sources to load (default: project,local)
  --allow-slash-commands    Include slash command/skill prompts (disabled by default)
  --mcp-config <path>       Optional MCP config JSON; without it no MCP servers are loaded
  --startup-timeout <sec>   Wait timeout for --start-server health check (default: 180)
  --context-window <n>      ARC_CONTEXT_WINDOW for the server (default: read from model metadata)
  --device <spec>           ARC_DEFAULT_DEVICE for the server (default: HETERO:GPU,CPU, 3.3x faster prefill)
  --start-server            Start arc-runner serve automatically and stop it on exit
  --dry-run                 Validate server and print isolated launch configuration
  -h, --help                Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --model)
      MODEL="${2:?Missing value for --model}"
      shift 2
      ;;
    --haiku-model)
      HAIKU_MODEL="${2:?Missing value for --haiku-model}"
      shift 2
      ;;
    --host)
      HOST_ADDR="${2:?Missing value for --host}"
      shift 2
      ;;
    --port)
      PORT="${2:?Missing value for --port}"
      shift 2
      ;;
    --base-url)
      BASE_URL="${2:?Missing value for --base-url}"
      shift 2
      ;;
    --max-tokens)
      MAX_TOKENS="${2:?Missing value for --max-tokens}"
      shift 2
      ;;
    --project)
      PROJECT_DIR="${2:?Missing value for --project}"
      shift 2
      ;;
    --tools)
      TOOLS="${2:?Missing value for --tools}"
      shift 2
      ;;
    --effort)
      EFFORT="${2:?Missing value for --effort}"
      case "$EFFORT" in
        low|medium|high|xhigh|max) ;;
        *)
          echo "Error: --effort must be one of low, medium, high, xhigh, max" >&2
          exit 1
          ;;
      esac
      shift 2
      ;;
    --setting-sources)
      SETTING_SOURCES="${2:?Missing value for --setting-sources}"
      shift 2
      ;;
    --allow-slash-commands)
      ALLOW_SLASH_COMMANDS="true"
      shift
      ;;
    --mcp-config)
      MCP_CONFIG="${2:?Missing value for --mcp-config}"
      shift 2
      ;;
    --startup-timeout)
      STARTUP_TIMEOUT="${2:?Missing value for --startup-timeout}"
      shift 2
      ;;
    --context-window)
      CONTEXT_WINDOW="${2:?Missing value for --context-window}"
      shift 2
      ;;
    --device)
      DEVICE="${2:?Missing value for --device}"
      shift 2
      ;;
    --start-server)
      START_SERVER="true"
      shift
      ;;
    --dry-run)
      DRY_RUN="true"
      shift
      ;;
    -h|--help)
      print_usage
      exit 0
      ;;
    --)
      shift
      CLAUDE_ARGS+=("$@")
      break
      ;;
    *)
      CLAUDE_ARGS+=("$1")
      shift
      ;;
  esac
done

if [[ -z "$BASE_URL" ]]; then
  RESOLVED_BASE_URL="http://${HOST_ADDR}:${PORT}"
else
  RESOLVED_BASE_URL="${BASE_URL%/}"
fi

if [[ -z "$HAIKU_MODEL" ]]; then
  RESOLVED_HAIKU_MODEL="claude-3-5-haiku-20241022"
else
  RESOLVED_HAIKU_MODEL="$HAIKU_MODEL"
fi

if [[ -n "$PROJECT_DIR" ]]; then
  if [[ ! -d "$PROJECT_DIR" ]]; then
    echo "Error: Project directory does not exist: $PROJECT_DIR" >&2
    exit 1
  fi
  RESOLVED_PROJECT_DIR="$(cd "$PROJECT_DIR" && pwd)"
else
  RESOLVED_PROJECT_DIR="$(pwd)"
fi

resolve_context_window() {
  if [[ -n "$CONTEXT_WINDOW" ]]; then
    echo "$CONTEXT_WINDOW"
    return 0
  fi
  local models_dir="${ARC_RUNNER_MODELS_DIR:-}"
  if [[ -z "$models_dir" ]]; then
    echo ""
    return 0
  fi
  local config_path="${models_dir}/${MODEL}/config.json"
  if [[ ! -f "$config_path" ]]; then
    echo ""
    return 0
  fi
  grep -o '"max_position_embeddings"[[:space:]]*:[[:space:]]*[0-9]*' "$config_path" 2>/dev/null     | grep -o '[0-9]*$' | head -n 1
}

RESOLVED_CONTEXT_WINDOW="$(resolve_context_window)"

cap_max_tokens_for_window() {
  if [[ ! "$RESOLVED_CONTEXT_WINDOW" =~ ^[0-9]+$ ]] || (( RESOLVED_CONTEXT_WINDOW <= 0 )); then
    return 0
  fi
  local cap=$(( RESOLVED_CONTEXT_WINDOW - RESERVED_PROMPT_TOKENS ))
  (( cap < MIN_MAX_TOKENS )) && cap=$MIN_MAX_TOKENS
  if (( MAX_TOKENS > cap )); then
    echo "MAX_TOKENS capped from ${MAX_TOKENS} to ${cap}: ${RESOLVED_CONTEXT_WINDOW}-token window minus ${RESERVED_PROMPT_TOKENS} reserved prompt tokens" >&2
    MAX_TOKENS="$cap"
  fi
}
cap_max_tokens_for_window

RESOLVED_MODEL_ALIASES="claude-sonnet-4-5=${MODEL},claude-3-5-haiku-20241022=${MODEL},claude-sonnet-4-5-20250929=${MODEL}"
RESOLVED_DEVICE="${DEVICE}"
RESOLVED_CLAUDE_MODEL="claude-sonnet-4-5"

SERVER_PID=""
TEMP_SETTINGS=""

cleanup() {
  if [[ -n "$TEMP_SETTINGS" && -f "$TEMP_SETTINGS" ]]; then
    rm -f "$TEMP_SETTINGS"
  fi
  if [[ -n "$SERVER_PID" ]] && kill -0 "$SERVER_PID" 2>/dev/null; then
    kill "$SERVER_PID" 2>/dev/null || true
    wait "$SERVER_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

check_health() {
  if command -v curl >/dev/null 2>&1; then
    curl -fsS --max-time 3 "${RESOLVED_BASE_URL}/health" >/dev/null 2>&1
    return $?
  fi
  if command -v python3 >/dev/null 2>&1; then
    python3 -c "import urllib.request; urllib.request.urlopen('${RESOLVED_BASE_URL}/health', timeout=3)" >/dev/null 2>&1
    return $?
  fi
  return 1
}

if [[ "$DRY_RUN" != "true" ]] && ! check_health; then
  if [[ "$START_SERVER" != "true" ]]; then
    echo "Error: arc-runner server is not reachable at ${RESOLVED_BASE_URL}." >&2
    echo "Start it with 'arc-runner serve' or pass --start-server." >&2
    exit 1
  fi

  if command -v arc-runner >/dev/null 2>&1; then
    ARC_CONTEXT_WINDOW="$RESOLVED_CONTEXT_WINDOW" ARC_MODEL_ALIASES="$RESOLVED_MODEL_ALIASES" ARC_DEFAULT_DEVICE="$RESOLVED_DEVICE"       arc-runner serve --host "$HOST_ADDR" --port "$PORT" --default-model "$MODEL" >/dev/null 2>&1 &
  elif command -v python3 >/dev/null 2>&1; then
    ARC_CONTEXT_WINDOW="$RESOLVED_CONTEXT_WINDOW" ARC_MODEL_ALIASES="$RESOLVED_MODEL_ALIASES" ARC_DEFAULT_DEVICE="$RESOLVED_DEVICE"       python3 -m arc_runner.cli.main serve --host "$HOST_ADDR" --port "$PORT" --default-model "$MODEL" >/dev/null 2>&1 &
  else
    echo "Error: Neither 'arc-runner' nor 'python3' was found in PATH." >&2
    exit 1
  fi
  SERVER_PID="$!"

  HEALTHY="false"
  for ((i = 0; i < STARTUP_TIMEOUT * 2; i++)); do
    if ! kill -0 "$SERVER_PID" 2>/dev/null; then
      echo "Error: arc-runner serve exited prematurely." >&2
      exit 1
    fi
    if check_health; then
      HEALTHY="true"
      break
    fi
    sleep 0.5
  done

  if [[ "$HEALTHY" != "true" ]]; then
    echo "Error: Timed out waiting for arc-runner serve at ${RESOLVED_BASE_URL}." >&2
    exit 1
  fi
fi

TEMP_SETTINGS="$(mktemp "${TMPDIR:-/tmp}/arc-claude-settings.XXXXXX.json")"
cat >"$TEMP_SETTINGS" <<EOF
{"env":{"ANTHROPIC_BASE_URL":"${RESOLVED_BASE_URL}","ANTHROPIC_AUTH_TOKEN":"local","ANTHROPIC_MODEL":"${RESOLVED_CLAUDE_MODEL}","ANTHROPIC_DEFAULT_HAIKU_MODEL":"${RESOLVED_HAIKU_MODEL}","CLAUDE_CODE_MAX_OUTPUT_TOKENS":"${MAX_TOKENS}","CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS":"1","CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC":"1","CLAUDE_CODE_ATTRIBUTION_HEADER":"0"}}
EOF

if [[ "$DRY_RUN" == "true" ]]; then
  echo "DRY_RUN=true"
  echo "BASE_URL=${RESOLVED_BASE_URL}"
  echo "MODEL=${MODEL}"
  echo "HAIKU_MODEL=${RESOLVED_HAIKU_MODEL}"
  echo "PROJECT_DIR=${RESOLVED_PROJECT_DIR}"
  echo "TOOLS=${TOOLS}"
  echo "EFFORT=${EFFORT}"
  echo "STRICT_MCP_CONFIG=true"
  echo "MCP_CONFIG=${MCP_CONFIG}"
  echo "TEMP_SETTINGS=${TEMP_SETTINGS}"
  echo "CONTEXT_WINDOW=${RESOLVED_CONTEXT_WINDOW}"
  echo "MAX_TOKENS=${MAX_TOKENS}"
  echo "MODEL_ALIASES=${RESOLVED_MODEL_ALIASES}"
  echo "DEVICE=${RESOLVED_DEVICE}"
  echo "CLAUDE_MODEL=${RESOLVED_CLAUDE_MODEL}"
  echo "GLOBAL_CLAUDE_CONFIG_UNTOUCHED=true"
  exit 0
fi

if ! command -v claude >/dev/null 2>&1; then
  echo "Error: Claude Code CLI ('claude') was not found in PATH." >&2
  exit 1
fi

echo "Launching Claude Code (isolated local session)" >&2
echo "  Endpoint : ${RESOLVED_BASE_URL}" >&2
echo "  Model    : ${MODEL} as ${RESOLVED_CLAUDE_MODEL} (Haiku: ${RESOLVED_HAIKU_MODEL})" >&2
echo "  Project  : ${RESOLVED_PROJECT_DIR}" >&2
echo "  Tools    : ${TOOLS} (effort: ${EFFORT}, MCP servers: disabled unless --mcp-config)" >&2
echo "  Login    : Existing ~/.claude login/config remains untouched" >&2

LAUNCH_ARGS=(--settings "$TEMP_SETTINGS" --model "$RESOLVED_CLAUDE_MODEL" --strict-mcp-config --tools "$TOOLS" --effort "$EFFORT" --setting-sources "$SETTING_SOURCES" --exclude-dynamic-system-prompt-sections)
if [[ "$ALLOW_SLASH_COMMANDS" != "true" ]]; then
  LAUNCH_ARGS+=(--disable-slash-commands)
fi
if [[ -n "$MCP_CONFIG" ]]; then
  LAUNCH_ARGS+=(--mcp-config "$MCP_CONFIG")
fi

cd "$RESOLVED_PROJECT_DIR"
env -u ANTHROPIC_API_KEY \
  ANTHROPIC_BASE_URL="$RESOLVED_BASE_URL" \
  ANTHROPIC_AUTH_TOKEN="local" \
  ANTHROPIC_MODEL="$RESOLVED_CLAUDE_MODEL" \
  ANTHROPIC_DEFAULT_HAIKU_MODEL="$RESOLVED_HAIKU_MODEL" \
  CLAUDE_CODE_MAX_OUTPUT_TOKENS="$MAX_TOKENS" \
  CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS="1" \
  CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC="1" \
  CLAUDE_CODE_ATTRIBUTION_HEADER="0" \
  claude "${LAUNCH_ARGS[@]}" ${CLAUDE_ARGS[@]+"${CLAUDE_ARGS[@]}"}
