#!/usr/bin/env bash
# Launch Claude Code against a local Intel Arc Models Runner server without touching
# ~/.claude/settings.json, ~/.claude/.credentials.json, or persistent shell config.

set -euo pipefail

MODEL="qwen-2.5-3b"
HAIKU_MODEL=""
HOST_ADDR="127.0.0.1"
PORT="11434"
BASE_URL=""
MAX_TOKENS="2048"
DEVICE="GPU"
PROJECT_DIR=""
STARTUP_TIMEOUT="30"
START_SERVER="false"
DRY_RUN="false"
CLAUDE_ARGS=()

print_usage() {
  cat <<'EOF'
Usage: ./scripts/run-claude-code.sh [options] [-- <extra claude args>]

Options:
  --model <name>            Model name or alias (default: qwen-2.5-3b)
  --haiku-model <name>      Background Haiku model override (default: same as --model)
  --host <addr>             Runner host (default: 127.0.0.1)
  --port <port>             Runner port (default: 11434)
  --base-url <url>          Full runner URL override (default: http://127.0.0.1:11434)
  --max-tokens <n>          CLAUDE_CODE_MAX_OUTPUT_TOKENS value (default: 2048)
  --device <dev>            Device passed to arc-runner serve with --start-server (default: GPU)
  --project <path>          Directory in which to launch Claude Code
  --startup-timeout <sec>   Wait timeout for --start-server health check (default: 30)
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
    --device)
      DEVICE="${2:?Missing value for --device}"
      shift 2
      ;;
    --project)
      PROJECT_DIR="${2:?Missing value for --project}"
      shift 2
      ;;
    --startup-timeout)
      STARTUP_TIMEOUT="${2:?Missing value for --startup-timeout}"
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
  RESOLVED_HAIKU_MODEL="$MODEL"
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

if ! check_health; then
  if [[ "$START_SERVER" != "true" ]]; then
    echo "Error: arc-runner server is not reachable at ${RESOLVED_BASE_URL}." >&2
    echo "Start it with 'arc-runner serve --device ${DEVICE}' or pass --start-server." >&2
    exit 1
  fi

  if command -v arc-runner >/dev/null 2>&1; then
    arc-runner serve --host "$HOST_ADDR" --port "$PORT" --device "$DEVICE" >/dev/null 2>&1 &
  elif command -v python3 >/dev/null 2>&1; then
    python3 -m arc_runner.cli.main serve --host "$HOST_ADDR" --port "$PORT" --device "$DEVICE" >/dev/null 2>&1 &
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
{"env":{"ANTHROPIC_BASE_URL":"${RESOLVED_BASE_URL}","ANTHROPIC_AUTH_TOKEN":"local","ANTHROPIC_MODEL":"${MODEL}","ANTHROPIC_DEFAULT_HAIKU_MODEL":"${RESOLVED_HAIKU_MODEL}","CLAUDE_CODE_MAX_OUTPUT_TOKENS":"${MAX_TOKENS}","CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS":"1","CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC":"1","CLAUDE_CODE_ATTRIBUTION_HEADER":"0"}}
EOF

if [[ "$DRY_RUN" == "true" ]]; then
  echo "DRY_RUN=true"
  echo "BASE_URL=${RESOLVED_BASE_URL}"
  echo "MODEL=${MODEL}"
  echo "HAIKU_MODEL=${RESOLVED_HAIKU_MODEL}"
  echo "PROJECT_DIR=${RESOLVED_PROJECT_DIR}"
  echo "TEMP_SETTINGS=${TEMP_SETTINGS}"
  echo "GLOBAL_CLAUDE_CONFIG_UNTOUCHED=true"
  exit 0
fi

if ! command -v claude >/dev/null 2>&1; then
  echo "Error: Claude Code CLI ('claude') was not found in PATH." >&2
  exit 1
fi

echo "Launching Claude Code (isolated local session)"
echo "  Endpoint : ${RESOLVED_BASE_URL}"
echo "  Model    : ${MODEL} (Haiku: ${RESOLVED_HAIKU_MODEL})"
echo "  Project  : ${RESOLVED_PROJECT_DIR}"
echo "  Login    : Existing ~/.claude login/config remains untouched"

cd "$RESOLVED_PROJECT_DIR"
env -u ANTHROPIC_API_KEY \
  ANTHROPIC_BASE_URL="$RESOLVED_BASE_URL" \
  ANTHROPIC_AUTH_TOKEN="local" \
  ANTHROPIC_MODEL="$MODEL" \
  ANTHROPIC_DEFAULT_HAIKU_MODEL="$RESOLVED_HAIKU_MODEL" \
  CLAUDE_CODE_MAX_OUTPUT_TOKENS="$MAX_TOKENS" \
  CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS="1" \
  CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC="1" \
  CLAUDE_CODE_ATTRIBUTION_HEADER="0" \
  claude --settings "$TEMP_SETTINGS" --model "$MODEL" ${CLAUDE_ARGS[@]+"${CLAUDE_ARGS[@]}"}
