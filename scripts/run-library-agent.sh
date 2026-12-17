#!/bin/sh
# Run one claude-global-library agent against the local arc-runner through Claude Code.
#
# The library's agent.md files are Claude Code subagent definitions. Claude Code's Task
# dispatch measured unreliable on a 4B local model (the model wrote a raw tool JSON as
# text instead of a tool_use block), so this script flattens the agent instead: the
# agent body becomes the session system prompt, its front-matter tools become the
# Claude Code tool list, and the skill folders stay reachable through Read/Glob/Grep
# because the session starts inside the library directory.
#
# Usage:
#   scripts/run-library-agent.sh --agent tax-optimizer-agent --library <library dir> \
#       [--model qwen3-4b] [--port 11434] [-- extra claude args]
#
# Requirements: arc-runner serve already running with ARC_MODEL_ALIASES covering the
# alias Claude Code sends (the script maps the front-matter `model:` field, e.g.
# sonnet, onto the local model through the alias table).
set -eu

AGENT=""
LIBRARY=""
MODEL="${ARC_RUNNER_AGENT_MODEL:-qwen3-4b}"
PORT="${ARC_RUNNER_AGENT_PORT:-11434}"
EFFORT="${ARC_RUNNER_AGENT_EFFORT:-low}"

while [ $# -gt 0 ]; do
  case "$1" in
    --agent) AGENT="${2:?Missing value for --agent}"; shift 2 ;;
    --library) LIBRARY="${2:?Missing value for --library}"; shift 2 ;;
    --model) MODEL="${2:?Missing value for --model}"; shift 2 ;;
    --port) PORT="${2:?Missing value for --port}"; shift 2 ;;
    --effort) EFFORT="${2:?Missing value for --effort}"; shift 2 ;;
    --) shift; break ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
done

[ -n "$AGENT" ] || { echo "--agent is required" >&2; exit 2; }
[ -n "$LIBRARY" ] || LIBRARY="$PWD"
[ -d "$LIBRARY/agents" ] || { echo "no agents/ under $LIBRARY; pass --library <claude-global-library dir>" >&2; exit 2; }

AGENT_FILE="$LIBRARY/agents/$AGENT/agent.md"
[ -f "$AGENT_FILE" ] || { echo "agent not found: $AGENT_FILE" >&2; exit 2; }

# Front matter sits between the first two --- lines. tools: is a bracketed list.
FM_TOOLS="$(sed -n '2,/^---$/p' "$AGENT_FILE" | sed -n 's/^tools:[[:space:]]*\[\(.*\)\][[:space:]]*$/\1/p')"
FM_MODEL="$(sed -n '2,/^---$/p' "$AGENT_FILE" | sed -n 's/^model:[[:space:]]*//p' | head -1)"

# Web tools need internet and a permission prompt per call; a local offline agent
# session drops them with a note instead of failing silently.
TOOLS="$(printf '%s' "$FM_TOOLS" | tr ',' '\n' | sed 's/^ *//;s/ *$//' | grep -vE '^(WebFetch|WebSearch|Computer|NotebookEdit)$' | paste -sd, -)"
DROPPED="$(printf '%s' "$FM_TOOLS" | tr ',' '\n' | sed 's/^ *//;s/ *$//' | grep -cE '^(WebFetch|WebSearch|Computer|NotebookEdit)$' || true)"
[ "$DROPPED" -gt 0 ] && echo "note: dropped $DROPPED internet-dependent tool(s) for the local session" >&2

# Body = everything after the closing front-matter fence.
BODY="$(awk 'BEGIN{n=0} /^---$/{n++; next} n>=2{print}' "$AGENT_FILE")"

SKILLS="$(sed -n '2,/^---$/p' "$AGENT_FILE" | sed -n 's/^skills:[[:space:]]*//p' | head -1 | tr ',' '\n' | sed 's/^ *//;s/ *$//' | grep -v '^$' || true)"
SKILL_NOTE=""
if [ -n "$SKILLS" ]; then
  SKILL_NOTE=""
  SKILL_NOTE="$SKILL_NOTE

Skill documents live under skills/<name>/SKILL.md inside this working directory. Read a skill file with the Read tool before answering anything in its domain. Skills for this agent: $(printf '%s' "$SKILLS" | paste -sd, -)."
fi

RESOLVED_MODEL="$MODEL"
[ -n "$FM_MODEL" ] && RESOLVED_MODEL="${ARC_RUNNER_AGENT_MODEL:-qwen3-4b}"

cd "$LIBRARY"
export ANTHROPIC_BASE_URL="http://127.0.0.1:$PORT"
export ANTHROPIC_AUTH_TOKEN="${ANTHROPIC_AUTH_TOKEN:-local}"
export ANTHROPIC_MODEL="$RESOLVED_MODEL"
export ANTHROPIC_DEFAULT_HAIKU_MODEL="$RESOLVED_MODEL"
export CLAUDE_CODE_MAX_OUTPUT_TOKENS="${ARC_RUNNER_MAX_OUTPUT_TOKENS:-4096}"
export CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1
export CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS=1
export CLAUDE_CODE_ATTRIBUTION_HEADER=0

echo "agent   : $AGENT"
echo "library : $LIBRARY"
echo "model   : $RESOLVED_MODEL"
echo "tools   : $TOOLS (effort: $EFFORT)"

exec claude --strict-mcp-config --tools "$TOOLS" --allowedTools "$TOOLS" \
  --effort "$EFFORT" --setting-sources local --disable-slash-commands \
  --append-system-prompt "$BODY$SKILL_NOTE" "$@"
