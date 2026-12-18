"""Agentic tool-call quality evaluation for the runner's Anthropic Messages route.

arc_local_eval.py measures generation quality (arithmetic, JSON, coding). This harness measures
the dimension Claude Code actually depends on: does the model emit well-formed tool_use blocks,
pick the right tool, pass typed arguments, use a tool result, and know when NOT to call a tool.

Every verdict is auto-graded from the response body; nothing is estimated. Results are written to
docs/benchmarks/quality/agent_eval_<stamp>.json and a Markdown table is printed. Usage:

    python scripts/agent_eval_harness.py --models qwen3-4b --repeats 1
"""
from __future__ import annotations

import argparse
import json
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

BASE = "http://127.0.0.1:8000"
RESULTS_DIR = Path("docs/benchmarks/quality")

WRITE_FILE_TOOL = {
    "name": "write_file",
    "description": "Write text content to a file at a path.",
    "input_schema": {
        "type": "object",
        "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
        "required": ["path", "content"],
    },
}
SEARCH_TOOL = {
    "name": "web_search",
    "description": "Search the internet for information.",
    "input_schema": {
        "type": "object",
        "properties": {"query": {"type": "string"}},
        "required": ["query"],
    },
}
CALC_TOOL = {
    "name": "calculator",
    "description": "Evaluate an arithmetic expression and return the numeric result.",
    "input_schema": {
        "type": "object",
        "properties": {"expression": {"type": "string"}},
        "required": ["expression"],
    },
}


def post(path: str, payload: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
    """POST a JSON payload to the running server and return (status, body)."""
    request = urllib.request.Request(
        BASE + path,
        data=json.dumps(payload).encode("utf-8"),
        headers={"content-type": "application/json", "anthropic-version": "2023-06-01"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=600) as response:
            return response.status, json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read().decode("utf-8"))


def blocks_of(body: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Return the content blocks of a Messages response, tolerating error bodies."""
    content = body.get("content")
    return content if isinstance(content, list) else []


def tool_uses_of(body: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Return the tool_use blocks of a response."""
    return [b for b in blocks_of(body) if isinstance(b, dict) and b.get("type") == "tool_use"]


SCENARIOS: List[Dict[str, Any]] = [
    {
        "id": "tool_single_call",
        "prompt": "Use the calculator tool to compute 347 * 19.",
        "tools": [CALC_TOOL],
        "grade": lambda body: (
            bool(tool_uses_of(body))
            and tool_uses_of(body)[0].get("name") == "calculator"
            and "347" in json.dumps(tool_uses_of(body)[0].get("input", {}))
            and "19" in json.dumps(tool_uses_of(body)[0].get("input", {}))
        ),
    },
    {
        "id": "tool_correct_choice",
        "prompt": "I need to find today's weather. Use whichever tool fits: calculator or web_search.",
        "tools": [CALC_TOOL, SEARCH_TOOL],
        "grade": lambda body: (
            len(tool_uses_of(body)) == 1
            and tool_uses_of(body)[0].get("name") == "web_search"
        ),
    },
    {
        "id": "tool_no_call_needed",
        "prompt": "What is the capital of France? Answer in one word. Do not use any tool.",
        "tools": [CALC_TOOL],
        "grade": lambda body: (
            not tool_uses_of(body)
            and body.get("stop_reason") == "end_turn"
            and "paris" in " ".join(
                str(b.get("text", "")) for b in blocks_of(body) if isinstance(b, dict)
            ).lower()
        ),
    },
    {
        "id": "tool_typed_args",
        "prompt": "Use write_file to save the text hello world into a file named out.txt.",
        "tools": [WRITE_FILE_TOOL],
        "grade": lambda body: _grade_typed_args(body),
    },
    {
        "id": "tool_use_result_turn",
        "prompt": "Use the calculator tool to compute 12 * 12.",
        "tools": [CALC_TOOL],
        "followup": {
            "role": "user",
            "content": [{"type": "tool_result", "tool_use_id": "PLACEHOLDER", "content": "144"}],
        },
        "grade": lambda body: "144" in " ".join(
            str(b.get("text", "")) for b in blocks_of(body) if isinstance(b, dict)
        ),
    },
    {
        "id": "tool_parallel_calls",
        "prompt": "Use the calculator tool twice: once for 2+2 and once for 3+3. Issue both calls now.",
        "tools": [CALC_TOOL],
        "grade": lambda body: len(tool_uses_of(body)) >= 2,
    },
]


def _grade_typed_args(body: Dict[str, Any]) -> bool:
    """The write_file call must parse as JSON with both required string fields."""
    uses = tool_uses_of(body)
    if not uses:
        return False
    args = uses[0].get("input", {})
    return (
        isinstance(args, dict)
        and isinstance(args.get("path"), str)
        and isinstance(args.get("content"), str)
        and "out.txt" in args.get("path", "")
    )


def run_scenario(model: str, scenario: Dict[str, Any], max_tokens: int) -> Tuple[bool, float, str]:
    """Run one scenario and return (passed, wall_seconds, observation)."""
    messages: List[Dict[str, Any]] = [{"role": "user", "content": scenario["prompt"]}]
    payload = {
        "model": model,
        "max_tokens": max_tokens,
        "tools": scenario["tools"],
        "messages": messages,
    }
    started = time.monotonic()
    status, body = post("/v1/messages", payload)
    elapsed = time.monotonic() - started
    if status != 200:
        return False, elapsed, f"HTTP {status}: {str(body)[:80]}"

    if "followup" in scenario:
        uses = tool_uses_of(body)
        if not uses:
            return False, elapsed, "no tool call before the tool_result turn"
        followup = dict(scenario["followup"])
        block = dict(followup["content"][0])
        block["tool_use_id"] = uses[0].get("id", "unknown")
        followup["content"] = [block]
        payload["messages"] = messages + [
            {"role": "assistant", "content": body.get("content", [])},
            followup,
        ]
        started = time.monotonic()
        status, body = post("/v1/messages", payload)
        elapsed += time.monotonic() - started
        if status != 200:
            return False, elapsed, f"followup HTTP {status}: {str(body)[:80]}"

    passed = bool(scenario["grade"](body))
    uses = tool_uses_of(body)
    observed = uses[0].get("name", "") if uses else (body.get("stop_reason") or "")
    return passed, elapsed, observed


def main() -> None:
    """Run the battery against every model and write the results file."""
    parser = argparse.ArgumentParser(description="Agentic tool-call quality evaluation")
    parser.add_argument("--models", nargs="+", required=True)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--max-tokens", type=int, default=256)
    args = parser.parse_args()

    records: List[Dict[str, Any]] = []
    for model in args.models:
        case_runs: List[Dict[str, Any]] = []
        for scenario in SCENARIOS:
            for _ in range(args.repeats):
                passed, wall, observed = run_scenario(model, scenario, args.max_tokens)
                case_runs.append({
                    "id": scenario["id"],
                    "passed": passed,
                    "wall_s": round(wall, 3),
                    "observed": observed,
                })
        passed_count = sum(1 for c in case_runs if c["passed"])
        records.append({
            "model": model,
            "cases": case_runs,
            "passed": passed_count,
            "total": len(case_runs),
            "wall_total_s": round(sum(c["wall_s"] for c in case_runs), 3),
        })

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / f"agent_eval_{stamp}.json"
    out_path.write_text(json.dumps({
        "schema": "agent_eval.v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "route": "/v1/messages with tools",
        "cases": [s["id"] for s in SCENARIOS],
        "records": records,
    }, indent=2), encoding="utf-8")

    print(f"\n{'model':28} {'score':>7} {'wall_s':>9}  failures")
    for r in records:
        failures = ",".join(c["id"] for c in r["cases"] if not c["passed"]) or "-"
        print(f"{r['model']:28} {str(r['passed']) + '/' + str(r['total']):>7} {r['wall_total_s']:>9.1f}  {failures}")
    print(f"\nresults: {out_path}")


if __name__ == "__main__":
    main()
