"""Before/after measurement harness for every OpenVINO GenAI change.

Records a baseline battery (speed plus quality) against the currently deployed
openvino_genai runtime, then re-runs the identical battery after a rebuild and
reports a measured delta. Every claim printed here is derived from the two
result documents; nothing is estimated.

Usage:
    python scripts/ov_change_harness.py record --label pre
    # ... change OpenVINO GenAI sources, rebuild, deploy the dll ...
    python scripts/ov_change_harness.py compare --baseline docs/benchmarks/quality/ov_baseline_pre.json --label post

The battery inherits the ambient ARC_* environment (draft model, spec mode,
context window), so record and compare must be run with the same environment.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from arc_local_eval import (  # noqa: E402
    API_KEY,
    BASE,
    RESULTS_DIR,
    start_server,
    run_config,
)
from agent_eval_harness import SCENARIOS  # noqa: E402

# Self-vs-self comparison on this in-process server path shows ~5-6% swings in
# both directions, so the change verdict threshold sits above the noise floor.
NOISE_FRACTION = 0.10


def agent_post(path: str, payload: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
    """POST an Anthropic-style request to the in-process evaluation server.

    Args:
        path: Route path beginning with /v1.
        payload: JSON body.

    Returns:
        Tuple of (HTTP status, parsed body).
    """
    request = urllib.request.Request(
        BASE + path,
        data=json.dumps(payload).encode("utf-8"),
        headers={"content-type": "application/json", "x-api-key": API_KEY},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=600) as response:
            return response.status, json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read().decode("utf-8"))


def tool_uses_of(body: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Return the tool_use blocks of a Messages response."""
    content = body.get("content")
    blocks = content if isinstance(content, list) else []
    return [b for b in blocks if isinstance(b, dict) and b.get("type") == "tool_use"]


def run_agent_scenario(model: str, scenario: Dict[str, Any], max_tokens: int) -> Tuple[bool, float, str]:
    """Run one agentic tool-call scenario against the evaluation server.

    Mirrors agent_eval_harness.run_scenario but targets the in-process server
    on the arc_local_eval port with the matching API key header.

    Args:
        model: Model identifier the server exposes.
        scenario: One SCENARIOS entry.
        max_tokens: Completion budget per turn.

    Returns:
        Tuple of (passed, wall seconds, observation string).
    """
    messages: List[Dict[str, Any]] = [{"role": "user", "content": scenario["prompt"]}]
    payload = {
        "model": model,
        "max_tokens": max_tokens,
        "tools": scenario["tools"],
        "messages": messages,
    }
    started = time.monotonic()
    status, body = agent_post("/v1/messages", payload)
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
        status, body = agent_post("/v1/messages", payload)
        elapsed += time.monotonic() - started
        if status != 200:
            return False, elapsed, f"followup HTTP {status}: {str(body)[:80]}"

    passed = bool(scenario["grade"](body))
    uses = tool_uses_of(body)
    observed = uses[0].get("name", "") if uses else (body.get("stop_reason") or "")
    return passed, elapsed, observed


def run_battery(model: str, device: str, repeats: int, max_tokens: int) -> Dict[str, Any]:
    """Run the full battery: speed through the server counters, quality through both graders.

    Args:
        model: Model identifier.
        device: Target device string for the Ollama route.
        repeats: Number of speed repeats.
        max_tokens: Agent scenario completion budget.

    Returns:
        Battery document with speed, local quality and agent quality sections.
    """
    speed = run_config(model, device, repeats, route="/api/chat")
    agent_runs: List[Dict[str, Any]] = []
    for scenario in SCENARIOS:
        passed, wall, observed = run_agent_scenario(model, scenario, max_tokens)
        agent_runs.append({"id": scenario["id"], "passed": passed, "wall_s": round(wall, 3), "observed": observed})
    return {
        "model": model,
        "device": device,
        "speed": {
            "decode": speed["decode"],
            "quality_passed": speed["quality_passed"],
            "quality_total": len(speed["quality"]),
        },
        "agent": {
            "runs": agent_runs,
            "passed": sum(1 for r in agent_runs if r["passed"]),
            "total": len(agent_runs),
        },
        "agent_wall_mean_s": round(sum(r["wall_s"] for r in agent_runs) / len(agent_runs), 3),
    }


def mean(values: List[Optional[float]]) -> Optional[float]:
    """Mean of the non-None values, or None when none are present."""
    present = [v for v in values if v is not None]
    if not present:
        return None
    return round(sum(present) / len(present), 2)


def compare_speed(baseline: Dict[str, Any], current: Dict[str, Any]) -> Dict[str, Any]:
    """Compare the speed sections of two batteries.

    Args:
        baseline: Battery document recorded before the change.
        current: Battery document recorded after the change.

    Returns:
        Mapping with means, percentage deltas and per-metric verdicts.
    """
    comparison: Dict[str, Any] = {}
    for key in ("decode_tok_s", "prefill_tok_s"):
        b = mean([row.get(key) for row in baseline["speed"]["decode"]])
        c = mean([row.get(key) for row in current["speed"]["decode"]])
        entry: Dict[str, Any] = {"baseline": b, "current": c}
        if b and c:
            delta = round((c - b) / b * 100.0, 1)
            entry["delta_pct"] = delta
            if delta > NOISE_FRACTION * 100:
                entry["verdict"] = "faster"
            elif delta < -NOISE_FRACTION * 100:
                entry["verdict"] = "slower"
            else:
                entry["verdict"] = "within noise"
        else:
            entry["verdict"] = "not comparable"
        comparison[key] = entry
    return comparison


def compare_quality(baseline: Dict[str, Any], current: Dict[str, Any]) -> Dict[str, Any]:
    """Compare the quality sections of two batteries.

    Args:
        baseline: Battery document recorded before the change.
        current: Battery document recorded after the change.

    Returns:
        Mapping with local and agent pass counts and a regressed flag.
    """
    b_local = baseline["speed"]["quality_passed"]
    c_local = current["speed"]["quality_passed"]
    b_agent = baseline["agent"]["passed"]
    c_agent = current["agent"]["passed"]
    return {
        "local_quality": {"baseline": b_local, "current": c_local, "total": baseline["speed"]["quality_total"]},
        "agent_quality": {"baseline": b_agent, "current": c_agent, "total": baseline["agent"]["total"]},
        "quality_regressed": c_local < b_local or c_agent < b_agent,
    }


def main() -> int:
    """Run the record or compare subcommand.

    Returns:
        int: 0 on success, 1 when a quality regression or outright failure is detected.
    """
    parser = argparse.ArgumentParser(description="Before/after battery for OpenVINO GenAI changes")
    parser.add_argument("command", choices=["record", "compare"])
    parser.add_argument("--baseline", type=Path, help="compare: baseline JSON written by record")
    parser.add_argument("--label", default="run", help="label recorded inside the output document")
    parser.add_argument("--models", nargs="+", default=["qwen3-4b"])
    parser.add_argument("--device", default="GPU")
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--max-tokens", type=int, default=256)
    args = parser.parse_args()

    os.environ["ARC_API_KEY"] = API_KEY
    start_server()

    batteries: Dict[str, Dict[str, Any]] = {}
    for model in args.models:
        print(f"... battery for {model} on {args.device}", flush=True)
        batteries[model] = run_battery(model, args.device, args.repeats, args.max_tokens)

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    document: Dict[str, Any] = {
        "schema": "ov_change.v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "label": args.label,
        "method": "measured through the running server; speed from server counters, quality from both graders",
        "batteries": batteries,
    }

    if args.command == "record":
        out = RESULTS_DIR / f"ov_baseline_{args.label}.json"
        document["document_kind"] = "baseline"
        out.write_text(json.dumps(document, indent=2), encoding="utf-8")
        print(f"baseline written: {out}")
        for model, battery in batteries.items():
            print(f"  {model}: decode={battery['speed']['decode'][0]['decode_tok_s']} "
                  f"agent={battery['agent']['passed']}/{battery['agent']['total']}")
        return 0

    if not args.baseline or not args.baseline.exists():
        print("compare requires an existing --baseline file")
        return 1
    baseline_doc = json.loads(args.baseline.read_text(encoding="utf-8"))

    comparison: Dict[str, Any] = {"models": {}}
    regressed = False
    for model, battery in batteries.items():
        base_battery = baseline_doc["batteries"].get(model)
        if base_battery is None:
            comparison["models"][model] = {"verdict": "model absent from baseline"}
            regressed = True
            continue
        speed_cmp = compare_speed(base_battery, battery)
        quality_cmp = compare_quality(base_battery, battery)
        comparison["models"][model] = {"speed": speed_cmp, "quality": quality_cmp}
        regressed = regressed or quality_cmp["quality_regressed"]
        decode = speed_cmp["decode_tok_s"]
        print(f"\n{model}:")
        print(f"  decode_tok_s  {decode['baseline']} -> {decode['current']}  ({decode.get('delta_pct', 'n/a')}% {decode['verdict']})")
        prefill = speed_cmp["prefill_tok_s"]
        print(f"  prefill_tok_s {prefill['baseline']} -> {prefill['current']}  ({prefill.get('delta_pct', 'n/a')}% {prefill['verdict']})")
        print(f"  local quality {quality_cmp['local_quality']['baseline']}/{quality_cmp['local_quality']['total']} "
              f"-> {quality_cmp['local_quality']['current']}")
        print(f"  agent quality {quality_cmp['agent_quality']['baseline']}/{quality_cmp['agent_quality']['total']} "
              f"-> {quality_cmp['agent_quality']['current']}")

    document["document_kind"] = "comparison"
    document["baseline_label"] = baseline_doc.get("label")
    document["baseline_generated_at"] = baseline_doc.get("generated_at")
    document["comparison"] = comparison
    document["quality_regressed"] = regressed
    out = RESULTS_DIR / f"ov_change_{stamp}.json"
    out.write_text(json.dumps(document, indent=2), encoding="utf-8")
    print(f"\ncomparison written: {out}")
    print("VERDICT: quality regressed" if regressed else "VERDICT: quality held")
    return 1 if regressed else 0


if __name__ == "__main__":
    raise SystemExit(main())
