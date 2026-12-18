"""Coding-quality benchmark for the local models, graded by execution.

Every task is a small, self-contained Python problem at one of three levels. The model's answer is
extracted, compiled and executed, then checked against reference behaviour: nothing is graded by
reading the text. Reliability is measured as well as quality, because a model that writes a correct
function once in three attempts is not usable in an agent loop:

- `pass@1`  - greedy decode, one attempt per task.
- `pass@k`  - k sampled attempts at temperature 0.8, scored as "at least one attempt passed" and by
  the fraction of attempts that passed (`consistency`).

Usage:

    python scripts/arc_coding_bench.py --models qwen3-1.7b-int4-ov --samples 2

Results land in docs/benchmarks/quality/coding_bench_<stamp>.json.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

sys.path.insert(0, "src")

RESULTS_DIR = Path("docs/benchmarks/quality")
HARNESS = Path(__file__).resolve().parent / "arc_local_eval.py"


def _load_harness() -> Any:
    """Load the evaluation harness module for its server and HTTP helpers.

    Returns:
        Any: The imported `arc_local_eval` module.
    """
    spec = importlib.util.spec_from_file_location("arc_local_eval", HARNESS)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# Each task returns (setup_code_is_needed, checker). The checker receives the executed namespace and
# returns (passed, detail). Keeping checks in Python rather than in prompt text means a model cannot
# satisfy them by writing comments.
def _check_fib(ns: Dict[str, Any]) -> Tuple[bool, str]:
    fib = ns.get("fib")
    if not callable(fib):
        return False, "no fib"
    expected = [0, 1, 1, 2, 3, 5, 8, 13, 21, 34, 55]
    try:
        got = [fib(i) for i in range(11)]
    except Exception as exc:  # noqa: BLE001 - a crashing answer is a failed answer
        return False, f"raised {type(exc).__name__}: {exc}"
    return got == expected, f"got {got}"


def _check_fizzbuzz(ns: Dict[str, Any]) -> Tuple[bool, str]:
    fn = ns.get("fizzbuzz")
    if not callable(fn):
        return False, "no fizzbuzz"
    expected = ["1", "2", "Fizz", "4", "Buzz", "Fizz", "7", "8", "Fizz", "Buzz"]
    try:
        got = list(fn(10))
    except Exception as exc:  # noqa: BLE001
        return False, f"raised {type(exc).__name__}: {exc}"
    return got == expected, f"got {got}"


def _check_count_vowels(ns: Dict[str, Any]) -> Tuple[bool, str]:
    fn = ns.get("count_vowels")
    if not callable(fn):
        return False, "no count_vowels"
    cases = {"hello": 2, "AEIOU": 5, "rhythm": 0, "": 0}
    try:
        got = {text: fn(text) for text in cases}
    except Exception as exc:  # noqa: BLE001
        return False, f"raised {type(exc).__name__}: {exc}"
    return got == cases, f"got {got}"


def _check_second_largest(ns: Dict[str, Any]) -> Tuple[bool, str]:
    fn = ns.get("second_largest")
    if not callable(fn):
        return False, "no second_largest"
    cases = [([5, 1, 9, 3], 5), ([7, 7, 7], None), ([1], None), ([], None), ([-1, -2], -2)]
    try:
        got = [fn(values) for values, _ in cases]
    except Exception as exc:  # noqa: BLE001
        return False, f"raised {type(exc).__name__}: {exc}"
    expected = [want for _, want in cases]
    return got == expected, f"got {got}, want {expected}"


def _check_two_sum(ns: Dict[str, Any]) -> Tuple[bool, str]:
    fn = ns.get("two_sum")
    if not callable(fn):
        return False, "no two_sum"
    cases = [([2, 7, 11, 15], 9, (0, 1)), ([3, 2, 4], 6, (1, 2)), ([3, 3], 6, (0, 1))]
    try:
        got = [fn(nums, target) for nums, target, _ in cases]
    except Exception as exc:  # noqa: BLE001
        return False, f"raised {type(exc).__name__}: {exc}"
    ok = all(set(map(int, g)) == set(want) for g, (_, _, want) in zip(got, cases))
    return ok, f"got {got}"


def _check_palindrome(ns: Dict[str, Any]) -> Tuple[bool, str]:
    fn = ns.get("is_palindrome")
    if not callable(fn):
        return False, "no is_palindrome"
    cases = {"A man, a plan, a canal: Panama": True, "race a car": False, "": True, ".,": True}
    try:
        got = {text: bool(fn(text)) for text in cases}
    except Exception as exc:  # noqa: BLE001
        return False, f"raised {type(exc).__name__}: {exc}"
    return got == cases, f"got {got}"


def _check_merge_intervals(ns: Dict[str, Any]) -> Tuple[bool, str]:
    fn = ns.get("merge_intervals")
    if not callable(fn):
        return False, "no merge_intervals"
    cases = [
        ([[1, 3], [2, 6], [8, 10], [15, 18]], [[1, 6], [8, 10], [15, 18]]),
        ([[1, 4], [4, 5]], [[1, 5]]),
        ([], []),
    ]
    try:
        got = [fn(intervals) for intervals, _ in cases]
    except Exception as exc:  # noqa: BLE001
        return False, f"raised {type(exc).__name__}: {exc}"
    expected = [want for _, want in cases]
    normalised = [[list(map(int, part)) for part in group] for group in got]
    return normalised == expected, f"got {normalised}"


def _check_group_anagrams(ns: Dict[str, Any]) -> Tuple[bool, str]:
    fn = ns.get("group_anagrams")
    if not callable(fn):
        return False, "no group_anagrams"
    words = ["eat", "tea", "tan", "ate", "nat", "bat"]
    try:
        groups = fn(words)
    except Exception as exc:  # noqa: BLE001
        return False, f"raised {type(exc).__name__}: {exc}"
    normalised = sorted(sorted(group) for group in groups)
    expected = sorted(sorted(group) for group in [["eat", "tea", "ate"], ["tan", "nat"], ["bat"]])
    return normalised == expected, f"got {normalised}"


def _check_lru(ns: Dict[str, Any]) -> Tuple[bool, str]:
    cls = ns.get("LRUCache")
    if not callable(cls):
        return False, "no LRUCache class"
    try:
        cache = cls(2)
        cache.put(1, 1)
        cache.put(2, 2)
        first = cache.get(1)
        cache.put(3, 3)
        evicted = cache.get(2)
        second = cache.get(3)
    except Exception as exc:  # noqa: BLE001
        return False, f"raised {type(exc).__name__}: {exc}"
    got = (first, evicted, second)
    return got == (1, -1, 3), f"got {got}"


def _check_top_k(ns: Dict[str, Any]) -> Tuple[bool, str]:
    fn = ns.get("top_k_frequent")
    if not callable(fn):
        return False, "no top_k_frequent"
    try:
        got = sorted(fn([1, 1, 1, 2, 2, 3], 2))
    except Exception as exc:  # noqa: BLE001
        return False, f"raised {type(exc).__name__}: {exc}"
    return got == [1, 2], f"got {got}"


def _check_rle(ns: Dict[str, Any]) -> Tuple[bool, str]:
    encode, decode = ns.get("rle_encode"), ns.get("rle_decode")
    if not callable(encode) or not callable(decode):
        return False, "need both rle_encode and rle_decode"
    try:
        encoded = encode("aaabbc")
        round_trip = decode(encode("wwwwbbbzzzzzzzzzz"))
    except Exception as exc:  # noqa: BLE001
        return False, f"raised {type(exc).__name__}: {exc}"
    ok = str(encoded).replace(" ", "") in ("a3b2c1", "3a2b1c") and round_trip == "wwwwbbbzzzzzzzzzz"
    return ok, f"encode={encoded!r} decode={round_trip!r}"


def _check_spiral(ns: Dict[str, Any]) -> Tuple[bool, str]:
    fn = ns.get("spiral_order")
    if not callable(fn):
        return False, "no spiral_order"
    try:
        got = list(fn([[1, 2, 3], [4, 5, 6], [7, 8, 9]]))
    except Exception as exc:  # noqa: BLE001
        return False, f"raised {type(exc).__name__}: {exc}"
    expected = [1, 2, 3, 6, 9, 8, 7, 4, 5]
    return got == expected, f"got {got}"


TASKS: List[Dict[str, Any]] = [
    {
        "id": "fib",
        "level": "easy",
        "prompt": "Write a Python function fib(n) returning the nth Fibonacci number with fib(0)=0, fib(1)=1.",
        "check": _check_fib,
    },
    {
        "id": "fizzbuzz",
        "level": "easy",
        "prompt": 'Write a Python function fizzbuzz(n) returning a list of strings for 1..n where multiples of 3 are "Fizz", of 5 "Buzz", of both "FizzBuzz", else the number as a string.',
        "check": _check_fizzbuzz,
    },
    {
        "id": "count_vowels",
        "level": "easy",
        "prompt": "Write a Python function count_vowels(s) returning the number of vowels (a, e, i, o, u, case-insensitive) in s.",
        "check": _check_count_vowels,
    },
    {
        "id": "second_largest",
        "level": "easy",
        "prompt": "Write a Python function second_largest(nums) returning the second largest distinct value, or None when it does not exist.",
        "check": _check_second_largest,
    },
    {
        "id": "two_sum",
        "level": "medium",
        "prompt": "Write a Python function two_sum(nums, target) returning the two indices of the values that add up to target. Assume exactly one solution.",
        "check": _check_two_sum,
    },
    {
        "id": "is_palindrome",
        "level": "medium",
        "prompt": "Write a Python function is_palindrome(s) returning True when s reads the same forwards and backwards, ignoring case and non-alphanumeric characters.",
        "check": _check_palindrome,
    },
    {
        "id": "merge_intervals",
        "level": "medium",
        "prompt": "Write a Python function merge_intervals(intervals) that merges overlapping [start, end] pairs and returns the merged list sorted by start.",
        "check": _check_merge_intervals,
    },
    {
        "id": "group_anagrams",
        "level": "medium",
        "prompt": "Write a Python function group_anagrams(words) returning a list of groups, each group a list of words that are anagrams of each other.",
        "check": _check_group_anagrams,
    },
    {
        "id": "lru_cache",
        "level": "hard",
        "prompt": "Implement a Python class LRUCache with LRUCache(capacity), put(key, value) and get(key), where get returns -1 for a missing key and the least recently used entry is evicted at capacity.",
        "check": _check_lru,
    },
    {
        "id": "top_k_frequent",
        "level": "hard",
        "prompt": "Write a Python function top_k_frequent(nums, k) returning the k most frequent values in nums, in any order.",
        "check": _check_top_k,
    },
    {
        "id": "rle_round_trip",
        "level": "hard",
        "prompt": "Write two Python functions, rle_encode(s) producing run-length encoding such as 'a3b2c1' and rle_decode(encoded) reversing it exactly.",
        "check": _check_rle,
    },
    {
        "id": "spiral_order",
        "level": "hard",
        "prompt": "Write a Python function spiral_order(matrix) returning the values of an m x n matrix in clockwise spiral order.",
        "check": _check_spiral,
    },
]

CODE_INSTRUCTION = (
    " Reply with the code only inside a single ```python block. Do not add explanations, examples or tests."
)


def run_attempt(harness: Any, model: str, device: str, task: Dict[str, Any], sample: int, max_tokens: int = 800) -> Dict[str, Any]:
    """Ask the model for one task and grade the answer by execution.

    Args:
        harness: The evaluation harness module (HTTP helpers).
        model: Model name on the server.
        device: Device label recorded with the run.
        task: Task definition.
        sample: 0 for the greedy attempt, 1+ for sampled reliability attempts.
        max_tokens: Generation budget; a thinking model needs room for its reasoning before the code.

    Returns:
        Dict[str, Any]: Graded record for one attempt.
    """
    temperature = 0.0 if sample == 0 else 0.8
    started = time.perf_counter()
    response = harness.call(
        "/api/chat",
        {
            "model": model,
            "stream": False,
            "messages": [{"role": "user", "content": task["prompt"] + CODE_INSTRUCTION}],
            "options": {"num_predict": max_tokens, "temperature": temperature, "seed": 1000 + sample, "device": device},
        },
    )
    wall = time.perf_counter() - started
    if "_error" in response:
        return {"task": task["id"], "level": task["level"], "sample": sample, "passed": False, "detail": response["_error"], "wall_s": round(wall, 2)}
    message = response.get("message") or {}
    answer = harness.strip_thinking(str(message.get("content", response.get("response", ""))))
    code = harness.extract_code(answer)
    namespace: Dict[str, Any] = {}
    try:
        exec(compile(code, f"<{task['id']}>", "exec"), namespace)  # noqa: S102 - grading sandbox
    except Exception as exc:  # noqa: BLE001 - broken code is a failed attempt
        return {"task": task["id"], "level": task["level"], "sample": sample, "passed": False,
                "detail": f"{type(exc).__name__}: {exc}", "wall_s": round(wall, 2), "code": code[:400]}
    passed, detail = task["check"](namespace)
    budget_spent = (response.get("eval_count") or 0) >= max_tokens
    return {"task": task["id"], "level": task["level"], "sample": sample, "passed": passed, "detail": detail,
            "wall_s": round(wall, 2), "eval_count": response.get("eval_count"), "code": code[:400],
            "truncated": budget_spent and not code}


def summarise(records: List[Dict[str, Any]], samples: int) -> Dict[str, Any]:
    """Aggregate attempts into pass@1, pass@k and consistency per level.

    Args:
        records: Every attempt record for one model.
        samples: Number of sampled attempts taken per task.

    Returns:
        Dict[str, Any]: Per-level and overall summary.
    """
    levels: Dict[str, Dict[str, Any]] = {}
    for record in records:
        level = levels.setdefault(record["level"], {"greedy_pass": 0, "tasks": 0, "sampled_pass": 0, "sampled_attempts": 0, "any_pass": 0})
        if record["sample"] == 0:
            level["tasks"] += 1
            level["greedy_pass"] += 1 if record["passed"] else 0
        else:
            level["sampled_attempts"] += 1
            level["sampled_pass"] += 1 if record["passed"] else 0
    for level, data in levels.items():
        grouped: Dict[str, List[bool]] = {}
        for record in records:
            if record["level"] != level or record["sample"] == 0:
                continue
            grouped.setdefault(record["task"], []).append(record["passed"])
        data["any_pass"] = sum(1 for flags in grouped.values() if any(flags))
        data["pass_at_1"] = round(data["greedy_pass"] / max(1, data["tasks"]), 3)
        data["pass_at_k"] = round(data["any_pass"] / max(1, data["tasks"]), 3)
        data["consistency"] = round(data["sampled_pass"] / max(1, data["sampled_attempts"]), 3)
    total_tasks = sum(data["tasks"] for data in levels.values())
    total_greedy = sum(data["greedy_pass"] for data in levels.values())
    return {
        "levels": levels,
        "overall": {
            "tasks": total_tasks,
            "pass_at_1": round(total_greedy / max(1, total_tasks), 3),
            "samples_per_task": samples,
        },
    }


def main() -> int:
    """Run the coding benchmark over the requested models.

    Returns:
        int: 0 when the run completed, 1 when a model failed to answer at all.
    """
    parser = argparse.ArgumentParser(description="Coding-quality benchmark graded by execution")
    parser.add_argument("--models", nargs="+", required=True)
    parser.add_argument("--devices", nargs="+", default=["GPU"])
    parser.add_argument("--samples", type=int, default=2, help="sampled attempts per task for reliability")
    parser.add_argument("--levels", nargs="+", default=["easy", "medium", "hard"])
    parser.add_argument("--max-tokens", type=int, default=800,
                        help="generation budget per attempt; a reasoning model needs ~2400 to reach the code")
    args = parser.parse_args()

    harness = _load_harness()
    os.environ["ARC_API_KEY"] = harness.API_KEY
    harness.start_server()

    tasks = [task for task in TASKS if task["level"] in args.levels]
    results = []
    for model in args.models:
        for device in args.devices:
            print(f"... {model} on {device}: {len(tasks)} tasks x {args.samples + 1} attempts", flush=True)
            records = []
            for task in tasks:
                for sample in range(args.samples + 1):
                    records.append(run_attempt(harness, model, device, task, sample, args.max_tokens))
            summary = summarise(records, args.samples)
            results.append({"model": model, "device": device, "records": records, "summary": summary})
            levels = summary["levels"]
            print(f"    overall pass@1={summary['overall']['pass_at_1']}  " +
                  "  ".join(f"{lvl}={levels[lvl]['pass_at_1']}/{levels[lvl]['pass_at_k']}" for lvl in sorted(levels)))

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULTS_DIR / f"coding_bench_{stamp}.json"
    out.write_text(json.dumps({
        "schema": "coding_bench.v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "method": "each answer is executed and checked against reference behaviour; pass@1 = greedy, pass@k = at least one of k sampled attempts, consistency = sampled attempts that passed",
        "tasks": [{"id": t["id"], "level": t["level"], "prompt": t["prompt"]} for t in tasks],
        "samples_per_task": args.samples,
        "max_tokens_per_attempt": args.max_tokens,
        "results": results,
    }, indent=2), encoding="utf-8")

    print(f"\n{'model':22} {'level':7} {'pass@1':>7} {'pass@k':>7} {'consistency':>12}")
    for entry in results:
        for level in sorted(entry["summary"]["levels"]):
            data = entry["summary"]["levels"][level]
            print(f"{entry['model']:22} {level:7} {data['pass_at_1']:7.2f} {data['pass_at_k']:7.2f} {data['consistency']:12.2f}")
    print(f"\nresults: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
