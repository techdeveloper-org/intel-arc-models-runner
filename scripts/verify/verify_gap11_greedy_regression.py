"""Greedy regression for GAP-11: speculative greedy output versus plain target greedy.

Two modes, each run in its own process so only one pipeline lives in memory:
    --mode plain   target only (no draft), greedy
    --mode spec    target on --target-device plus draft on --draft-device, greedy
    --mode compare read both result files and report token-id equality per prompt

Nothing is interpreted: a mismatch is recorded as data. Int4 targets are not guaranteed
to be chunk invariant, so a mismatch is a finding to report, not an automatic defect.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "src"))

from arc_runner.core.logging import get_logger  # noqa: E402

LOGGER = get_logger("gap11.greedy_regression")
RESULTS = ROOT / "docs" / "benchmarks" / "results"
TARGET_DIR = ROOT / "models" / "qwen3-1.7b-int4-ov"
DRAFT_DIR = ROOT / "models" / "qwen3-0.6b-int4-ov-npu-certified"
PROMPTS = [
    "Explain in two sentences why the sky is blue.",
    "Write a Python function that returns the n-th Fibonacci number.",
    "List three facts about the city of Paris.",
]
MAX_NEW_TOKENS = 48
NUM_ASSISTANT_TOKENS = 3


def result_path(label: str, mode: str) -> Path:
    """Return the result file path for one mode.

    Args:
        label: Run label shared by both modes.
        mode: Either plain or spec.

    Returns:
        Path of the JSON result file.
    """
    return RESULTS / f"gap11_greedy_{label}_{mode}.json"


def run_mode(args: argparse.Namespace) -> int:
    """Run all prompts in one mode and write the result file.

    Args:
        args: Parsed arguments (mode, label, target_device, draft_device).

    Returns:
        0 when measured, 2 when the pipeline could not be built.
    """
    import openvino_genai as ov_genai

    start = time.perf_counter()
    out = {"label": args.label, "mode": args.mode, "target_device": args.target_device,
           "draft_device": args.draft_device if args.mode == "spec" else None,
           "genai_file": str(Path(ov_genai.__file__).resolve()),
           "max_new_tokens": MAX_NEW_TOKENS}
    try:
        kwargs = {}
        if args.mode == "spec":
            kwargs["draft_model"] = ov_genai.draft_model(str(DRAFT_DIR), args.draft_device)
        pipe = ov_genai.LLMPipeline(str(TARGET_DIR), args.target_device, **kwargs)
        tokenizer = pipe.get_tokenizer()
        cfg = ov_genai.GenerationConfig()
        cfg.max_new_tokens = MAX_NEW_TOKENS
        cfg.do_sample = False
        if args.mode == "spec":
            cfg.num_assistant_tokens = NUM_ASSISTANT_TOKENS
        rows = []
        for prompt in PROMPTS:
            text = pipe.generate(prompt, cfg)
            text = text.texts[0] if hasattr(text, "texts") else str(text)
            ids = [int(t) for t in tokenizer.encode(text, add_special_tokens=False).input_ids.data[0]]
            rows.append({"prompt": prompt, "text": text, "token_ids": ids})
            LOGGER.info("prompt done", extra={"mode": args.mode, "tokens": len(ids)})
    except (RuntimeError, FileNotFoundError, ImportError) as error:
        LOGGER.error("greedy run not performed", extra={"mode": args.mode, "error": str(error)[:300]})
        out.update({"status": "not_run", "reason": str(error)[:600]})
        _write(args, out)
        return 2
    out.update({"status": "measured", "rows": rows,
                "elapsed_sec": round(time.perf_counter() - start, 1)})
    _write(args, out)
    return 0


def _write(args: argparse.Namespace, payload: dict) -> None:
    """Write the JSON result and print where it went.

    Args:
        args: Parsed arguments.
        payload: JSON-serialisable result.
    """
    RESULTS.mkdir(parents=True, exist_ok=True)
    dest = result_path(args.label, args.mode)
    dest.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("wrote", dest)


def compare(args: argparse.Namespace) -> int:
    """Compare plain and spec results prompt by prompt.

    Args:
        args: Parsed arguments (label).

    Returns:
        0 when both files exist and were measured, 2 when a file is missing or a run did not measure.
    """
    missing = [path for path in (result_path(args.label, "plain"), result_path(args.label, "spec")) if not path.is_file()]
    if missing:
        print("not comparable: missing " + ", ".join(p.name for p in missing))
        return 2
    plain = json.loads(result_path(args.label, "plain").read_text(encoding="utf-8"))
    spec = json.loads(result_path(args.label, "spec").read_text(encoding="utf-8"))
    if plain.get("status") != "measured" or spec.get("status") != "measured":
        print("not comparable: plain=%s spec=%s" % (plain.get("status"), spec.get("status")))
        return 2
    rows = []
    for a, b in zip(plain["rows"], spec["rows"]):
        same = a["token_ids"] == b["token_ids"]
        first_diff = next((i for i, (x, y) in enumerate(zip(a["token_ids"], b["token_ids"])) if x != y), None)
        rows.append({"prompt": a["prompt"], "identical": same, "first_diff_index": first_diff,
                     "len_plain": len(a["token_ids"]), "len_spec": len(b["token_ids"])})
    summary = {"label": args.label, "all_identical": all(r["identical"] for r in rows), "rows": rows,
               "plain_genai_file": plain["genai_file"], "spec_genai_file": spec["genai_file"]}
    dest = RESULTS / f"gap11_greedy_{args.label}_compare.json"
    dest.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


def main() -> int:
    """Parse arguments and dispatch to the requested mode.

    Returns:
        Process exit code.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["plain", "spec", "compare"], required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--target-device", default="GPU")
    parser.add_argument("--draft-device", default="NPU")
    args = parser.parse_args()
    return compare(args) if args.mode == "compare" else run_mode(args)


if __name__ == "__main__":
    sys.exit(main())
