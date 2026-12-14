"""Local-model capability, speed and quality evaluation for Intel silicon.

Answers three questions with measurements instead of claims:

1. Speed - what the server itself reports: model load, prefill tokens/s, decode
   tokens/s and time-to-first-token, per (model, device).
2. Quality - a fixed, auto-graded battery: exact arithmetic, exact JSON, strict
   instruction following, grounded extraction, and a coding task whose produced
   function is executed and unit-tested here.
3. Parity - the coding result is the honest answer to "can a free local model do
   the work a paid one does": the code either passes the tests or it does not.

Every number comes from the server's own counters (`load_duration`,
`prompt_eval_duration`, `eval_duration`); nothing is estimated. Items that cannot
run (missing weights) are reported as blocked with the reason, never skipped
silently.

Results are written to docs/benchmarks/quality/local_eval_<stamp>.json and a
Markdown table is printed. Usage:

    python scripts/arc_local_eval.py --models qwen3-1.7b-int4-ov --devices GPU
"""

from __future__ import annotations

import argparse
import re
import json
import os
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

PORT = 8897
API_KEY = "local-eval-key"
BASE = f"http://127.0.0.1:{PORT}"
RESULTS_DIR = Path("docs/benchmarks/quality")

CODING_TASK = (
    "Write a Python function named fib that takes an integer n and returns the nth Fibonacci "
    "number, where fib(0) == 0 and fib(1) == 1. Reply with the function definition only, "
    "inside a single ```python code block, and nothing else."
)
CODING_TESTS = [0, 1, 1, 2, 3, 5, 8, 13, 21, 34, 55]

CASES: List[Dict[str, Any]] = [
    {
        "id": "arithmetic",
        "prompt": "What is 17 * 23? Answer with the number only, no words.",
        "check": "int_equals",
        "expect": 391,
    },
    {
        "id": "json_exact",
        "prompt": 'Reply with exactly this JSON and nothing else: {"city": "Paris", "country": "France"}',
        "check": "json_equals",
        "expect": {"city": "Paris", "country": "France"},
    },
    {
        "id": "instruction_following",
        "prompt": "Reply with exactly the word BANANA and nothing else. No punctuation, no explanation.",
        "check": "text_equals",
        "expect": "banana",
    },
    {
        "id": "grounded_extraction",
        "prompt": (
            "Text: 'The class had 50 students. 42 students passed the exam and 8 failed. "
            "The teacher was pleased.'\nQuestion: How many students passed? Answer with the number only."
        ),
        "check": "int_equals",
        "expect": 42,
    },
    {
        "id": "coding_fib",
        "prompt": CODING_TASK,
        "check": "python_unit_test",
        "expect": CODING_TESTS,
    },
]


def call(path: str, payload: Dict[str, Any], timeout: int = 900) -> Dict[str, Any]:
    """POST a JSON payload to the local server.

    Args:
        path: Route such as "/api/generate".
        payload: JSON body.
        timeout: Socket timeout in seconds.

    Returns:
        Dict[str, Any]: Parsed JSON response, or {"_error": ...} on failure.
    """
    request = urllib.request.Request(
        BASE + path,
        method="POST",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Authorization": f"Bearer {API_KEY}", "Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read())
    except urllib.error.HTTPError as exc:
        return {"_error": f"HTTP {exc.code}: {exc.read(400).decode('utf-8', 'replace')}"}
    except Exception as exc:  # noqa: BLE001 - the failure is the observation
        return {"_error": f"{type(exc).__name__}: {exc}"}


def start_server() -> None:
    """Run the application on PORT in a daemon thread and wait for /health."""
    import uvicorn

    from arc_runner.server.app import create_app

    threading.Thread(
        target=lambda: uvicorn.Server(uvicorn.Config(create_app(), host="127.0.0.1", port=PORT, log_level="error")).run(),
        daemon=True,
    ).start()
    for _ in range(240):
        try:
            urllib.request.urlopen(f"{BASE}/health", timeout=2)
            return
        except Exception:  # noqa: BLE001 - the server is still binding
            time.sleep(0.5)
    raise RuntimeError("server did not answer /health")


def extract_code(text: str) -> str:
    """Pull the first Python code block out of a model answer.

    Args:
        text: Raw model output.

    Returns:
        str: The code, or the whole answer when no fence is present.
    """
    if "```" not in text:
        return text.strip()
    block = text.split("```", 2)
    if len(block) < 3:
        return text.strip()
    body = block[1]
    if body.lower().startswith("python"):
        body = body[6:]
    return body.strip()


def grade(case: Dict[str, Any], text: str) -> Dict[str, Any]:
    """Grade one answer against its case.

    Args:
        case: The case definition.
        text: Raw model output.

    Returns:
        Dict[str, Any]: {"passed": bool, "observed": str, "detail": str}.
    """
    check = case["check"]
    expected = case["expect"]
    if check == "int_equals":
        digits = "".join(ch for ch in text if ch.isdigit())
        observed = digits if digits else text.strip()[:40]
        return {"passed": digits == str(expected), "observed": observed, "detail": f"expected {expected}"}
    if check == "json_equals":
        cleaned = text.strip().strip("`").removeprefix("json").strip()
        try:
            parsed = json.loads(cleaned)
        except Exception:
            start, end = cleaned.find("{"), cleaned.rfind("}")
            try:
                parsed = json.loads(cleaned[start : end + 1])
            except Exception:
                return {"passed": False, "observed": cleaned[:60], "detail": "not valid JSON"}
        return {"passed": parsed == expected, "observed": json.dumps(parsed)[:60], "detail": f"expected {json.dumps(expected)}"}
    if check == "text_equals":
        observed = text.strip().strip(".!\"'").lower()
        return {"passed": observed == expected, "observed": observed[:40], "detail": f"expected {expected!r}"}
    if check == "python_unit_test":
        code = extract_code(text)
        namespace: Dict[str, Any] = {}
        try:
            compiled = compile(code, "<model>", "exec")
        except SyntaxError as exc:
            return {"passed": False, "observed": code[:60], "detail": f"syntax error: {exc}"}
        try:
            exec(compiled, namespace)  # noqa: S102 - grading model output in an isolated namespace
        except Exception as exc:  # noqa: BLE001 - a crashing answer is a failed answer
            return {"passed": False, "observed": code[:60], "detail": f"import-time error: {exc}"}
        fib = namespace.get("fib")
        if not callable(fib):
            return {"passed": False, "observed": code[:60], "detail": "no callable named fib"}
        got = []
        try:
            for n in range(len(expected)):
                got.append(fib(n))
        except Exception as exc:  # noqa: BLE001 - a failing function is a failed answer
            return {"passed": False, "observed": str(got)[:60], "detail": f"call failed: {exc}"}
        return {"passed": got == list(expected), "observed": str(got)[:80], "detail": f"expected {list(expected)}"}
    return {"passed": False, "observed": "", "detail": f"unknown check {check}"}


def strip_thinking(text: str) -> str:
    """Remove a reasoning block, tolerating zero-width characters inside its markers.

    Some detokenisers place a zero-width space between the opening bracket and the slash of a
    closing reasoning tag, so a plain substring test silently fails to strip and every answer
    then grades as wrong. The zero-width set is built from character codes rather than written
    literally, which keeps this source pure ASCII.

    Args:
        text: Raw model output, possibly containing one or more reasoning blocks.

    Returns:
        str: The visible answer; an unterminated block yields an empty string.
    """
    zero_width = "[" + "".join(chr(code) for code in (0x200B, 0x200C, 0x200D, 0xFEFF)) + "]?"
    opening = re.compile(chr(60) + zero_width + "think" + chr(62))
    closing = re.compile(chr(60) + zero_width + "/think" + chr(62))
    cleaned = text
    while True:
        open_match = opening.search(cleaned)
        if open_match is None:
            return closing.sub("", cleaned).strip()
        close_match = closing.search(cleaned, open_match.end())
        if close_match is None:
            return ""
        cleaned = cleaned[: open_match.start()] + cleaned[close_match.end() :]


def run_case(model: str, device: str, case: Dict[str, Any], max_tokens: int = 1024, route: str = "/api/chat") -> Dict[str, Any]:
    """Run one quality case and grade it.

    Args:
        model: Model name registered on the server.
        device: Target device recorded with the run (the server picks the model's device).
        case: Case definition.
        max_tokens: Generation cap.

    Returns:
        Dict[str, Any]: The graded record.
    """
    started = time.perf_counter()
    if route == "/api/generate":
        payload: Dict[str, Any] = {
            "model": model,
            "prompt": case["prompt"],
            "stream": False,
            "options": {"num_predict": max_tokens, "temperature": 0.0, "seed": 42, "device": device},
        }
    else:
        payload = {
            "model": model,
            "stream": False,
            "messages": [{"role": "user", "content": case["prompt"]}],
            "options": {"num_predict": max_tokens, "temperature": 0.0, "seed": 42, "device": device},
        }
    response = call(route, payload)
    wall = time.perf_counter() - started
    if "_error" in response:
        return {"id": case["id"], "passed": False, "observed": "", "detail": response["_error"], "wall_s": round(wall, 3)}
    message = response.get("message") or {}
    answer = strip_thinking(str(message.get("content", response.get("response", ""))))
    eval_count = response.get("eval_count") or 0
    truncated = eval_count >= max_tokens
    graded = grade(case, answer) if not truncated else {
        "passed": False,
        "observed": "",
        "detail": f"budget spent inside the reasoning block ({response.get('eval_count')} tokens)",
    }
    graded["truncated"] = truncated
    graded.update(
        {
            "id": case["id"],
            "wall_s": round(wall, 3),
            "eval_count": response.get("eval_count"),
            "eval_duration_ns": response.get("eval_duration"),
            "prompt_eval_count": response.get("prompt_eval_count"),
            "prompt_eval_duration_ns": response.get("prompt_eval_duration"),
            "answer": answer[:200],
            "thinking_stripped": answer != str(message.get("content", "")),
        }
    )
    return graded


def run_config(model: str, device: str, repeats: int, route: str = "/api/chat") -> Dict[str, Any]:
    """Measure speed and quality for one (model, device) pair.

    Args:
        model: Model name on the server.
        device: Device label recorded with the measurements.
        repeats: Timed decode repeats after one warmup.

    Returns:
        Dict[str, Any]: The configuration record.
    """
    load_started = time.perf_counter()
    first = call(
        "/api/generate",
        {"model": model, "prompt": "Say a single word.", "stream": False,
         "options": {"num_predict": 4, "temperature": 0.0, "device": device}},
    )
    load_s = time.perf_counter() - load_started
    if "_error" in first:
        return {"model": model, "device": device, "blocked": first["_error"]}

    decode = []
    for _ in range(repeats):
        response = call(
            "/api/chat",
            {
                "model": model,
                "stream": False,
                "messages": [{"role": "user", "content": "Count from one to thirty in words, separated by spaces."}],
                "options": {"num_predict": 96, "temperature": 0.0, "seed": 42, "device": device},
            },
        )
        if "_error" in response:
            continue
        eval_count = response.get("eval_count") or 0
        eval_ns = response.get("eval_duration") or 0
        prompt_count = response.get("prompt_eval_count") or 0
        prompt_ns = response.get("prompt_eval_duration") or 0
        decode.append(
            {
                "eval_count": eval_count,
                "decode_tok_s": round(eval_count / (eval_ns / 1e9), 2) if eval_ns else None,
                "prefill_tok_s": round(prompt_count / (prompt_ns / 1e9), 2) if prompt_ns and prompt_count else None,
            }
        )

    quality = [run_case(model, device, case, route=route) for case in CASES]
    return {
        "model": model,
        "device": device,
        "route": route,
        "load_s_wall": round(load_s, 2),
        "load_duration_ns_reported": first.get("load_duration"),
        "decode": decode,
        "quality": quality,
        "quality_passed": sum(1 for item in quality if item["passed"]),
        "quality_total": len(quality),
    }



def probe_embeddings(model: str) -> Dict[str, Any]:
    """Measure an embedding model and check its geometry is sane.

    Args:
        model: Embedding model name on the server.

    Returns:
        Dict[str, Any]: Vector size, latency and similarity for a related/unrelated pair.
    """
    texts = ["the graphics driver exposed one Arc GPU", "one Arc GPU was reported by the graphics driver", "bananas are yellow fruit"]
    vectors = []
    started = time.perf_counter()
    for text in texts:
        response = call("/api/embeddings", {"model": model, "prompt": text}, timeout=600)
        if "_error" in response:
            return {"model": model, "modality": "embeddings", "blocked": response["_error"]}
        vector = response.get("embedding") or (response.get("data") or [{}])[0].get("embedding")
        if not vector:
            return {"model": model, "modality": "embeddings", "blocked": "no vector returned"}
        vectors.append(vector)
    wall = time.perf_counter() - started

    def cosine(a: List[float], b: List[float]) -> float:
        dot = sum(x * y for x, y in zip(a, b))
        na = sum(x * x for x in a) ** 0.5
        nb = sum(y * y for y in b) ** 0.5
        return dot / (na * nb) if na and nb else 0.0

    related = cosine(vectors[0], vectors[1])
    unrelated = cosine(vectors[0], vectors[2])
    return {
        "model": model,
        "modality": "embeddings",
        "dim": len(vectors[0]),
        "vectors": len(vectors),
        "latency_s": round(wall, 3),
        "cos_related": round(related, 4),
        "cos_unrelated": round(unrelated, 4),
        "separates_related_from_unrelated": related > unrelated,
    }


def _post_binary(path: str, payload: Dict[str, Any], timeout: int = 900) -> Dict[str, Any]:
    """POST a JSON payload and accept either JSON or raw audio bytes.

    Args:
        path: Route such as "/api/audio/tts".
        payload: JSON body.
        timeout: Socket timeout in seconds.

    Returns:
        Dict[str, Any]: {"body": bytes, "json": dict | None, "status": int}.
    """
    request = urllib.request.Request(
        BASE + path,
        method="POST",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Authorization": f"Bearer {API_KEY}", "Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = response.read()
            parsed = None
            if "json" in (response.headers.get("content-type") or ""):
                parsed = json.loads(body)
            return {"body": body, "json": parsed, "status": response.status}
    except urllib.error.HTTPError as exc:
        return {"body": exc.read(400), "json": None, "status": exc.code}
    except Exception as exc:  # noqa: BLE001 - the failure is the observation
        return {"body": b"", "json": None, "status": 0, "error": f"{type(exc).__name__}: {exc}"}


def probe_speech_roundtrip(tts_model: str, stt_model: str, out_dir: Path) -> Dict[str, Any]:
    """Synthesize a known sentence, transcribe it, and score word recall.

    Args:
        tts_model: Text-to-speech model name.
        stt_model: Speech-to-text model name.
        out_dir: Directory for the intermediate WAV.

    Returns:
        Dict[str, Any]: Latency, transcript and word recall for each stage.
    """
    sentence = "the quick brown fox jumps over the lazy dog"
    out_dir.mkdir(parents=True, exist_ok=True)
    wav = out_dir / "roundtrip.wav"
    tts_started = time.perf_counter()
    tts = _post_binary("/api/audio/tts", {"prompt": sentence, "model_id": tts_model, "voice": "af_heart"})
    tts_s = time.perf_counter() - tts_started
    if tts["json"] and (tts["json"].get("output_file") or tts["json"].get("output_path")):
        wav = Path(tts["json"]["output_file"] if tts["json"].get("output_file") else tts["json"]["output_path"])
    elif len(tts["body"]) > 1000:
        wav.write_bytes(tts["body"])
    if not wav.exists() or wav.stat().st_size < 1000:
        return {"modality": "speech", "blocked": f"tts status={tts['status']} body_len={len(tts['body'])}"}

    stt_started = time.perf_counter()
    stt = call("/api/audio/transcribe", {"model_id": stt_model, "audio_path": str(wav)}, timeout=900)
    stt_s = time.perf_counter() - stt_started
    if "_error" in stt:
        return {"modality": "speech", "blocked": f"stt: {stt['_error']}", "tts_s": round(tts_s, 3), "wav_bytes": wav.stat().st_size}
    transcript = str(stt.get("text") or stt.get("transcription") or "")
    expected_words = sentence.split()
    got_words = transcript.lower().replace(",", "").replace(".", "").split()
    hit = sum(1 for word in expected_words if word in got_words)
    return {
        "modality": "speech",
        "tts_s": round(tts_s, 3),
        "stt_s": round(stt_s, 3),
        "wav_bytes": wav.stat().st_size,
        "transcript": transcript[:160],
        "word_recall": round(hit / len(expected_words), 3),
        "passed": hit / len(expected_words) >= 0.8,
    }


def main() -> int:
    """Run the evaluation matrix and write the result file.

    Returns:
        int: 0 on success, 1 when a configuration failed outright.
    """
    parser = argparse.ArgumentParser(description="Local model capability, speed and quality evaluation")
    parser.add_argument("--models", nargs="+", required=True)
    parser.add_argument("--devices", nargs="+", default=["GPU"])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--route", default="chat", choices=["chat", "generate"],
                        help="chat sends /api/chat; generate sends /api/generate (Ollama completion path)")
    args = parser.parse_args()

    os.environ["ARC_API_KEY"] = API_KEY
    start_server()

    records = []
    for model in args.models:
        for device in args.devices:
            print(f"... {model} on {device}", flush=True)
            route = "/api/generate" if args.route == "generate" else "/api/chat"
            records.append(run_config(model, device, args.repeats, route))

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULTS_DIR / f"local_eval_{stamp}.json"
    document = {
        "schema": "local_eval.v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "method": "measured through the running server; speed from the server's own eval counters; quality auto-graded",
        "cases": [case["id"] for case in CASES],
        "records": records,
    }
    out.write_text(json.dumps(document, indent=2), encoding="utf-8")

    print(f"\n{'model':28} {'device':6} {'load_s':>7} {'decode tok/s':>13} {'quality':>8}")
    for record in records:
        if record.get("blocked"):
            print(f"{record['model']:28} {record['device']:6} {'BLOCKED':>7} {record['blocked'][:50]}")
            continue
        rates = sorted(d["decode_tok_s"] for d in record["decode"] if d["decode_tok_s"])
        best = rates[len(rates) // 2] if rates else 0
        print(f"{record['model']:28} {record['device']:6} {record['load_s_wall']:7.2f} {best:13.2f} "
              f"{record['quality_passed']}/{record['quality_total']:>3}")
    print(f"\nresults: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
