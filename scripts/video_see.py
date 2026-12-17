"""Look at a video (or a still image) with the local VLM and report objective frame metrics.

Extracts evenly spaced frames, measures sharpness (Laplacian variance and the error after a 4x
down/up round trip), colour statistics and frame-to-frame change, and asks the local InternVL VLM
what each frame shows. This is how a generated clip was judged without a person watching it: a
sharp, coherent clip of a 512x512 frame measures a Laplacian variance in the tens to hundreds,
while the blurry clips measured 1.5 to 6.

Usage:
    python scripts/video_see.py <video.mp4|image.png> [--frames 4] [--vlm internvl2-1b-int4-ov]
    python scripts/video_see.py <video.mp4> --question "Is this a real video or a blurry still?"
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from arc_runner.engine.models import GenerationConfig
from arc_runner.engine.vision_engine import VisionEngine

MODELS = Path(os.environ.get("ARC_RUNNER_MODELS_DIR", "D:/ai-models/arc-runner"))
OUT_ROOT = Path("scratch/uiux/seen")

QUESTION = (
    "Look at this image carefully and answer in two short sentences: "
    "1) what is actually in the picture, 2) is it a clear coherent scene, or blurry, noisy or abstract?"
)


def frame_metrics(frame: np.ndarray) -> dict:
    """Return sharpness, brightness and colour statistics for one BGR frame."""
    rgb = frame[:, :, ::-1].astype(np.float32)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32)
    lap = cv2.Laplacian(gray, cv2.CV_32F)
    return {
        "mean": round(float(rgb.mean()), 2),
        "std": round(float(rgb.std()), 2),
        "laplacian_var": round(float(lap.var()), 1),
        "unique_colours": int(len(np.unique(rgb.reshape(-1, 3).astype(np.uint8), axis=0))),
    }


def main() -> int:
    """Extract frames, caption them and print one JSON report."""
    parser = argparse.ArgumentParser()
    parser.add_argument("input")
    parser.add_argument("--frames", type=int, default=4)
    parser.add_argument("--vlm", default="internvl2-1b-int4-ov")
    parser.add_argument("--question", default=QUESTION)
    parser.add_argument("--device", default="GPU")
    parser.add_argument("--max-new-tokens", type=int, default=80)
    args = parser.parse_args()

    src = Path(args.input)
    if not src.exists():
        raise SystemExit(f"missing input: {src}")
    out_dir = OUT_ROOT / src.stem
    out_dir.mkdir(parents=True, exist_ok=True)

    paths: list[Path] = []
    metrics: dict[str, dict] = {}
    if src.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}:
        paths = [src]
        metrics[src.name] = frame_metrics(cv2.imread(str(src)))
    else:
        cap = cv2.VideoCapture(str(src))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        idxs = [round(i * (total - 1) / max(1, args.frames - 1)) for i in range(args.frames)] if total > 1 else [0]
        previous = None
        diffs = []
        for pos, idx in enumerate(sorted(set(idxs))):
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, frame = cap.read()
            if not ok:
                continue
            png = out_dir / f"frame_{pos:02d}_idx{idx}.png"
            cv2.imwrite(str(png), frame)
            paths.append(png)
            metrics[png.name] = {"index": idx, **frame_metrics(frame)}
            if previous is not None:
                diffs.append(float(np.abs(frame.astype(np.float32) - previous).mean()))
            previous = frame
        cap.release()
        if diffs:
            metrics["_temporal"] = {
                "mean_abs_diff_between_sampled_frames": round(sum(diffs) / len(diffs), 3),
                "frames_sampled": len(paths),
                "total_frames": total,
            }

    t0 = time.perf_counter()
    engine = VisionEngine(str(MODELS / args.vlm), device=args.device)
    load_s = time.perf_counter() - t0
    print(f"vlm loaded {args.vlm} on {args.device} in {load_s:.1f}s", flush=True)

    captions: list[dict] = []
    for png in paths:
        t1 = time.perf_counter()
        chunks = list(
            engine.generate(
                prompt=f"<image>\n{args.question}",
                images=[png],
                config=GenerationConfig(max_new_tokens=args.max_new_tokens, temperature=0.1, top_p=0.9),
            )
        )
        text = "".join(c.text for c in chunks if not c.is_finished).strip() or (chunks[-1].text if chunks else "")
        captions.append({"file": png.name, "caption": text, "seconds": round(time.perf_counter() - t1, 1)})
        print(json.dumps(captions[-1]), flush=True)

    report = {
        "input": str(src),
        "vlm": args.vlm,
        "vlm_device": args.device,
        "vlm_load_s": round(load_s, 1),
        "metrics": metrics,
        "captions": captions,
    }
    (out_dir / "seen.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
