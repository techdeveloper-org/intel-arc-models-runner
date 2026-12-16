"""Ask a local vision-language model a question about an image.

The cloud vision helper is not available for this account
(`image_input_not_allowed`), so screenshots are read by a local OpenVINO VLM
instead: InternVL2-1B int4, 0.79 GB, running on the Arc iGPU.

Usage:
    python scripts/describe_image.py <image> "<question>" [--model 4b|1b|path]

Both weights live on the D drive (`models/` is a junction to D):
    internvl2-4b-int4-ov   2.3 GB, the default, noticeably better at layout detail
    internvl2-1b-int4-ov   0.8 GB, kept for fast drafts
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np


MODELS = {
    "4b": "internvl2-4b-int4-ov",
    "1b": "internvl2-1b-int4-ov",
}


def resolve_model(choice: str) -> Path:
    """Map a short name (4b, 1b) or a path to the model directory to load."""
    root = Path(__file__).resolve().parent.parent / "models"
    if choice in MODELS:
        return root / MODELS[choice]
    candidate = Path(choice)
    return candidate if candidate.is_absolute() else root / candidate


def load_pipeline(model_dir: Path, device: str):
    """Build the VLMPipeline, allowing the repo's custom InternVL code."""
    import openvino_genai as ov_genai

    attempts = (
        lambda: ov_genai.VLMPipeline(str(model_dir), device, trust_remote_code=True),
        lambda: ov_genai.VLMPipeline(str(model_dir), device),
    )
    last_exc: Exception | None = None
    for build in attempts:
        try:
            return build()
        except Exception as exc:  # noqa: BLE001 - surface the real error below
            last_exc = exc
    raise RuntimeError(f"could not load a VLM pipeline from {model_dir}: {last_exc}")


def to_array(path: Path) -> np.ndarray:
    """Read an image file into an RGB uint8 array."""
    from PIL import Image

    with Image.open(path) as img:
        rgb = img.convert("RGB")
        # Long edge capped so a phone screenshot still fits the vision tower.
        scale = min(1.0, 1280 / max(rgb.size))
        if scale < 1.0:
            rgb = rgb.resize((int(rgb.width * scale), int(rgb.height * scale)))
        return np.array(rgb)


def main() -> int:
    """Run one question against one image and print the answer."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image")
    parser.add_argument("question")
    parser.add_argument("--device", default="GPU")
    parser.add_argument("--tokens", type=int, default=96)
    parser.add_argument(
        "--model",
        default="4b",
        help="4b (default), 1b, a model directory name, or an absolute path",
    )
    args = parser.parse_args()

    image_path = Path(args.image)
    if not image_path.is_file():
        print(f"no such image: {image_path}", file=sys.stderr)
        return 2
    model_dir = resolve_model(args.model)
    if not model_dir.is_dir():
        print(f"model directory missing: {model_dir}", file=sys.stderr)
        print(f"available: {sorted(MODELS)}", file=sys.stderr)
        return 2

    started = time.perf_counter()
    pipe = load_pipeline(model_dir, args.device)
    config = pipe.get_generation_config()
    config.max_new_tokens = args.tokens
    config.do_sample = False

    import openvino as ov_runtime

    tensor = ov_runtime.Tensor(to_array(image_path))
    result = pipe.generate(args.question, [tensor], [], config)

    text = getattr(result, "texts", None)
    answer = text[0] if text else str(result)
    print(answer.strip())
    print(f"\n[{args.device} {time.perf_counter() - started:.1f}s]", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
