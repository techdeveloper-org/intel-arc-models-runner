"""Read the text on a screenshot, with boxes, and flag visual text defects.

An OCR pass is a better judge of a UI screenshot than a 1B vision-language model:
it returns the exact characters and where they sit, so "is this label cut off"
and "do these two labels overlap" become measurements instead of an opinion.

Usage:
    python scripts/read_screen_text.py <image> [--min-conf 0.4] [--json]

Exit code is 1 when a defect is found (text clipped by the image edge, or two
text boxes overlapping), so it can be used as a check.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

# Keep the OCR weights off the C drive, like every other model on this machine.
os.environ.setdefault("EASYOCR_MODULE_PATH", "D:\\ai-models\\easyocr")

EDGE_INK_COLUMNS = 2
EDGE_INK_THRESHOLD = 90
OVERLAP_X_RATIO = 0.6
OVERLAP_Y_RATIO = 0.4


def read_boxes(image: Path, min_conf: float) -> list[dict]:
    """Return text boxes as dicts with text, box, confidence and size."""
    import easyocr

    reader = easyocr.Reader(["en"], gpu=False, verbose=False)
    raw = reader.readtext(str(image))
    boxes = []
    for polygon, text, confidence in raw:
        xs = [point[0] for point in polygon]
        ys = [point[1] for point in polygon]
        boxes.append(
            {
                "text": text.strip(),
                "x0": min(xs),
                "x1": max(xs),
                "y0": min(ys),
                "y1": max(ys),
                "conf": round(float(confidence), 3),
            }
        )
    return [box for box in boxes if box["conf"] >= min_conf and box["text"]]


def edge_ink(image: Path, width: int, height: int) -> tuple[bool, bool]:
    """Return whether bright ink actually reaches the left or right image edge.

    An OCR polygon is loose: on a dark card it can start 13 px before the first
    glyph, which made a padded heading look clipped. Ink is checked on pixels, so
    "clipped" means a glyph really touches the edge.
    """
    from PIL import Image

    with Image.open(image) as opened:
        rgb = opened.convert("RGB")
        pixels = rgb.load()
        left = any(
            any(
                0.2126 * pixels[x, y][0] + 0.7152 * pixels[x, y][1] + 0.0722 * pixels[x, y][2]
                > EDGE_INK_THRESHOLD
                for y in range(height)
            )
            for x in range(EDGE_INK_COLUMNS)
        )
        right = any(
            any(
                0.2126 * pixels[x, y][0] + 0.7152 * pixels[x, y][1] + 0.0722 * pixels[x, y][2]
                > EDGE_INK_THRESHOLD
                for y in range(height)
            )
            for x in range(max(0, width - EDGE_INK_COLUMNS), width)
        )
    return left, right


def find_defects(boxes: list[dict], width: int, height: int, image: Path | None = None) -> list[str]:
    """Report text clipped at the image edge and text that overlaps other text."""
    defects: list[str] = []
    if image is not None:
        left_ink, right_ink = edge_ink(image, width, height)
        if left_ink:
            defects.append("ink reaches the left image edge (text may be clipped)")
        if right_ink:
            defects.append("ink reaches the right image edge (text may be clipped)")

    for i, first in enumerate(boxes):
        for second in boxes[i + 1 :]:
            if second["y0"] >= first["y1"] or second["y1"] <= first["y0"]:
                continue
            overlap_x = min(first["x1"], second["x1"]) - max(first["x0"], second["x0"])
            overlap_y = min(first["y1"], second["y1"]) - max(first["y0"], second["y0"])
            if overlap_x <= 0 or overlap_y <= 0:
                continue
            width_ref = min(first["x1"] - first["x0"], second["x1"] - second["x0"])
            height_ref = min(first["y1"] - first["y0"], second["y1"] - second["y0"])
            # Stacked lines of a heading share a little box area; real collisions
            # overlap most of both dimensions.
            if width_ref and height_ref:
                if overlap_x / width_ref > OVERLAP_X_RATIO and overlap_y / height_ref > OVERLAP_Y_RATIO:
                    defects.append(f"overlap: {first['text']!r} / {second['text']!r}")
    return defects


def main() -> int:
    """Print the text found and any defect, then exit 1 if a defect exists."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image")
    parser.add_argument("--min-conf", type=float, default=0.4)
    parser.add_argument(
        "--ignore-edge",
        action="store_true",
        help="skip the edge-ink check when the screen has a horizontal scroller",
    )
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    image = Path(args.image)
    if not image.is_file():
        print(f"no such image: {image}", file=sys.stderr)
        return 2

    from PIL import Image

    with Image.open(image) as opened:
        width, height = opened.size

    boxes = read_boxes(image, args.min_conf)
    defects = find_defects(boxes, width, height, None if args.ignore_edge else image)

    if args.json:
        print(json.dumps({"size": [width, height], "boxes": boxes, "defects": defects}, indent=2))
    else:
        print(f"{image.name}: {width}x{height}, {len(boxes)} text boxes")
        for box in sorted(boxes, key=lambda item: (round(item["y0"] / 8), item["x0"])):
            print(f"  y={box['y0']:6.0f} x={box['x0']:5.0f} conf={box['conf']:.2f}  {box['text']}")
        print("\nNo text defects found." if not defects else "\nDEFECTS")
        for defect in defects:
            print(f"  - {defect}")

    return 1 if defects else 0


if __name__ == "__main__":
    raise SystemExit(main())
