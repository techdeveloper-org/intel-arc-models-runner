"""Report where model storage physically lives and how much room is left.

The studio keeps weights in three places: the project `models/` folder, the
Hugging Face cache and the Ollama model store. This script resolves each one
through any junction or symlink, prints the real drive, and warns when a weights
root still sits on a drive that is nearly full.

Usage:
    python scripts/check_model_storage.py
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path

WARN_FREE_GB = 20.0


def drive_of(path: Path) -> str:
    """Return the drive root (or leading path segment) that holds `path`."""
    anchor = path.anchor
    return anchor if anchor else str(path).split(os.sep)[0]


def human_bytes(value: float) -> str:
    """Format a byte count with a binary unit."""
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if value < 1024 or unit == "TB":
            return f"{value:.1f} {unit}"
        value /= 1024
    return f"{value:.1f} TB"


def tree_size(path: Path) -> int:
    """Total size of every regular file under `path`, ignoring errors."""
    total = 0
    for item in path.rglob("*"):
        try:
            if item.is_file():
                total += item.stat().st_size
        except OSError:
            continue
    return total


def roots() -> list[tuple[str, Path]]:
    """The storage roots the runner reads, resolved through links."""
    home = Path.home()
    project_models = Path(__file__).resolve().parent.parent / "models"
    hf_home = os.environ.get("HF_HOME")
    ollama = os.environ.get("OLLAMA_MODELS")
    return [
        ("project models/", project_models),
        ("huggingface cache", Path(hf_home) if hf_home else home / ".cache" / "huggingface"),
        ("ollama store", Path(ollama) if ollama else home / ".ollama" / "models"),
    ]


def main() -> None:
    """Print the resolved location, size and free space for each root."""
    print(f"{'root':22} {'real path':44} {'size':>10}  {'drive':6} {'free':>10}")
    warnings: list[str] = []
    for name, path in roots():
        if not path.exists():
            print(f"{name:22} {'(absent)':44} {'-':>10}  {'-':6} {'-':>10}")
            continue
        real = path.resolve()
        size = human_bytes(tree_size(path))
        drive = drive_of(real)
        free = shutil.disk_usage(real).free
        print(f"{name:22} {str(real)[:44]:44} {size:>10}  {drive:6} {human_bytes(free):>10}")
        if drive.lower().startswith("c:") and free / 1e9 < WARN_FREE_GB:
            warnings.append(
                f"{name} lives on {drive} with only {human_bytes(free)} free"
            )

    if warnings:
        print("\nWARNING")
        for warning in warnings:
            print(f"  - {warning}")
        print("  Move the weights with robocopy /E /MOVE and leave a junction behind,")
        print("  then set HF_HOME and OLLAMA_MODELS to the new location.")
    else:
        print("\nAll weights roots live on a drive with room to spare.")


if __name__ == "__main__":
    main()
