"""Device-keyed OpenVINO compile cache directories shared by the engines.

OpenVINO caches a compiled model blob on disk when a plugin receives ``CACHE_DIR``. The cache root
is ``ARC_CACHE_DIR`` when set, else ``<DEFAULT_CACHE_DIR>/ov_cache``, and every device (or device
mix) gets its own subdirectory so two devices never share one blob directory.
"""

from __future__ import annotations

import errno
import hashlib
import os
from pathlib import Path
import re
from typing import Optional

from arc_runner.core.constants import DEFAULT_CACHE_DIR
from arc_runner.core.logging import get_logger

logger = get_logger("engine.compile_cache")

CACHE_DIR_ENV = "ARC_CACHE_DIR"
DEVICE_KEY_MAX_LEN = 64
_RESERVED_DEVICE_NAMES = frozenset(
    {"CON", "PRN", "AUX", "NUL"} | {f"COM{i}" for i in range(1, 10)} | {f"LPT{i}" for i in range(1, 10)}
)
_INVALID_KEY_CHARS = re.compile(r"[^A-Za-z0-9._-]")


def device_key(device: str, max_len: int = DEVICE_KEY_MAX_LEN) -> str:
    """Turn a device string into a stable, Windows-safe directory name.

    Args:
        device: Device string such as 'GPU.0' or 'AUTO:GPU,CPU'.
        max_len: Maximum key length; longer keys are truncated with a hash suffix.

    Returns:
        str: Non-empty upper-case key made of letters, digits, dot, underscore and hyphen.
    """
    digest = hashlib.sha256(device.encode("utf-8")).hexdigest()[:8].upper()
    key = _INVALID_KEY_CHARS.sub("_", device.upper()).strip("._ ")
    if not key:
        key = f"DEVICE_{digest}"
    if key.split(".", 1)[0] in _RESERVED_DEVICE_NAMES:
        key = "_" + key
    if len(key) > max_len:
        key = f"{key[: max_len - 9]}_{hashlib.sha256(key.encode('utf-8')).hexdigest()[:8].upper()}"
    return key


def resolve_compile_cache_dir(device: str) -> Optional[Path]:
    """Create and return the absolute device-keyed compile cache directory.

    Args:
        device: Device string (or device mix key) that names the cache subdirectory.

    Returns:
        Optional[Path]: The directory, or None (after a WARNING) if it cannot be created or written.
    """
    raw = os.environ.get(CACHE_DIR_ENV, "").strip()
    root = Path(os.path.abspath(os.path.expanduser(raw))) if raw else Path(os.path.abspath(DEFAULT_CACHE_DIR / "ov_cache"))
    target = root / device_key(device)
    try:
        target.mkdir(parents=True, exist_ok=True)
        if not os.access(target, os.W_OK):
            raise PermissionError(errno.EACCES, "cache directory is not writable")
    except OSError as exc:
        logger.warning(
            "Compile cache disabled: directory unusable",
            extra={"cache_dir": str(target), "device": device, "reason": str(exc), "errno": str(exc.errno)},
        )
        return None
    return target
