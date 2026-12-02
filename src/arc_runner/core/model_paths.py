"""Unified model storage path resolution for Intel Arc Models Runner.

Provides cross-platform resolution and creation of the single canonical models
directory (`~/.arc-runner/models`, or `ARC_RUNNER_MODELS_DIR` when overridden)
so downloads, conversions, model listings, and server discovery always use the
exact same location regardless of current working directory.
"""

from __future__ import annotations

import os
from pathlib import Path
import re
import sys
from typing import Optional, Union

from arc_runner.core.constants import DEFAULT_MODELS_DIR

ENV_MODELS_DIR: str = "ARC_RUNNER_MODELS_DIR"
_SAFE_DIR_CHARS = re.compile(r"[^A-Za-z0-9._+-]+")


class ModelPathProvider:
    """Resolves and provisions the unified model storage directory."""

    @classmethod
    def get_default_models_dir(cls) -> Path:
        """Resolve the single canonical base directory for storing models.

        Checks ``ARC_RUNNER_MODELS_DIR`` first. When unset, returns
        ``~/.arc-runner/models`` across all operating systems so model downloads,
        GGUF/Ollama conversions, CLI listings, and server discovery share one
        consistent root independent of the current working directory.

        Returns:
            Path: Resolved absolute path to the unified models directory.
        """
        env_override = os.environ.get(ENV_MODELS_DIR)
        if env_override:
            return Path(env_override).expanduser().resolve()

        return DEFAULT_MODELS_DIR.expanduser().resolve()

    @classmethod
    def ensure_models_dir(cls, target_dir: Optional[Union[str, Path]] = None) -> Path:
        """Create the model storage directory if it does not exist with secure permissions.

        Args:
            target_dir: Optional explicit directory path. If omitted, uses the canonical
                path returned by get_default_models_dir().

        Returns:
            Path: Resolved absolute path of the created directory.

        Raises:
            OSError: If directory creation fails due to filesystem permissions or invalid paths.
        """
        resolved_path = Path(target_dir).expanduser().resolve() if target_dir else cls.get_default_models_dir()
        resolved_path.mkdir(parents=True, exist_ok=True)
        if sys.platform != "win32":
            try:
                resolved_path.chmod(0o700)
            except OSError:
                pass
        return resolved_path

    @classmethod
    def derive_model_dir_name(cls, raw_name: str) -> str:
        """Sanitize an arbitrary model name or file stem into a safe directory name.

        Args:
            raw_name: Source file stem, Ollama tag, or model identifier.

        Returns:
            str: Sanitized flat directory name safe for use inside the models root.
        """
        cleaned = _SAFE_DIR_CHARS.sub("-", raw_name.strip()).strip(".-")
        return cleaned or "converted-model"

    @classmethod
    def resolve_conversion_output_dir(
        cls,
        input_path: Union[str, Path],
        output_arg: Optional[Union[str, Path]] = None,
        base_dir: Optional[Union[str, Path]] = None,
    ) -> Path:
        """Resolve destination directory for a converted model.

        When ``output_arg`` is omitted, writes into ``<models_root>/<derived_name>``
        so converted models are immediately discoverable by ``arc-runner models``
        and ``arc-runner serve``. When ``output_arg`` is provided as a bare name
        without path separators, places it inside ``<models_root>/<output_arg>``.
        Explicit paths (containing path separators or absolute paths) are honored verbatim.

        Args:
            input_path: Source GGUF container path.
            output_arg: Optional user-supplied ``--output`` path or bare model name.
            base_dir: Optional override for the base models directory.

        Returns:
            Path: Resolved output directory path.
        """
        if output_arg is None or not str(output_arg).strip():
            root = cls.ensure_models_dir(base_dir)
            return (root / cls.derive_model_dir_name(Path(input_path).stem)).resolve()

        raw_str = str(output_arg).strip()
        if "/" not in raw_str and "\\" not in raw_str and not Path(raw_str).is_absolute():
            root = cls.ensure_models_dir(base_dir)
            return (root / cls.derive_model_dir_name(raw_str)).resolve()

        return Path(raw_str).expanduser().resolve()
