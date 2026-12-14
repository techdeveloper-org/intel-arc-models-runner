"""Render chat turns with the model's own chat template.

The server used to hard-code ChatML (`<|im_start|>role`) for every model, which is Qwen's format
only: Llama-3.2 expects `<|start_header_id|>`, Phi-3.5 expects `<|user|>`, and Mistral expects
`[INST]`. A model fed a foreign template answers the wrong question or never stops, so chat quality
silently depended on which family happened to be loaded.

This module asks the tokenizer for the template the model actually ships and renders with it. When
a model has no usable template the caller keeps its previous rendering, so nothing regresses.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from arc_runner.core.logging import get_logger

logger = get_logger("engine.chat_template")


@lru_cache(maxsize=8)
def _tokenizer_for(model_dir: str) -> Any:
    """Load and cache the tokenizer of one model directory.

    Args:
        model_dir: Directory holding the OpenVINO IR and its tokenizer files.

    Returns:
        Any: An `openvino_genai.Tokenizer` for that directory.

    Raises:
        Exception: Whatever the runtime raises when the directory holds no usable tokenizer.
    """
    import openvino_genai as ov_genai

    return ov_genai.Tokenizer(str(model_dir))


def render_chat(model_dir: Optional[Path], messages: Sequence[Dict[str, Any]]) -> Optional[str]:
    """Render chat turns with the model's own template.

    Args:
        model_dir: Directory of the model the request targets; None disables templating.
        messages: Turns as {"role": str, "content": str} mappings, in conversation order.

    Returns:
        Optional[str]: The rendered prompt ending with the assistant turn opener, or None when
            the model ships no usable template (the caller then renders it itself).
    """
    if model_dir is None:
        return None
    turns: List[Dict[str, str]] = [
        {"role": str(message.get("role", "user")), "content": str(message.get("content", ""))}
        for message in messages
    ]
    try:
        tokenizer = _tokenizer_for(str(Path(model_dir)))
        rendered = tokenizer.apply_chat_template(turns, add_generation_prompt=True)
    except Exception as exc:  # noqa: BLE001 - a missing template is a fallback, not a failure
        logger.warning("model chat template unavailable", extra={"model_dir": str(model_dir), "error": str(exc)})
        return None
    if not rendered or not rendered.strip():
        return None
    return str(rendered)
