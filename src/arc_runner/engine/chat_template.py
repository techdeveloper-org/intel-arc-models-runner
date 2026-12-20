"""Render chat turns with the model's own chat template.

The server used to hard-code ChatML (`<|im_start|>role`) for every model, which is Qwen's format
only: Llama-3.2 expects `<|start_header_id|>`, Phi-3.5 expects `<|user|>`, and Mistral expects
`[INST]`. A model fed a foreign template answers the wrong question or never stops, so chat quality
silently depended on which family happened to be loaded.

This module asks the tokenizer for the template the model actually ships and renders with it. When
a model has no usable template the caller keeps its previous rendering, so nothing regresses.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from arc_runner.core.logging import get_logger

logger = get_logger("engine.chat_template")

THINKING_ENV = "ARC_THINKING"
_THINKING_OFF_VALUES = {"off", "0", "false", "no"}
_THINKING_ON_VALUES = {"on", "1", "true", "yes"}
_THINKING_DEFAULT_VALUES = {"auto", "default", "model"}


def _thinking_from_env() -> Optional[bool]:
    """Resolve ``ARC_THINKING`` to a template override, or None when unset.

    Returns:
        Optional[bool]: True to force thinking, False to skip it, None to keep the template default.
    """
    raw = os.environ.get(THINKING_ENV, "off").strip().lower()
    if raw in _THINKING_ON_VALUES:
        return True
    if raw in _THINKING_DEFAULT_VALUES or not raw:
        return None
    if raw in _THINKING_OFF_VALUES:
        return False
    logger.warning("unknown ARC_THINKING value; using off", extra={"value": raw})
    return False


def thinking_for_tools() -> Optional[bool]:
    """Decide whether a tool-calling request should let the model reason first.

    Reasoning models built on Qwen3 spend minutes inside a thought block before emitting a tool
    call, which turns an agent turn into an idle wait. Tool requests therefore answer directly
    unless ``ARC_THINKING`` asks otherwise.

    Returns:
        Optional[bool]: True to force thinking, False to skip it, None to keep the template default.
    """
    return _thinking_from_env()


def thinking_for_chat() -> Optional[bool]:
    """Decide whether a plain chat request should let the model reason first.

    Qwen3 renders its template default (thinking on) when the caller passes no decision, which
    measured at tens of seconds per answer and truncated long answers on this hardware. Chat
    requests therefore answer directly unless ``ARC_THINKING`` asks otherwise.

    Returns:
        Optional[bool]: True to force thinking, False to skip it, None to keep the template default.
    """
    return _thinking_from_env()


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


def render_chat(
    model_dir: Optional[Path],
    messages: Sequence[Dict[str, Any]],
    tools: Optional[Sequence[Dict[str, Any]]] = None,
    thinking: Optional[bool] = None,
) -> Optional[str]:
    """Render chat turns with the model's own template.

    Args:
        model_dir: Directory of the model the request targets; None disables templating.
        messages: Turns as {"role": str, "content": str} mappings, in conversation order.
        tools: OpenAI-shaped function tools. When given, they are rendered by the model's own
            tool template so the model receives each schema in the format it was trained on.
        thinking: Whether the model should reason before answering. None keeps the template
            default; False asks reasoning models (Qwen3 family) to answer directly.

    Returns:
        Optional[str]: The rendered prompt ending with the assistant turn opener, or None when
            the model ships no usable template (the caller then renders it itself).
    """
    if model_dir is None:
        return None
    turns: List[Dict[str, Any]] = []
    for message in messages:
        entry: Dict[str, Any] = {
            "role": str(message.get("role", "user")),
            "content": str(message.get("content", "")),
        }
        tool_calls = message.get("tool_calls")
        if tool_calls:
            entry["tool_calls"] = list(tool_calls)
        turns.append(entry)
    tool_list = list(tools or [])
    extra_context = None if thinking is None else {"enable_thinking": bool(thinking)}
    try:
        tokenizer = _tokenizer_for(str(Path(model_dir)))
        if tool_list:
            try:
                rendered = tokenizer.apply_chat_template(
                    turns, tools=tool_list, add_generation_prompt=True, extra_context=extra_context
                )
            except TypeError as exc:
                logger.warning(
                    "chat template has no tool support; rendering without tools",
                    extra={"model_dir": str(model_dir), "error": str(exc)},
                )
                rendered = tokenizer.apply_chat_template(
                    turns, add_generation_prompt=True, extra_context=extra_context
                )
        else:
            rendered = tokenizer.apply_chat_template(turns, add_generation_prompt=True, extra_context=extra_context)
    except Exception as exc:  # noqa: BLE001 - a missing template is a fallback, not a failure
        logger.warning("model chat template unavailable", extra={"model_dir": str(model_dir), "error": str(exc)})
        return None
    if not rendered or not rendered.strip():
        return None
    return str(rendered)
