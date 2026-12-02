"""Uncapped tokenizer artifacts for GGUF models.

OpenVINO GenAI synthesizes a tokenizer from a GGUF container with an internal 8192-token
truncation. That cap is invisible to ``encode(max_length=..., truncation=False)`` and makes prompt
accounting silently report 8192 tokens. This module rebuilds the tokenizer from the GGUF vocabulary
and merges, converts it to OpenVINO IR without truncation, and records the model's own context
window in ``tokenizer_config.json`` so the engine can pass a truthful tokenizer to ``LLMPipeline``.

Conversion is optional at runtime: when ``transformers`` or ``openvino_tokenizers`` is missing, or
when the GGUF vocabulary is not GPT-2 style BPE, synthesis returns ``None`` and the caller keeps the
embedded tokenizer plus the truncation guard in ``ContextBudgetMixin``.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

from arc_runner.core.constants import DEFAULT_CACHE_DIR
from arc_runner.core.logging import get_logger
from arc_runner.quant.gguf_parser import GGUFParser

__all__ = [
    "TOKENIZER_XML_FILENAME",
    "DETOKENIZER_XML_FILENAME",
    "TOKENIZER_CONFIG_FILENAME",
    "build_tokenizer_from_gguf",
    "ensure_tokenizer_artifacts",
]

logger = get_logger(__name__)

TOKENIZER_XML_FILENAME = "openvino_tokenizer.xml"
DETOKENIZER_XML_FILENAME = "openvino_detokenizer.xml"
TOKENIZER_CONFIG_FILENAME = "tokenizer_config.json"

_REQUIRED_FILES = (TOKENIZER_XML_FILENAME, DETOKENIZER_XML_FILENAME, TOKENIZER_CONFIG_FILENAME)
_GPT2_BPE_MODEL = "gpt2"

_CHATML_TEMPLATE = (
    "{% for message in messages %}"
    "{{ '<|im_start|>' + message['role'] + '\n' + message['content'] + '<|im_end|>' + '\n' }}"
    "{% endfor %}"
    "{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}"
)

_PRETOKENIZER_PATTERNS: Dict[str, str] = {
    "qwen2": (
        r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"
        r"|[^\r\n\p{L}\p{N}]?\p{L}+"
        r"|\p{N}"
        r"| ?[^\s\p{L}\p{N}]+[\r\n]*"
        r"|\s*[\r\n]+"
        r"|\s+(?!\S)"
        r"|\s+"
    ),
    "llama-bpe": (
        r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"
        r"|[^\r\n\p{L}\p{N}]?\p{L}+"
        r"|\p{N}{1,3}"
        r"| ?[^\s\p{L}\p{N}]+[\r\n]*"
        r"|\s*[\r\n]+"
        r"|\s+(?!\S)"
        r"|\s+"
    ),
}

_DEFAULT_PATTERN = _PRETOKENIZER_PATTERNS["qwen2"]


def _token_text(metadata: Mapping[str, Any], key: str, vocab: List[str]) -> Optional[str]:
    """Resolve a special-token id to its vocabulary text.

    Args:
        metadata: GGUF metadata mapping.
        key: Metadata key holding the token id.
        vocab: Vocabulary in id order.

    Returns:
        Optional[str]: The token text, or None when the id is absent or out of range.
    """
    raw = metadata.get(key)
    if isinstance(raw, bool) or not isinstance(raw, int):
        return None
    if not 0 <= raw < len(vocab):
        return None
    return vocab[raw]


def _chat_template(metadata: Mapping[str, Any]) -> str:
    """Return the GGUF-provided chat template, or ChatML when the container has none.

    Args:
        metadata: GGUF metadata mapping.

    Returns:
        str: Jinja chat template.
    """
    template = metadata.get("tokenizer.chat_template")
    if isinstance(template, str) and template.strip():
        return template
    return _CHATML_TEMPLATE


def _build_hf_tokenizer(metadata: Mapping[str, Any], max_length: int) -> Any:
    """Build a Hugging Face tokenizer from GGUF vocabulary and merges.

    Args:
        metadata: GGUF metadata mapping.
        max_length: Context window recorded as ``model_max_length``.

    Returns:
        Any: A ``transformers.PreTrainedTokenizerFast``.

    Raises:
        ValueError: If the vocabulary or merges are missing or malformed.
    """
    import transformers  # noqa: F401  (openvino_tokenizers requires it pre-imported)
    from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    tokens = metadata.get("tokenizer.ggml.tokens")
    merges = metadata.get("tokenizer.ggml.merges")
    if not isinstance(tokens, list) or not tokens:
        raise ValueError("GGUF metadata has no tokenizer vocabulary")
    if not isinstance(merges, list):
        raise ValueError("GGUF metadata has no tokenizer merges")

    vocab = {str(token): index for index, token in enumerate(tokens)}
    merge_pairs = []
    for merge in merges:
        parts = str(merge).split(" ")
        if len(parts) != 2:
            raise ValueError("GGUF merge entry is not a pair")
        merge_pairs.append((parts[0], parts[1]))

    backend = Tokenizer(
        models.BPE(vocab=vocab, merges=merge_pairs, unk_token=None, byte_fallback=False, fuse_unk=False)
    )
    pattern = _PRETOKENIZER_PATTERNS.get(str(metadata.get("tokenizer.ggml.pre", "")), _DEFAULT_PATTERN)
    backend.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(Regex(pattern), behavior="isolated"),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    backend.decoder = decoders.ByteLevel()

    eos = _token_text(metadata, "tokenizer.ggml.eos_token_id", tokens)
    bos = _token_text(metadata, "tokenizer.ggml.bos_token_id", tokens)
    pad = _token_text(metadata, "tokenizer.ggml.padding_token_id", tokens)
    return PreTrainedTokenizerFast(
        tokenizer_object=backend,
        eos_token=eos,
        bos_token=bos,
        pad_token=pad or eos,
        model_max_length=max_length,
    )


def build_tokenizer_from_gguf(
    gguf_path: Path,
    output_dir: Path,
    max_length: int,
) -> Optional[Path]:
    """Convert a GGUF tokenizer into untruncated OpenVINO IR plus ``tokenizer_config.json``.

    Args:
        gguf_path: GGUF container holding the vocabulary and merges.
        output_dir: Directory that receives the tokenizer artifacts.
        max_length: Model context window, recorded as ``model_max_length``.

    Returns:
        Optional[Path]: Path to ``tokenizer_config.json``, or None when the vocabulary is not
        GPT-2 style BPE or the conversion stack is unavailable.
    """
    try:
        metadata = GGUFParser(Path(gguf_path)).metadata
    except Exception as exc:  # noqa: BLE001 - untrusted container
        logger.warning("Tokenizer synthesis skipped: GGUF metadata unreadable", extra={"reason": str(exc)})
        return None

    model_kind = str(metadata.get("tokenizer.ggml.model", ""))
    if model_kind != _GPT2_BPE_MODEL:
        logger.warning(
            "Tokenizer synthesis skipped: vocabulary is not gpt2 BPE",
            extra={"tokenizer_model": model_kind, "supported": _GPT2_BPE_MODEL},
        )
        return None

    try:
        import openvino
        import openvino_tokenizers
    except ImportError as exc:
        logger.warning("Tokenizer synthesis skipped: conversion stack unavailable", extra={"reason": str(exc)})
        return None

    try:
        hf_tokenizer = _build_hf_tokenizer(metadata, max_length)
        tokenizer_model, detokenizer_model = openvino_tokenizers.convert_tokenizer(
            hf_tokenizer,
            with_detokenizer=True,
            truncation=False,
            max_length=max_length,
        )
    except Exception as exc:  # noqa: BLE001 - third-party conversion
        logger.warning("Tokenizer synthesis failed; embedded tokenizer stays in use", extra={"reason": str(exc)})
        return None

    try:
        target = Path(output_dir)
        target.mkdir(parents=True, exist_ok=True)
        openvino.save_model(tokenizer_model, str(target / TOKENIZER_XML_FILENAME))
        openvino.save_model(detokenizer_model, str(target / DETOKENIZER_XML_FILENAME))
    except OSError as exc:
        logger.warning("Tokenizer synthesis could not write artifacts", extra={"reason": str(exc)})
        return None

    config = {
        "tokenizer_class": "PreTrainedTokenizerFast",
        "model_max_length": int(max_length),
        "chat_template": _chat_template(metadata),
        "eos_token": _token_text(metadata, "tokenizer.ggml.eos_token_id", list(metadata.get("tokenizer.ggml.tokens", []))),
        "bos_token": _token_text(metadata, "tokenizer.ggml.bos_token_id", list(metadata.get("tokenizer.ggml.tokens", []))),
        "pad_token": _token_text(metadata, "tokenizer.ggml.padding_token_id", list(metadata.get("tokenizer.ggml.tokens", []))),
        "add_bos_token": bool(metadata.get("tokenizer.ggml.add_bos_token", False)),
        "clean_up_tokenization_spaces": False,
    }
    config_path = target / TOKENIZER_CONFIG_FILENAME
    config_path.write_text(json.dumps(config, indent=2, ensure_ascii=True), encoding="utf-8")
    logger.info(
        "Tokenizer artifacts written",
        extra={"output_dir": str(target), "context_window": int(max_length)},
    )
    return config_path


def _artifacts_are_current(directory: Path, gguf_path: Path) -> bool:
    """Report whether every required artifact exists and is newer than the GGUF file.

    Args:
        directory: Candidate artifact directory.
        gguf_path: GGUF container that the artifacts were derived from.

    Returns:
        bool: True when the artifacts can be reused.
    """
    try:
        gguf_mtime = Path(gguf_path).stat().st_mtime
        for name in _REQUIRED_FILES:
            candidate = Path(directory) / name
            if not candidate.is_file() or candidate.stat().st_mtime < gguf_mtime:
                return False
    except OSError:
        return False
    return True


def _cache_directory(gguf_path: Path, max_length: int) -> Path:
    """Return the cache directory keyed by GGUF path, modification time and context window.

    Args:
        gguf_path: GGUF container.
        max_length: Model context window.

    Returns:
        Path: Cache directory for the derived artifacts.
    """
    resolved = Path(gguf_path).resolve()
    try:
        mtime = resolved.stat().st_mtime_ns
    except OSError:
        mtime = 0
    digest = hashlib.sha256(f"{resolved}:{mtime}:{max_length}".encode("utf-8")).hexdigest()[:16]
    return Path(DEFAULT_CACHE_DIR) / "tokenizers" / digest


def ensure_tokenizer_artifacts(model_dir: Path, gguf_path: Path, max_length: int) -> Optional[Path]:
    """Return a directory with reusable tokenizer artifacts, synthesizing them when needed.

    Artifacts shipped inside the model directory win. Otherwise they are built once into a cache
    directory keyed by the GGUF file and the context window.

    Args:
        model_dir: Model directory that may already contain tokenizer artifacts.
        gguf_path: GGUF container holding the vocabulary.
        max_length: Model context window.

    Returns:
        Optional[Path]: Directory holding the artifacts, or None when synthesis is unavailable.
    """
    packaged = Path(model_dir)
    if _artifacts_are_current(packaged, gguf_path):
        return packaged
    cache = _cache_directory(gguf_path, max_length)
    if _artifacts_are_current(cache, gguf_path):
        return cache
    built = build_tokenizer_from_gguf(gguf_path, cache, max_length)
    return cache if built is not None else None
