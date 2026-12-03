"""Tokenizer artifact synthesis: an uncapped, per-model tokenizer built from GGUF metadata."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import pytest

from arc_runner.quant import tokenizer_artifacts as ta


def _bytes_to_unicode() -> Dict[int, str]:
    """Return the GPT-2 byte-to-unicode table.

    The table is rebuilt here instead of importing
    ``transformers.models.gpt2.tokenization_gpt2.bytes_to_unicode``, which moved out of that
    module in transformers 5 and broke this suite on a clean runner.

    Returns:
        Dict[int, str]: Byte value to printable unicode character.
    """
    printable = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    mapping = {value: chr(value) for value in printable}
    offset = 0
    for value in range(256):
        if value not in mapping:
            mapping[value] = chr(256 + offset)
            offset += 1
    return mapping


def _byte_level_vocab() -> List[str]:
    """Return the 256 GPT-2 byte-level tokens plus three special tokens."""
    vocab = list(_bytes_to_unicode().values())
    vocab.extend(["<|endoftext|>", "<|im_end|>", "<|im_start|>"])
    return vocab


def _metadata(model: str = "gpt2", pre: str = "qwen2") -> Dict[str, Any]:
    """Build minimal GGUF tokenizer metadata with a byte-level vocabulary."""
    vocab = _byte_level_vocab()
    return {
        "tokenizer.ggml.model": model,
        "tokenizer.ggml.pre": pre,
        "tokenizer.ggml.tokens": vocab,
        "tokenizer.ggml.merges": [],
        "tokenizer.ggml.bos_token_id": 256,
        "tokenizer.ggml.eos_token_id": 257,
        "tokenizer.ggml.padding_token_id": 256,
        "tokenizer.ggml.add_bos_token": False,
    }


class _FakeParser:
    """Stand-in for GGUFParser that returns fixed metadata."""

    def __init__(self, path: Path, metadata: Optional[Dict[str, Any]] = None) -> None:
        self._metadata = metadata if metadata is not None else _metadata()

    @property
    def metadata(self) -> Dict[str, Any]:
        """Return the fixed metadata mapping."""
        return self._metadata


def test_build_tokenizer_from_gguf_when_vocab_present_then_encodes_more_than_8192_tokens(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The rebuilt tokenizer must not inherit OpenVINO's 8192-token GGUF cap."""
    pytest.importorskip("transformers")
    pytest.importorskip("tokenizers")
    import openvino_genai as ov_genai

    gguf = tmp_path / "model.gguf"
    gguf.write_bytes(b"GGUF")
    out = tmp_path / "tok"
    monkeypatch.setattr(ta, "GGUFParser", lambda path: _FakeParser(path))

    config_path = ta.build_tokenizer_from_gguf(gguf, out, max_length=32768)

    assert config_path is not None
    tokenizer = ov_genai.Tokenizer(str(out))
    text = "a" * 9000
    assert int(tokenizer.encode(text).input_ids.get_shape()[-1]) > 8192


def test_build_tokenizer_from_gguf_when_model_is_not_gpt2_bpe_then_returns_none_and_warns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """SentencePiece GGUF vocabularies are refused instead of being misread as BPE."""
    gguf = tmp_path / "model.gguf"
    gguf.write_bytes(b"GGUF")
    monkeypatch.setattr(ta, "GGUFParser", lambda path: _FakeParser(path, _metadata(model="llama")))

    with caplog.at_level("WARNING"):
        config_path = ta.build_tokenizer_from_gguf(gguf, tmp_path / "tok", max_length=8192)

    assert config_path is None
    assert any("not gpt2" in record.message.lower() or "bpe" in record.message.lower() for record in caplog.records)


def test_build_tokenizer_from_gguf_when_special_ids_are_missing_then_falls_back_to_vocab_tail(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Missing special-token ids do not abort the build; they resolve to None."""
    pytest.importorskip("transformers")
    pytest.importorskip("tokenizers")
    metadata = _metadata()
    metadata.pop("tokenizer.ggml.eos_token_id")
    gguf = tmp_path / "model.gguf"
    gguf.write_bytes(b"GGUF")
    monkeypatch.setattr(ta, "GGUFParser", lambda path: _FakeParser(path, metadata))

    config_path = ta.build_tokenizer_from_gguf(gguf, tmp_path / "tok", max_length=4096)

    assert config_path is not None
    written = json.loads(Path(config_path).read_text(encoding="utf-8"))
    assert written["model_max_length"] == 4096
    assert written["chat_template"]


def test_tokenizer_config_model_max_length_equals_requested_context(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """model_max_length records the per-model context, never a hardcoded 8192."""
    pytest.importorskip("transformers")
    pytest.importorskip("tokenizers")
    gguf = tmp_path / "model.gguf"
    gguf.write_bytes(b"GGUF")
    monkeypatch.setattr(ta, "GGUFParser", lambda path: _FakeParser(path))

    config_path = ta.build_tokenizer_from_gguf(gguf, tmp_path / "tok", max_length=32768)

    written = json.loads(Path(config_path).read_text(encoding="utf-8"))
    assert written["model_max_length"] == 32768


def test_ensure_tokenizer_artifacts_when_artifacts_are_current_then_reuses_without_rebuild(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A tokenizer newer than the GGUF is reused; synthesis is not repeated."""
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    gguf = model_dir / "model.gguf"
    gguf.write_bytes(b"GGUF")
    for name in (ta.TOKENIZER_XML_FILENAME, ta.DETOKENIZER_XML_FILENAME, ta.TOKENIZER_CONFIG_FILENAME):
        (model_dir / name).write_text("{}", encoding="utf-8")

    called: List[int] = []

    def _fail(*args: Any, **kwargs: Any) -> Path:
        called.append(1)
        raise AssertionError("rebuild must not run when artifacts are current")

    monkeypatch.setattr(ta, "build_tokenizer_from_gguf", _fail)

    resolved = ta.ensure_tokenizer_artifacts(model_dir, gguf, max_length=32768)

    assert resolved == model_dir
    assert called == []


def test_ensure_tokenizer_artifacts_when_build_fails_then_returns_none_without_writing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failed synthesis degrades to the embedded tokenizer, never to a broken stub."""
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    gguf = model_dir / "model.gguf"
    gguf.write_bytes(b"GGUF")
    monkeypatch.setattr(ta, "build_tokenizer_from_gguf", lambda *a, **k: None)

    assert ta.ensure_tokenizer_artifacts(model_dir, gguf, max_length=32768) is None
    assert not (model_dir / ta.TOKENIZER_XML_FILENAME).exists()
