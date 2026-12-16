"""The thinking block must never reach the answer bubble."""

from __future__ import annotations

from arc_runner.server.routes_ollama import _ChatOutputParser, _split_chat_output

OPEN = "<\u200bthink>"
CLOSE = "<\u200b/think>"


def test_chat_output_parser_separates_reasoning_for_a_non_deepseek_model() -> None:
    """Qwen3 emits the same thinking markers; the answer must not carry them."""
    parser = _ChatOutputParser("qwen3-0.6b-int4-ov")
    first = parser.feed(OPEN + "weighing options")
    second = parser.feed(CLOSE + "Blue and green.")
    assert OPEN not in first["content"]
    assert OPEN not in second["content"]
    assert "Blue and green." in second["content"]
    assert "weighing options" in first["thinking"] + second["thinking"]


def test_chat_output_parser_streams_plain_text_untouched() -> None:
    """A model without reasoning markers keeps its whole output as content."""
    parser = _ChatOutputParser("llama-3.2-1b")
    out = parser.feed("Hello there.")
    assert out == {"thinking": "", "content": "Hello there."}


def test_split_chat_output_handles_a_complete_result() -> None:
    """One-shot parsing follows the same rule as the stream."""
    thinking, content = _split_chat_output(OPEN + "hmm" + CLOSE + "Answer.", "qwen3-0.6b-int4-ov").values()
    assert thinking == "hmm"
    assert content == "Answer."


def test_chat_output_parser_handles_a_pre_opened_thinking_block() -> None:
    """The chat template opens the block, so only the close marker is generated."""
    parser = _ChatOutputParser("qwen3-0.6b-int4-ov", pre_opened=True)
    first = parser.feed("Let me think about colours.")
    assert first["content"] == ""
    assert "Let me think" in first["thinking"]
    second = parser.feed("I pick two. " + CLOSE + "Blue and green.")
    assert second["content"].startswith("Blue and green.")
    assert "I pick two." in second["thinking"]
