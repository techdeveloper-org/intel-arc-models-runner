"""Chat rendering tests: the model's own template must win over the hard-coded ChatML.

Hard-coding ChatML made chat quality depend on the model family: Llama-3.2 was fed `<|im_start|>`
tokens it does not know, so it answered the wrong question or never emitted its end-of-turn token.
These tests pin the rule that the tokenizer's template is used when it exists and the previous
rendering is kept when it does not, so no model regresses.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List

import pytest

from arc_runner.engine.chat_template import render_chat
from arc_runner.server import routes_ollama, routes_openai

MODEL_STORE = Path("D:/ai-models/arc-runner")
TEMPLATED = "the model's own rendering"


def _messages() -> List[Dict[str, str]]:
    """Return a one-turn conversation.

    Returns:
        List[Dict[str, str]]: A single user turn.
    """
    return [{"role": "user", "content": "What is 17 * 23?"}]


def test_render_chat_shouldReturnNone_whenNoModelDirectoryIsGiven() -> None:
    """Without a directory there is nothing to read a template from."""
    assert render_chat(None, _messages()) is None


def test_render_chat_shouldReturnNone_whenTheDirectoryHasNoTemplate(tmp_path: Path) -> None:
    """A directory without tokenizer files is a fallback, never an exception."""
    assert render_chat(tmp_path, _messages()) is None


def test_ollamaChat_shouldRenderWithTheModelTemplate_whenOneExists(monkeypatch: pytest.MonkeyPatch) -> None:
    """The Ollama chat route uses the templated prompt instead of ChatML."""
    monkeypatch.setattr(routes_ollama, "render_chat", lambda _dir, _msgs: TEMPLATED)
    messages = [SimpleNamespace(role="user", content="hi")]

    assert routes_ollama._format_chat_prompt(messages, "llama-3.2-3b", Path("some/dir")) == TEMPLATED


def test_ollamaChat_shouldFallBackToChatml_whenNoTemplateExists(monkeypatch: pytest.MonkeyPatch) -> None:
    """Without a template the previous ChatML rendering is kept unchanged."""
    monkeypatch.setattr(routes_ollama, "render_chat", lambda _dir, _msgs: None)
    messages = [SimpleNamespace(role="user", content="hi")]

    prompt = routes_ollama._format_chat_prompt(messages, "qwen3-1.7b-int4-ov", None)

    assert "<|im_start|>user" in prompt
    assert "<|im_start|>assistant" in prompt


def test_openaiChat_shouldRenderWithTheModelTemplate_whenOneExists(monkeypatch: pytest.MonkeyPatch) -> None:
    """The OpenAI-compatible chat route uses the templated prompt instead of ChatML."""
    monkeypatch.setattr(routes_openai, "render_chat", lambda _dir, _msgs: TEMPLATED)
    request = SimpleNamespace(messages=[SimpleNamespace(role="user", content="hi")])

    assert routes_openai._chat_prompt(request, Path("some/dir")) == TEMPLATED


def test_openaiChat_shouldFallBackToChatml_whenNoTemplateExists(monkeypatch: pytest.MonkeyPatch) -> None:
    """The OpenAI-compatible route keeps the ChatML rendering for models without a template."""
    monkeypatch.setattr(routes_openai, "render_chat", lambda _dir, _msgs: None)
    request = SimpleNamespace(messages=[SimpleNamespace(role="user", content="hi")])

    prompt = routes_openai._chat_prompt(request, None)

    assert "<|im_start|>user" in prompt


def _harness_available() -> bool:
    """Report whether the real model store is present on this machine.

    Returns:
        bool: True when the D: store holds the models used for the template checks.
    """
    return (MODEL_STORE / "llama-3.2-3b" / "tokenizer_config.json").exists()


@pytest.mark.skipif(not _harness_available(), reason="D:/ai-models/arc-runner is not present")
@pytest.mark.parametrize(
    ("model", "marker"),
    [
        ("llama-3.2-3b", "<|start_header_id|>"),
        ("phi-3.5-mini", "<|user|>"),
        ("qwen3-1.7b-int4-ov", "<|im_start|>"),
    ],
)
def test_render_chat_shouldUseEachFamilysOwnTemplate(model: str, marker: str) -> None:
    """Three different families each render with their own control tokens, from one code path."""
    rendered = render_chat(MODEL_STORE / model, _messages())

    assert rendered is not None and marker in rendered


def test_harness_module_shouldImport() -> None:
    """The evaluation harness stays importable, so scripts never depend on a broken entry point."""
    spec = importlib.util.spec_from_file_location("arc_local_eval", Path("scripts/arc_local_eval.py"))
    module: Any = importlib.util.module_from_spec(spec)

    spec.loader.exec_module(module)

    assert callable(module.main)


def test_ollamaGenerate_shouldRenderTheModelTemplate_whenRawIsNotRequested(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A plain /api/generate call on an instruct model must reach the engine templated."""
    from fastapi.testclient import TestClient

    from tests.anthropic_support import MODEL, ScriptedEngine, make_app

    engine = ScriptedEngine()
    client = TestClient(make_app(tmp_path, engine), base_url="http://localhost")
    monkeypatch.setattr(routes_ollama, "render_chat", lambda _dir, _msgs: "TEMPLATED-PROMPT")

    response = client.post("/api/generate", json={"model": MODEL, "prompt": "What is 17*23?", "stream": False})

    assert response.status_code == 200
    assert engine.prompts, "the engine received no prompt"
    assert engine.prompts[-1].startswith("TEMPLATED-PROMPT")


def test_ollamaGenerate_shouldSendTheRawPrompt_whenRawIsTrue(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """`options.raw` keeps Ollama's escape hatch: the prompt reaches the engine untouched."""
    from fastapi.testclient import TestClient

    from tests.anthropic_support import MODEL, ScriptedEngine, make_app

    engine = ScriptedEngine()
    client = TestClient(make_app(tmp_path, engine), base_url="http://localhost")
    monkeypatch.setattr(routes_ollama, "render_chat", lambda _dir, _msgs: "TEMPLATED-PROMPT")

    response = client.post(
        "/api/generate",
        json={"model": MODEL, "prompt": "raw text", "stream": False, "options": {"raw": True}},
    )

    assert response.status_code == 200
    assert engine.prompts[-1].strip() == "raw text"
