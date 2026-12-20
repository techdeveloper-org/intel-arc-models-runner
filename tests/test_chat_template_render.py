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

def _models_store() -> Path:
    """Locate the installed models directory: ARC_RUNNER_MODELS_DIR, then C: then D:.

    Returns:
        Path: Existing or candidate model store directory.
    """
    import os

    candidates = [os.environ.get("ARC_RUNNER_MODELS_DIR", ""), "C:/ai-models/arc-runner", "D:/ai-models/arc-runner"]
    for candidate in candidates:
        if candidate and (Path(candidate) / "llama-3.2-3b" / "tokenizer_config.json").exists():
            return Path(candidate)
    return Path("D:/ai-models/arc-runner")


MODEL_STORE = _models_store()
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
    monkeypatch.setattr(routes_ollama, "render_chat", lambda _dir, _msgs, tools=None, thinking=None: TEMPLATED)
    messages = [SimpleNamespace(role="user", content="hi")]

    assert routes_ollama._format_chat_prompt(messages, "llama-3.2-3b", Path("some/dir")) == TEMPLATED


def test_ollamaChat_shouldFallBackToChatml_whenNoTemplateExists(monkeypatch: pytest.MonkeyPatch) -> None:
    """Without a template the previous ChatML rendering is kept unchanged."""
    monkeypatch.setattr(routes_ollama, "render_chat", lambda _dir, _msgs, tools=None, thinking=None: None)
    messages = [SimpleNamespace(role="user", content="hi")]

    prompt = routes_ollama._format_chat_prompt(messages, "qwen3-1.7b-int4-ov", None)

    assert "<|im_start|>user" in prompt
    assert "<|im_start|>assistant" in prompt


def test_openaiChat_shouldRenderWithTheModelTemplate_whenOneExists(monkeypatch: pytest.MonkeyPatch) -> None:
    """The OpenAI-compatible chat route uses the templated prompt instead of ChatML."""
    monkeypatch.setattr(routes_openai, "render_chat", lambda _dir, _msgs, tools=None, thinking=None: TEMPLATED)
    request = SimpleNamespace(messages=[SimpleNamespace(role="user", content="hi")])

    assert routes_openai._chat_prompt(request, Path("some/dir")) == TEMPLATED


def test_openaiChat_shouldFallBackToChatml_whenNoTemplateExists(monkeypatch: pytest.MonkeyPatch) -> None:
    """The OpenAI-compatible route keeps the ChatML rendering for models without a template."""
    monkeypatch.setattr(routes_openai, "render_chat", lambda _dir, _msgs, tools=None, thinking=None: None)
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
    monkeypatch.setattr(routes_ollama, "render_chat", lambda _dir, _msgs, tools=None, thinking=None: "TEMPLATED-PROMPT")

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
    monkeypatch.setattr(routes_ollama, "render_chat", lambda _dir, _msgs, tools=None, thinking=None: "TEMPLATED-PROMPT")

    response = client.post(
        "/api/generate",
        json={"model": MODEL, "prompt": "raw text", "stream": False, "options": {"raw": True}},
    )

    assert response.status_code == 200
    assert engine.prompts[-1].strip() == "raw text"


class _RecordingTokenizer:
    """Tokenizer double that records the keyword arguments it receives."""

    def __init__(self, reject_tools: bool = False) -> None:
        """Store whether the double should refuse the ``tools`` keyword.

        Args:
            reject_tools: When True, passing ``tools`` raises TypeError like an older runtime.
        """
        self.calls: List[Dict[str, Any]] = []
        self.last_messages: Any = None
        self._reject_tools = reject_tools

    def apply_chat_template(self, messages: Any, **kwargs: Any) -> str:
        """Record the call and return a marker string.

        Args:
            messages: Chat turns.
            **kwargs: Keyword arguments forwarded by the renderer.

        Returns:
            str: A marker identifying whether tools reached the double.

        Raises:
            TypeError: When ``tools`` is passed and this double refuses it.
        """
        self.calls.append(dict(kwargs))
        self.last_messages = messages
        if self._reject_tools and "tools" in kwargs:
            raise TypeError("apply_chat_template() got an unexpected keyword argument 'tools'")
        return "RENDERED-WITH-TOOLS" if "tools" in kwargs else "RENDERED-PLAIN"


def _function_tools() -> List[Dict[str, Any]]:
    """Return one OpenAI-shaped function tool.

    Returns:
        List[Dict[str, Any]]: A single ``Write`` tool definition.
    """
    return [
        {
            "type": "function",
            "function": {"name": "Write", "description": "write a file", "parameters": {"type": "object", "properties": {}}},
        }
    ]


def test_render_chat_shouldForwardTools_whenToolsAreGiven(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Tools must reach the model's own template; otherwise the model never learns the schema."""
    tokenizer = _RecordingTokenizer()
    monkeypatch.setattr("arc_runner.engine.chat_template._tokenizer_for", lambda _dir: tokenizer)

    rendered = render_chat(tmp_path, _messages(), tools=_function_tools())

    assert rendered == "RENDERED-WITH-TOOLS"
    assert tokenizer.calls[-1]["tools"] == _function_tools()
    assert tokenizer.calls[-1]["add_generation_prompt"] is True


def test_render_chat_shouldRetryWithoutTools_whenTheRuntimeRejectsTheKeyword(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An older runtime without tool support must still render the turns, not return None."""
    tokenizer = _RecordingTokenizer(reject_tools=True)
    monkeypatch.setattr("arc_runner.engine.chat_template._tokenizer_for", lambda _dir: tokenizer)

    rendered = render_chat(tmp_path, _messages(), tools=_function_tools())

    assert rendered == "RENDERED-PLAIN"
    assert len(tokenizer.calls) == 2
    assert "tools" not in tokenizer.calls[-1]


def test_render_chat_shouldIgnoreAnEmptyToolList(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """An empty tool list is the no-tool case, so the plain template path is used."""
    tokenizer = _RecordingTokenizer()
    monkeypatch.setattr("arc_runner.engine.chat_template._tokenizer_for", lambda _dir: tokenizer)

    rendered = render_chat(tmp_path, _messages(), tools=[])

    assert rendered == "RENDERED-PLAIN"
    assert "tools" not in tokenizer.calls[-1]


def test_engine_shouldRenderToolsThroughTheModelTemplate_whenToolsAreGiven(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The engine hook the Anthropic route looks for must exist and pass tools to the template."""
    from arc_runner.engine.openvino_engine import OpenVINOGenAIEngine

    captured: Dict[str, Any] = {}

    def _fake_render(model_dir: Any, messages: Any, tools: Any = None, thinking: Any = None) -> str:
        captured.update({"model_dir": model_dir, "messages": messages, "tools": tools, "thinking": thinking})
        return "ENGINE-RENDERED"

    monkeypatch.setattr("arc_runner.engine.openvino_engine.render_chat", _fake_render)
    engine = OpenVINOGenAIEngine()
    engine._model_path = str(MODEL_STORE / "llama-3.2-3b")

    rendered = engine.render_chat_with_tools([{"role": "user", "content": "hi"}], _function_tools())

    assert rendered == "ENGINE-RENDERED"
    assert captured["tools"] == _function_tools()
    assert captured["messages"] == [{"role": "user", "content": "hi"}]


def test_engine_shouldRenderNothing_whenNoModelIsLoaded() -> None:
    """Without a loaded model there is no template to read, so the caller keeps its fallback."""
    from arc_runner.engine.openvino_engine import OpenVINOGenAIEngine

    engine = OpenVINOGenAIEngine()

    assert engine.render_chat_with_tools([{"role": "user", "content": "hi"}], _function_tools()) is None


def test_render_chat_shouldDisableThinking_whenAskedForToolCalls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Thinking off must reach the template through ``extra_context``, the only supported lever."""
    tokenizer = _RecordingTokenizer()
    monkeypatch.setattr("arc_runner.engine.chat_template._tokenizer_for", lambda _dir: tokenizer)

    render_chat(tmp_path, _messages(), tools=_function_tools(), thinking=False)

    assert tokenizer.calls[-1]["extra_context"] == {"enable_thinking": False}


def test_render_chat_shouldLeaveThinkingAlone_whenNotSpecified(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without an explicit request the template's own default is kept."""
    tokenizer = _RecordingTokenizer()
    monkeypatch.setattr("arc_runner.engine.chat_template._tokenizer_for", lambda _dir: tokenizer)

    render_chat(tmp_path, _messages(), tools=_function_tools())

    assert tokenizer.calls[-1]["extra_context"] is None


def test_thinking_for_tools_shouldDefaultToOff() -> None:
    """Agent turns answer directly by default, so a tool call does not wait for a thought block."""
    from arc_runner.engine.chat_template import thinking_for_tools

    assert thinking_for_tools() is False


@pytest.mark.parametrize(("value", "expected"), [("on", True), ("auto", None), ("0", False), ("bogus", False)])
def test_thinking_for_tools_shouldFollowTheEnvironment(
    monkeypatch: pytest.MonkeyPatch, value: str, expected: Any
) -> None:
    """Each documented ARC_THINKING value maps to one behaviour."""
    from arc_runner.engine.chat_template import thinking_for_tools

    monkeypatch.setenv("ARC_THINKING", value)

    assert thinking_for_tools() is expected


def test_thinking_for_chat_shouldDefaultToOff() -> None:
    """Plain chat answers directly by default, so Qwen3 does not burn the token budget on thought blocks."""
    from arc_runner.engine.chat_template import thinking_for_chat

    assert thinking_for_chat() is False


@pytest.mark.parametrize(
    ("value", "expected"),
    [("off", False), ("on", True), ("auto", None), ("", None), ("garbage", False)],
)
def test_thinking_for_chat_shouldFollowTheEnvironment(
    monkeypatch: pytest.MonkeyPatch, value: str, expected: Optional[bool]
) -> None:
    """ARC_THINKING governs plain chat the same way it governs tool requests."""
    from arc_runner.engine.chat_template import thinking_for_chat

    monkeypatch.setenv("ARC_THINKING", value)

    assert thinking_for_chat() is expected


def test_openai_chat_shouldPassThinkingDecisionToTheTemplate(monkeypatch: pytest.MonkeyPatch) -> None:
    """The OpenAI route must hand the env decision to render_chat, not leave the template default."""
    from arc_runner.server import routes_openai
    from arc_runner.server.schemas import OpenAIChatCompletionRequest, OpenAIChatMessage

    captured: Dict[str, Any] = {}

    def _fake_render(model_dir: Any, messages: Any, tools: Any = None, thinking: Any = None) -> str:
        captured["thinking"] = thinking
        return "RENDERED"

    monkeypatch.setattr(routes_openai, "render_chat", _fake_render)
    request = OpenAIChatCompletionRequest(
        model="qwen3-4b", messages=[OpenAIChatMessage(role="user", content="hi")]
    )

    prompt = routes_openai._chat_prompt(request, model_dir=None)

    assert prompt == "RENDERED"
    assert captured["thinking"] is False


def test_ollama_chat_shouldPassThinkingDecisionToTheTemplate(monkeypatch: pytest.MonkeyPatch) -> None:
    """The Ollama chat route must hand the env decision to render_chat as well."""
    from arc_runner.server import routes_ollama

    captured: Dict[str, Any] = {}

    def _fake_render(model_dir: Any, messages: Any, tools: Any = None, thinking: Any = None) -> str:
        captured["thinking"] = thinking
        return "RENDERED"

    monkeypatch.setattr(routes_ollama, "render_chat", _fake_render)
    message = SimpleNamespace(role="user", content="hi")

    prompt = routes_ollama._format_chat_prompt([message], "qwen3-4b", model_dir=None)

    assert prompt == "RENDERED"
    assert captured["thinking"] is False


def test_render_chat_shouldKeepToolCallFields_whenMessagesCarryThem(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Assistant tool_calls and role "tool" results reach the template instead of being flattened."""
    tokenizer = _RecordingTokenizer()
    monkeypatch.setattr("arc_runner.engine.chat_template._tokenizer_for", lambda _dir: tokenizer)
    calls = [{"type": "function", "function": {"name": "Write", "arguments": {"path": "a.py"}}}]
    messages = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "", "tool_calls": calls},
        {"role": "tool", "content": "done"},
    ]

    render_chat(tmp_path, messages, tools=_function_tools())

    assert tokenizer.last_messages[1]["tool_calls"] == calls
    assert tokenizer.last_messages[2] == {"role": "tool", "content": "done"}
