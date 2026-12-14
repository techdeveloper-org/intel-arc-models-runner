"""Tests for the local-model evaluation harness.

The harness produces the speed and quality numbers quoted for this project, so it is tested like
production code: a silent bug in `strip_thinking` once turned correct answers into failures (a
zero-width character inside the marker), which is exactly the kind of error this module pins.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any, Dict

import pytest

HARNESS = Path(__file__).resolve().parents[1] / "scripts" / "arc_local_eval.py"
LT, GT = chr(60), chr(62)
OPEN_TAG = LT + "think" + GT
CLOSE_TAG = LT + "/think" + GT
ZERO_WIDTH = chr(0x200B)


@pytest.fixture(scope="module")
def harness() -> Any:
    """Load scripts/arc_local_eval.py as a module.

    Returns:
        Any: The imported harness module.
    """
    spec = importlib.util.spec_from_file_location("arc_local_eval", HARNESS)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_harness_source_shouldBePureAscii() -> None:
    """Stray zero-width characters in markers are invisible in review, so the file must be ASCII."""
    source = HARNESS.read_text(encoding="utf-8")

    assert source.isascii(), [f"U+{ord(ch):04X}" for ch in source if ord(ch) > 127][:10]


def test_stripThinking_shouldRemoveAsciiBlock(harness: Any) -> None:
    """A normal reasoning block is removed and the visible answer survives."""
    assert harness.strip_thinking(OPEN_TAG + "reasoning" + CLOSE_TAG + " BANANA") == "BANANA"


def test_stripThinking_shouldRemoveBlockWithZeroWidthMarker(harness: Any) -> None:
    """A zero-width character inside the closing marker must not defeat the strip."""
    text = OPEN_TAG + "reasoning" + LT + ZERO_WIDTH + "/think" + GT + " BANANA"

    assert harness.strip_thinking(text) == "BANANA"


def test_stripThinking_shouldReturnEmpty_whenBlockIsUnterminated(harness: Any) -> None:
    """An unterminated block means the budget was spent reasoning: no answer exists."""
    assert harness.strip_thinking(OPEN_TAG + "still thinking") == ""


def test_stripThinking_shouldLeavePlainAnswerUntouched(harness: Any) -> None:
    """Text with no reasoning markers is returned unchanged."""
    assert harness.strip_thinking("  42 ") == "42"


@pytest.mark.parametrize(
    ("text", "expected"),
    [("391", True), ("the answer is 391", True), ("289" , False), ("", False)],
)
def test_grade_shouldOnlyAcceptTheExactInteger(harness: Any, text: str, expected: bool) -> None:
    """Arithmetic is graded on the digits found, so a near miss fails."""
    case: Dict[str, Any] = {"id": "arithmetic", "check": "int_equals", "expect": 391}

    assert harness.grade(case, text)["passed"] is expected


def test_grade_shouldAcceptFencedJson(harness: Any) -> None:
    """A JSON answer wrapped in prose or a code fence is still parsed and compared exactly."""
    case: Dict[str, Any] = {"id": "json_exact", "check": "json_equals", "expect": {"city": "Paris", "country": "France"}}
    answer = 'Here it is:\n```json\n{"city": "Paris", "country": "France"}\n```'

    assert harness.grade(case, answer)["passed"] is True


def test_grade_shouldExecuteTheCodingAnswer(harness: Any) -> None:
    """The coding case runs the produced function, so a wrong implementation cannot pass."""
    case: Dict[str, Any] = {"id": "coding_fib", "check": "python_unit_test", "expect": [0, 1, 1, 2, 3, 5, 8, 13, 21, 34, 55]}
    correct = "```python\ndef fib(n):\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a\n```"
    wrong = "```python\ndef fib(n):\n    return n * 2\n```"

    assert harness.grade(case, correct)["passed"] is True
    assert harness.grade(case, wrong)["passed"] is False


def test_grade_shouldFailBrokenPythonAndMissingFunction(harness: Any) -> None:
    """Syntax errors and a missing entry point are failures with a reason, not exceptions."""
    case: Dict[str, Any] = {"id": "coding_fib", "check": "python_unit_test", "expect": [0, 1, 1, 2]}

    syntax = harness.grade(case, "```python\ndef fib(n)\n    return n\n```")
    missing = harness.grade(case, "```python\nx = 1\n```")

    assert syntax["passed"] is False and "syntax error" in syntax["detail"]
    assert missing["passed"] is False and "no callable" in missing["detail"]


def test_transcriptionResult_shouldCarryTheLanguageTheRouteReports() -> None:
    """The media route reads res.language, so the model must expose it or transcription 500s."""
    from arc_runner.engine.audio_engine import TranscriptionResult

    result = TranscriptionResult(
        text="hello",
        latency_s=0.1,
        audio_duration_s=1.0,
        rtf=0.1,
        throughput_audio_s_per_s=10.0,
        device_used="GPU",
        model_name="whisper-base",
    )

    assert result.language == "auto"


def test_vadGate_shouldNotMistakeLeadingSilenceForASilentRecording() -> None:
    """A clip that opens with a pause is speech: the gate must inspect the loudest window."""
    import numpy as np

    from arc_runner.engine.audio_engine import AudioEngine, AudioEngineConfig

    engine = AudioEngine(AudioEngineConfig())
    silence = np.zeros(2048, dtype=np.float32)  # 128 ms of leading silence, as a TTS clip has
    tone = (0.2 * np.sin(2.0 * np.pi * 220.0 * np.arange(8000) / 16000.0)).astype(np.float32)
    speech_after_pause = np.concatenate([silence, tone])

    assert engine._is_silence_or_noise(speech_after_pause) is False


def test_vadGate_shouldStillRejectDigitalSilenceAndTinyNoise() -> None:
    """The gate keeps its purpose: all-zero audio and inaudible noise are skipped."""
    import numpy as np

    from arc_runner.engine.audio_engine import AudioEngine, AudioEngineConfig

    engine = AudioEngine(AudioEngineConfig())

    assert engine._is_silence_or_noise(np.zeros(4800, dtype=np.float32)) is True
    tiny_noise = (np.random.default_rng(7).standard_normal(4800) * 1e-6).astype(np.float32)
    assert engine._is_silence_or_noise(tiny_noise) is True
