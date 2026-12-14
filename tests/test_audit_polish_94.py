"""Red-first regression tests for Issue #94 Slice A."""

import builtins
import importlib
import json
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

import numpy as np

from arc_runner.cli import doctor
from arc_runner.engine.audio_engine import SynthesisResult
from arc_runner.engine.video_engine import VideoEngine, VideoGenerationRequest, _seed_generator

cli_main = importlib.import_module("arc_runner.cli.main")


def test_check_openvino_versions_patched_runtime_match_returns_warn(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Patched openvino_genai runtime matching openvino major.minor warns on dist-info skew."""
    fake_genai = SimpleNamespace(__version__="2026.5.0.0-23-6f5124dc062")
    monkeypatch.setitem(sys.modules, "openvino_genai", fake_genai)

    result = doctor.check_openvino_versions("2026.5.0", "2026.4.1.0", "2026.4.1.0")

    assert result.status == doctor.WARN
    assert "runtime" in result.detail.lower()
    assert "dist-info" in result.detail.lower()
    assert result.value["openvino_genai_runtime"] == "2026.5.0.0-23-6f5124dc062"


def test_check_openvino_versions_true_mismatch_returns_fail(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """True mismatch in both dist-info and runtime (or unimportable) still returns FAIL."""
    fake_genai = SimpleNamespace(__version__="2026.4.1.0")
    monkeypatch.setitem(sys.modules, "openvino_genai", fake_genai)

    mismatch_result = doctor.check_openvino_versions("2026.5.0", "2026.4.1.0", "2026.4.1.0")
    assert mismatch_result.status == doctor.FAIL

    monkeypatch.delitem(sys.modules, "openvino_genai", raising=False)
    real_import = builtins.__import__

    def _blocked_import(name: str, *args: object, **kwargs: object) -> object:
        if name == "openvino_genai":
            raise ImportError("No module named 'openvino_genai'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _blocked_import)
    unimportable_result = doctor.check_openvino_versions("2026.5.0", "2026.4.1.0", "2026.4.1.0")
    assert unimportable_result.status == doctor.FAIL


def test_handle_tts_json_omits_raw_audio_samples_and_includes_output_file(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path,
) -> None:
    """TTS JSON output emits compact metadata with output_file and omits audio_samples."""
    fake_result = SynthesisResult(
        audio_samples=[0.1, -0.2, 0.3, -0.4],
        sample_rate=24000,
        duration_s=1.25,
        latency_s=0.25,
        rtf=0.2,
        throughput_audio_s_per_s=5.0,
        device_used="GPU",
        voice_used="af_heart",
        model_name="kokoro-82m",
    )
    fake_engine = MagicMock()
    fake_engine.synthesize.return_value = fake_result

    fake_audio_module = SimpleNamespace(
        AudioEngine=MagicMock(return_value=fake_engine),
        AudioEngineConfig=MagicMock(),
    )
    monkeypatch.setitem(sys.modules, "arc_runner.engine.audio_engine", fake_audio_module)
    monkeypatch.setattr(cli_main, "ModelManager", MagicMock())

    out_wav = tmp_path / "speech.wav"
    rc = cli_main.handle_tts(
        prompt="hello world",
        output_path=str(out_wav),
        model_id="kokoro-82m",
        voice="af_heart",
        speed=1.0,
        device="GPU",
        json_output=True,
    )

    assert rc == 0
    captured = capsys.readouterr().out.strip()
    assert "\n" not in captured
    payload = json.loads(captured)
    assert "audio_samples" not in payload
    assert payload["output_file"] == str(out_wav.resolve())
    assert payload["sample_count"] == 4
    assert payload["sample_rate"] == 24000
    assert payload["duration_s"] == 1.25
    assert payload["latency_s"] == 0.25
    assert payload["rtf"] == 0.2
    assert payload["device_used"] == "GPU"
    assert payload["voice_used"] == "af_heart"
    assert payload["model_name"] == "kokoro-82m"


class _RecordingVideoPipeline:
    """Capture the keyword arguments a text-to-video request reaches the pipeline with."""

    def __init__(self, num_frames: int = 4) -> None:
        self.calls: list[dict[str, object]] = []
        self._num_frames = num_frames

    def generate(self, prompt: str, **kwargs: object) -> SimpleNamespace:
        self.calls.append(dict(kwargs))
        frames = np.zeros((self._num_frames, 8, 8, 3), dtype=np.float32)
        return SimpleNamespace(video=frames)

    def get_performance_metrics(self) -> object:
        raise RuntimeError("no perf metrics in this fake pipeline")


def _run_video_request(pipeline: _RecordingVideoPipeline, seed: object) -> None:
    engine = VideoEngine()
    engine._pipeline = pipeline
    engine._active_device = "CPU"
    engine.generate(
        VideoGenerationRequest(
            prompt="a red cube rotating",
            num_frames=4,
            width=64,
            height=64,
            num_inference_steps=2,
            rng_seed=seed,
        )
    )


def test_generate_video_forwards_rng_seed_as_pipeline_generator() -> None:
    """A request seed reaches the pipeline as a generator, so one seed gives one latent draw."""
    pipeline = _RecordingVideoPipeline()
    _run_video_request(pipeline, seed=1234)

    generator = pipeline.calls[0]["generator"]
    assert type(generator).__name__ == "CppStdGenerator"
    reference = _seed_generator(1234)
    assert [generator.next() for _ in range(3)] == [reference.next() for _ in range(3)]


def test_generate_video_omits_generator_when_seed_is_absent() -> None:
    """Without a seed the pipeline stays unseeded instead of receiving a fabricated one."""
    pipeline = _RecordingVideoPipeline()
    _run_video_request(pipeline, seed=None)

    assert "generator" not in pipeline.calls[0]
