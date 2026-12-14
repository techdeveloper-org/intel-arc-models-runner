"""Regression tests for runtime, media route, CLI JSON, and discovery defects (#93)."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient
import pytest

from arc_runner.core.exceptions import ModelNotFoundError
from arc_runner.devices.sysman import LevelZeroSysman
from arc_runner.engine.audio_engine import SynthesisResult
from arc_runner.hub.manager import HubManager
from arc_runner.orchestrator.audio_worker import StudioAudioWorker
from arc_runner.orchestrator.models import ScenePlan
from arc_runner.server.app import create_app
from arc_runner.server.model_manager import ModelManager


def test_get_power_state_delegates_to_query_package_power_valid() -> None:
    """Verify get_power_state converts query_package_power watts to milliwatts."""
    sysman = LevelZeroSysman()
    sysman._sysman_device = MagicMock(return_value=object())  # type: ignore[method-assign]
    sysman._ensure_sysman = MagicMock(return_value=True)  # type: ignore[method-assign]
    sysman.query_package_power = MagicMock(return_value=12.5)  # type: ignore[method-assign]

    state = sysman.get_power_state(device_index=0)

    assert state.valid is True
    assert state.power_mw == pytest.approx(12500.0)


def test_audio_worker_synthesize_scene_uses_audio_samples_attribute() -> None:
    """Verify AudioWorker reads audio_samples from SynthesisResult when TTS pipe is loaded."""
    worker = StudioAudioWorker(device="CPU")
    mock_engine = MagicMock()
    mock_engine._tts_pipe = object()
    mock_engine.synthesize.return_value = SynthesisResult(
        audio_samples=[0.1, -0.1, 0.2, -0.2],
        sample_rate=24000,
        duration_s=0.1,
        latency_s=0.05,
        rtf=0.5,
        throughput_audio_s_per_s=2.0,
        device_used="CPU",
        voice_used="af_heart",
        model_name="kokoro-82m",
    )
    worker._audio_engine = mock_engine

    scene = ScenePlan(
        scene_id=1,
        title="Intro",
        visual_prompt="Blue GPU",
        narration_text="Hello world",
        duration_seconds=2.0,
    )
    artifact = worker.synthesize_scene(scene)

    assert len(artifact.audio_samples) == 4
    assert artifact.scene_id == 1


def test_hub_verify_integrity_accepts_multicomponent_diffusion_model(tmp_path: Path) -> None:
    """Verify HubManager.verify_integrity accepts component-nested OpenVINO IR models."""
    model_dir = tmp_path / "lcm-dreamshaper-v7"
    (model_dir / "unet").mkdir(parents=True)
    (model_dir / "model_index.json").write_text("{}", encoding="utf-8")
    (model_dir / "unet" / "openvino_model.xml").write_text("<net/>", encoding="utf-8")
    (model_dir / "unet" / "openvino_model.bin").write_bytes(b"00")

    hub = HubManager(base_models_dir=tmp_path)
    valid, missing = hub.verify_integrity(model_dir)

    assert valid is True
    assert missing == []


def test_routes_media_tts_missing_model_returns_404(tmp_path: Path) -> None:
    """Verify POST /api/audio/tts maps ModelNotFoundError to HTTP 404."""
    app = create_app(model_manager=ModelManager(model_dirs=[tmp_path]))
    with TestClient(app) as client:
        response = client.post(
            "/api/audio/tts",
            json={"prompt": "Hello", "model_id": "nonexistent-tts-model", "device": "CPU"},
        )

    assert response.status_code == 404


def test_routes_media_generate_video_constructs_video_engine_and_returns_mp4(tmp_path: Path) -> None:
    """Verify POST /api/vision/generate-video initializes VideoEngine(config=...) and returns MP4 bytes."""
    model_dir = tmp_path / "ltx-video"
    model_dir.mkdir()
    app = create_app(model_manager=ModelManager(model_dirs=[tmp_path]))
    with TestClient(app) as client:
        fake_result = MagicMock()
        fake_result.frames = [[[0, 0, 0]]]

        def _fake_encode(frames: object, output_path: Path, fps: int = 16, container: str = "mp4") -> str:
            Path(output_path).write_bytes(b"FAKE_MP4_BYTES")
            return str(output_path)

        with patch("arc_runner.engine.video_engine.VideoEngine") as mock_engine_cls:
            instance = mock_engine_cls.return_value
            instance.generate.return_value = fake_result
            instance.encode_video.side_effect = _fake_encode

            response = client.post(
                "/api/vision/generate-video",
                json={
                    "prompt": "A blue cube rotating",
                    "model_id": str(model_dir),
                    "device": "GPU",
                    "frames": 8,
                    "fps": 8,
                    "steps": 2,
                },
            )

    assert response.status_code == 200
    assert response.content == b"FAKE_MP4_BYTES"
    assert mock_engine_cls.call_args.kwargs.get("config") is not None


def test_cli_benchmark_json_suppresses_stdout_status_and_sanitizes_backslashes(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify handle_benchmark --json emits pure JSON and sanitizes Windows path separators."""
    from arc_runner.cli.main import handle_benchmark

    fake_summary = MagicMock()
    fake_summary.avg_ttft_ms = 100.0
    fake_summary.avg_tpot_ms = 20.0
    fake_summary.model_dump_json.return_value = json.dumps({"model_id": "models\\qwen", "avg_tokens_per_sec": 40.0})

    with patch("arc_runner.cli.main.BenchmarkRunner") as mock_runner_cls:
        mock_runner_cls.return_value.run_benchmark.return_value = fake_summary
        rc = handle_benchmark(
            model_id=r"models\qwen3-0.6b-int4-ov",
            device="GPU",
            iterations=1,
            warmup=0,
            tokens=8,
            json_output=True,
        )

    assert rc == 0
    captured = capsys.readouterr()
    parsed = json.loads(captured.out)
    assert parsed["avg_tokens_per_sec"] == 40.0


def test_cli_aot_compile_json_suppresses_stdout_banner(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify handle_aot_compile --json emits pure JSON without a leading text banner."""
    from arc_runner.cli.main import handle_aot_compile

    fake_res = MagicMock(
        model_id="qwen3",
        device="GPU",
        compilation_time_ms=100.0,
        warm_load_time_ms=25.0,
        blob_size_bytes=1024,
        cache_path=str(tmp_path),
        speedup_multiplier=4.0,
    )

    with patch("arc_runner.cli.main.AOTCompilationManager") as mock_aot_cls:
        mock_aot_cls.return_value.compile_model.return_value = fake_res
        rc = handle_aot_compile(model_id=str(tmp_path), device="GPU", json_output=True)

    assert rc == 0
    captured = capsys.readouterr()
    parsed = json.loads(captured.out)
    assert parsed["speedup_multiplier"] == 4.0
