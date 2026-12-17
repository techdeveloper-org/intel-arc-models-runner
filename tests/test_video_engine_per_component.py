"""Tests for per-component video devices, compile cache and video model resolution (#103).

The studio's video pane asked for model 'ltx-video' while only 'ltx-video-int8' was installed, and
the engine's per-component device fields were accepted by VideoEngineConfig and never used.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest import mock
from unittest.mock import MagicMock
import json

from fastapi.testclient import TestClient
import pytest

from arc_runner.engine.video_engine import VideoEngine, VideoEngineConfig
from arc_runner.server.app import create_app
from arc_runner.server.model_manager import ModelManager


class RecordingPipeline:
    """Fake Text2VideoPipeline that records constructor and compile calls."""

    instances: list["RecordingPipeline"] = []
    fail_devices: tuple[str, ...] = ()

    def __init__(self, models_path: Any, device: str | None = None, **kwargs: Any) -> None:
        """Record one pipeline construction.

        Args:
            models_path: Model directory passed by the engine.
            device: Device passed to the constructor, or None when compile() is used instead.
            **kwargs: Extra constructor properties.
        """
        self.models_path = str(models_path)
        self.init_device = device
        self.init_kwargs = kwargs
        self.compile_calls: list[tuple[tuple[str, ...], dict[str, Any]]] = []
        RecordingPipeline.instances.append(self)

    def compile(self, *args: Any, **kwargs: Any) -> None:
        """Record one compile call and raise for configured failing devices.

        Args:
            *args: Device strings in text encoder, denoise, VAE order.
            **kwargs: Compile properties such as CACHE_DIR.
        """
        self.compile_calls.append((args, kwargs))
        for device in args:
            if device in RecordingPipeline.fail_devices:
                raise RuntimeError("Level Zero GPU initialization error: ZeResult 0x78000001")


def _reset_fake() -> None:
    """Clear the recorded pipeline instances and failing devices."""
    RecordingPipeline.instances = []
    RecordingPipeline.fail_devices = ()


def test_load_model_per_component_devices_compile_each_part_on_its_device(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify per-component devices reach Text2VideoPipeline.compile in component order."""
    _reset_fake()
    model_dir = tmp_path / "ltx-video-int8"
    model_dir.mkdir()
    monkeypatch.setenv("ARC_CACHE_DIR", str(tmp_path / "cache"))
    config = VideoEngineConfig(
        device="GPU",
        text_encode_device="CPU",
        transformer_device="GPU",
        vae_device="GPU",
    )

    with mock.patch("openvino_genai.Text2VideoPipeline", RecordingPipeline):
        engine = VideoEngine(config=config)
        engine.load_model(model_dir, device="GPU")

    pipeline = RecordingPipeline.instances[-1]
    assert pipeline.init_device is None
    assert len(pipeline.compile_calls) == 1
    args, _kwargs = pipeline.compile_calls[0]
    assert args == ("CPU", "GPU", "GPU")
    assert engine.component_devices == {"text_encoder": "CPU", "transformer": "GPU", "vae": "GPU"}
    assert engine.active_device == "CPU+GPU+GPU"


def test_load_model_uniform_devices_keep_single_device_constructor(tmp_path: Path) -> None:
    """Verify a uniform device still uses the two-argument constructor without a compile call."""
    _reset_fake()
    model_dir = tmp_path / "ltx-video-int8"
    model_dir.mkdir()

    with mock.patch("openvino_genai.Text2VideoPipeline", RecordingPipeline):
        engine = VideoEngine()
        engine.load_model(model_dir, device="GPU")

    pipeline = RecordingPipeline.instances[-1]
    assert pipeline.init_device == "GPU"
    assert pipeline.compile_calls == []
    assert engine.active_device == "GPU"
    assert engine.component_devices == {"text_encoder": "GPU", "transformer": "GPU", "vae": "GPU"}


def test_load_model_per_component_compile_uses_device_keyed_cache(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify the per-component compile receives a writable CACHE_DIR keyed by the device mix."""
    _reset_fake()
    model_dir = tmp_path / "ltx-video-int8"
    model_dir.mkdir()
    cache_root = tmp_path / "cache"
    monkeypatch.setenv("ARC_CACHE_DIR", str(cache_root))
    config = VideoEngineConfig(device="GPU", text_encode_device="CPU")

    with mock.patch("openvino_genai.Text2VideoPipeline", RecordingPipeline):
        engine = VideoEngine(config=config)
        engine.load_model(model_dir, device="GPU")

    _args, kwargs = RecordingPipeline.instances[-1].compile_calls[0]
    cache_dir = Path(kwargs["CACHE_DIR"])
    assert cache_dir.is_dir()
    assert cache_root.resolve() in cache_dir.resolve().parents or cache_root.resolve() == cache_dir.resolve()
    assert cache_dir.name == engine.cache_key


def test_load_model_falls_back_all_components_to_cpu_when_gpu_compile_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify a failing GPU component retries every component on CPU and reports CPU devices."""
    _reset_fake()
    RecordingPipeline.fail_devices = ("GPU",)
    model_dir = tmp_path / "ltx-video-int8"
    model_dir.mkdir()
    monkeypatch.setenv("ARC_CACHE_DIR", str(tmp_path / "cache"))
    config = VideoEngineConfig(
        device="GPU",
        text_encode_device="CPU",
        transformer_device="GPU",
        vae_device="GPU",
    )

    with mock.patch("openvino_genai.Text2VideoPipeline", RecordingPipeline):
        engine = VideoEngine(config=config)
        engine.load_model(model_dir, device="GPU")

    first, fallback = RecordingPipeline.instances[-2], RecordingPipeline.instances[-1]
    assert [call[0] for call in first.compile_calls] == [("CPU", "GPU", "GPU")]
    assert fallback.init_device == "CPU"
    assert fallback.compile_calls == []
    assert engine.active_device == "CPU"
    assert engine.component_devices == {"text_encoder": "CPU", "transformer": "CPU", "vae": "CPU"}


def test_load_model_rejects_unknown_component_device(tmp_path: Path) -> None:
    """Verify an unsupported per-component device raises ValueError before any compile."""
    _reset_fake()
    model_dir = tmp_path / "ltx-video-int8"
    model_dir.mkdir()
    config = VideoEngineConfig(device="GPU", text_encode_device="XPU")

    with mock.patch("openvino_genai.Text2VideoPipeline", RecordingPipeline):
        engine = VideoEngine(config=config)
        with pytest.raises(ValueError):
            engine.load_model(model_dir, device="GPU")


def test_generate_video_route_uses_installed_int8_folder_when_default_is_empty(tmp_path: Path) -> None:
    """Verify the route resolves the default video model to an installed LTX folder with weights."""
    (tmp_path / "ltx-video").mkdir()
    int8 = tmp_path / "ltx-video-int8"
    int8.mkdir()
    (int8 / "model_index.json").write_text(json.dumps({"video": "int8"}), encoding="utf-8")
    app = create_app(model_manager=ModelManager(model_dirs=[tmp_path]))

    with TestClient(app) as client:
        fake_result = MagicMock()
        fake_result.frames = [[[0, 0, 0]]]

        def _fake_encode(frames: object, output_path: Path, fps: int = 16, container: str = "mp4") -> str:
            Path(output_path).write_bytes(b"FAKE_MP4_BYTES")
            return str(output_path)

        with mock.patch("arc_runner.engine.video_engine.VideoEngine") as mock_engine_cls:
            instance = mock_engine_cls.return_value
            instance.generate.return_value = fake_result
            instance.encode_video.side_effect = _fake_encode
            response = client.post(
                "/api/vision/generate-video",
                json={"prompt": "A blue cube rotating", "frames": 8, "fps": 8, "steps": 2},
            )

    assert response.status_code == 200
    load_args = mock_engine_cls.return_value.load_model.call_args
    assert Path(load_args.args[0]).resolve() == int8.resolve()


def test_generate_video_route_keeps_requested_model_when_no_ltx_weights_exist(tmp_path: Path) -> None:
    """Verify the route reports the requested folder when no LTX candidate has weights."""
    empty = tmp_path / "ltx-video"
    empty.mkdir()
    app = create_app(model_manager=ModelManager(model_dirs=[tmp_path]))

    with TestClient(app) as client:
        fake_result = MagicMock()
        fake_result.frames = [[[0, 0, 0]]]

        def _fake_encode(frames: object, output_path: Path, fps: int = 16, container: str = "mp4") -> str:
            Path(output_path).write_bytes(b"FAKE_MP4_BYTES")
            return str(output_path)

        with mock.patch("arc_runner.engine.video_engine.VideoEngine") as mock_engine_cls:
            instance = mock_engine_cls.return_value
            instance.generate.return_value = fake_result
            instance.encode_video.side_effect = _fake_encode
            response = client.post(
                "/api/vision/generate-video",
                json={"prompt": "A blue cube rotating", "frames": 8, "fps": 8, "steps": 2},
            )

    assert response.status_code == 200
    load_args = mock_engine_cls.return_value.load_model.call_args
    assert Path(load_args.args[0]).resolve() == empty.resolve()


def test_generate_video_route_passes_component_devices_to_the_engine(tmp_path: Path) -> None:
    """Verify the route forwards per-component device fields into VideoEngineConfig."""
    model_dir = tmp_path / "ltx-video-int8"
    model_dir.mkdir()
    (model_dir / "model_index.json").write_text("{}", encoding="utf-8")
    app = create_app(model_manager=ModelManager(model_dirs=[tmp_path]))

    with TestClient(app) as client:
        fake_result = MagicMock()
        fake_result.frames = [[[0, 0, 0]]]

        def _fake_encode(frames: object, output_path: Path, fps: int = 16, container: str = "mp4") -> str:
            Path(output_path).write_bytes(b"FAKE_MP4_BYTES")
            return str(output_path)

        with mock.patch("arc_runner.engine.video_engine.VideoEngine") as mock_engine_cls:
            instance = mock_engine_cls.return_value
            instance.generate.return_value = fake_result
            instance.encode_video.side_effect = _fake_encode
            response = client.post(
                "/api/vision/generate-video",
                json={
                    "prompt": "A blue cube rotating",
                    "frames": 8,
                    "fps": 8,
                    "steps": 2,
                    "device": "GPU",
                    "text_encode_device": "CPU",
                    "transformer_device": "GPU",
                    "vae_device": "GPU",
                },
            )

    assert response.status_code == 200
    config = mock_engine_cls.call_args.kwargs["config"]
    assert config.text_encode_device == "CPU"
    assert config.transformer_device == "GPU"
    assert config.vae_device == "GPU"


def test_generate_video_route_rejects_unknown_component_device(tmp_path: Path) -> None:
    """Verify an unsupported component device is refused with 422 before the engine runs."""
    model_dir = tmp_path / "ltx-video-int8"
    model_dir.mkdir()
    (model_dir / "model_index.json").write_text("{}", encoding="utf-8")
    app = create_app(model_manager=ModelManager(model_dirs=[tmp_path]))

    with TestClient(app) as client:
        response = client.post(
            "/api/vision/generate-video",
            json={"prompt": "A blue cube rotating", "frames": 8, "fps": 8, "steps": 2, "text_encode_device": "XPU"},
        )

    assert response.status_code == 422


def _post_video(client: TestClient, body: dict, mock_engine_cls: Any) -> Any:
    """Post one video request through an already patched VideoEngine class."""
    fake_result = MagicMock()
    fake_result.frames = [[[0, 0, 0]]]

    def _fake_encode(frames: object, output_path: Path, fps: int = 16, container: str = "mp4") -> str:
        Path(output_path).write_bytes(b"FAKE_MP4_BYTES")
        return str(output_path)

    instance = mock_engine_cls.return_value
    instance.generate.return_value = fake_result
    instance.encode_video.side_effect = _fake_encode
    return client.post("/api/vision/generate-video", json=body)


def test_generate_video_route_uses_the_model_card_defaults(tmp_path: Path) -> None:
    """Verify the route defaults match the LTX-Video card: 25 frames, 25 fps, 20 steps, guidance 3.0, negative prompt."""
    model_dir = tmp_path / "ltx-video-int8"
    model_dir.mkdir()
    (model_dir / "model_index.json").write_text("{}", encoding="utf-8")
    app = create_app(model_manager=ModelManager(model_dirs=[tmp_path]))

    with mock.patch("arc_runner.engine.video_engine.VideoEngine") as mock_engine_cls, TestClient(app) as client:
        response = _post_video(client, {"prompt": "A calm sea at sunrise"}, mock_engine_cls)

    assert response.status_code == 200
    request = mock_engine_cls.return_value.generate.call_args.args[0]
    assert request.num_frames == 25
    assert request.fps == 25
    assert request.num_inference_steps == 20
    assert request.guidance_scale == 3.0
    assert request.negative_prompt == "worst quality, inconsistent motion, blurry, jittery, distorted"


def test_generate_video_route_keeps_an_explicit_negative_prompt(tmp_path: Path) -> None:
    """Verify an explicit negative prompt replaces the LTX default."""
    model_dir = tmp_path / "ltx-video-int8"
    model_dir.mkdir()
    (model_dir / "model_index.json").write_text("{}", encoding="utf-8")
    app = create_app(model_manager=ModelManager(model_dirs=[tmp_path]))

    with mock.patch("arc_runner.engine.video_engine.VideoEngine") as mock_engine_cls, TestClient(app) as client:
        response = _post_video(
            client, {"prompt": "A calm sea at sunrise", "negative_prompt": "watermark"}, mock_engine_cls
        )

    assert response.status_code == 200
    request = mock_engine_cls.return_value.generate.call_args.args[0]
    assert request.negative_prompt == "watermark"


def test_generate_video_route_reuses_one_engine_across_requests(tmp_path: Path) -> None:
    """Verify a second identical request reuses the loaded engine instead of reloading the model."""
    model_dir = tmp_path / "ltx-video-int8"
    model_dir.mkdir()
    (model_dir / "model_index.json").write_text("{}", encoding="utf-8")
    app = create_app(model_manager=ModelManager(model_dirs=[tmp_path]))

    with mock.patch("arc_runner.engine.video_engine.VideoEngine") as mock_engine_cls, TestClient(app) as client:
        first = _post_video(client, {"prompt": "A calm sea at sunrise"}, mock_engine_cls)
        second = _post_video(client, {"prompt": "A calm sea at sunset"}, mock_engine_cls)

    assert first.status_code == 200
    assert second.status_code == 200
    assert mock_engine_cls.call_count == 1
    assert mock_engine_cls.return_value.load_model.call_count == 1


def test_generate_video_route_builds_a_new_engine_when_the_devices_differ(tmp_path: Path) -> None:
    """Verify a different component device mix gets its own engine instead of reusing the GPU one."""
    model_dir = tmp_path / "ltx-video-int8"
    model_dir.mkdir()
    (model_dir / "model_index.json").write_text("{}", encoding="utf-8")
    app = create_app(model_manager=ModelManager(model_dirs=[tmp_path]))

    with mock.patch("arc_runner.engine.video_engine.VideoEngine") as mock_engine_cls, TestClient(app) as client:
        first = _post_video(client, {"prompt": "A calm sea at sunrise", "text_encode_device": "CPU"}, mock_engine_cls)
        second = _post_video(
            client,
            {"prompt": "A calm sea at sunrise", "text_encode_device": "CPU", "vae_device": "CPU"},
            mock_engine_cls,
        )

    assert first.status_code == 200
    assert second.status_code == 200
    assert mock_engine_cls.call_count == 2
    assert mock_engine_cls.return_value.load_model.call_count == 2
