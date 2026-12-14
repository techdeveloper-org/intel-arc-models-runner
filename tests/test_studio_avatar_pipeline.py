"""Triad unit tests for the hardened Avatar Video Studio workflow.

Covers Stage 1 -> Stage 2 storyboard planning (/v1/studio/plan, /v1/studio/plan/scene),
edited-scene generation, ImageGenerationResult.image_bytes decoding, tiered LTX-Video
fallback to SDXL/SlideCompositor, -14 LUFS normalization, and -22 dB audio ducking.
Strictly adheres to Level 2.2 Docstrings-Only standards and Rule 41.
"""

from __future__ import annotations

import io
import math
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from arc_runner.orchestrator.audio_ducking import AmbientAudioDuckingEngine
from arc_runner.orchestrator.models import (
    ScenePlan,
    ShotType,
    TransitionType,
    VisualModality,
)
from arc_runner.orchestrator.visual_worker import StudioVisualWorker
from arc_runner.server.app import create_app

client = TestClient(create_app())


def _make_png_bytes(width: int = 64, height: int = 64) -> bytes:
    """Create a minimal RGB PNG byte buffer for ImageEngine mock responses."""
    img = Image.new("RGB", (width, height), color=(24, 120, 180))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


class TestStudioAvatarRoutes:
    """Verification suite for 3-stage Avatar Video Studio REST endpoints."""

    def test_plan_storyboard_injects_avatar_anchor_and_seed(self) -> None:
        """Verify POST /v1/studio/plan returns editable scenes with A-Roll anchor lock."""
        anchor = "Sharp tech creator in dark hoodie, cyan rim light"
        resp = client.post(
            "/v1/studio/plan",
            json={
                "prompt": "Explain Intel Arc NPU and GPU synergy",
                "avatar_anchor": anchor,
                "tone_language": "Hinglish / Conversational",
                "aspect_ratio": "16:9",
                "target_duration_sec": 15.0,
                "fixed_seed": 77,
            },
        )
        assert resp.status_code == 200
        data = resp.json()
        assert len(data["scenes"]) >= 2
        a_roll_scenes = [s for s in data["scenes"] if s["shot_type"] == ShotType.A_ROLL_AVATAR.value]
        assert len(a_roll_scenes) >= 1
        assert all(anchor in s["visual_prompt"] for s in a_roll_scenes)
        assert all(s["seed"] == 77 for s in a_roll_scenes)

    def test_plan_storyboard_rejects_empty_prompt(self) -> None:
        """Verify POST /v1/studio/plan returns 422 on whitespace-only prompt."""
        resp = client.post(
            "/v1/studio/plan",
            json={"prompt": "   ", "target_duration_sec": 15.0},
        )
        assert resp.status_code == 422

    def test_regenerate_single_scene_preserves_id_and_anchor(self) -> None:
        """Verify POST /v1/studio/plan/scene refreshes a single scene cleanly."""
        anchor = "Tech host in minimalist studio"
        resp = client.post(
            "/v1/studio/plan/scene",
            json={
                "prompt": "AI inference on Intel Arc",
                "avatar_anchor": anchor,
                "tone_language": "English / Conversational",
                "fixed_seed": 99,
                "scene": {
                    "scene_id": 2,
                    "title": "Old Title",
                    "narration_text": "Initial draft line.",
                    "visual_prompt": "Old visual",
                    "duration_seconds": 5.0,
                    "shot_type": "A-Roll Avatar",
                    "transition": "Hard Cut",
                },
            },
        )
        assert resp.status_code == 200
        updated = resp.json()
        assert updated["scene_id"] == 2
        assert anchor in updated["visual_prompt"]
        assert updated["seed"] == 99

    def test_generate_with_edited_scenes_override(self) -> None:
        """Verify POST /v1/studio/generate respects user-edited Stage 2 scenes."""
        edited_scenes = [
            {
                "scene_id": 1,
                "title": "Custom Hook",
                "narration_text": "Stop paying cloud GPU bills for local video.",
                "visual_prompt": "Presenter in dark studio",
                "duration_seconds": 2.0,
                "shot_type": "A-Roll Avatar",
                "transition": "Hard Cut",
                "subtitle_keywords": ["cloud", "local"],
            }
        ]
        resp = client.post(
            "/v1/studio/generate",
            json={
                "prompt": "Local AI video",
                "target_duration_sec": 2.0,
                "resolution": [128, 128],
                "fps": 8,
                "strategy": "SEQUENTIAL_EXCLUSIVE",
                "scenes": edited_scenes,
            },
        )
        assert resp.status_code == 200
        payload = resp.json()
        assert len(payload["script_scenes"]) == 1
        assert payload["script_scenes"][0]["title"] == "Custom Hook"


class TestVisualWorkerTieredFallback:
    """Verification suite for ImageBytes decoding and LTX-Video -> SDXL -> Slide fallback."""

    def test_image_bytes_decoding_and_ltx_fallback_to_sdxl(self) -> None:
        """Verify LTX-Video failure falls back to SDXL ImageEngine decoding image_bytes."""
        mock_video = MagicMock()
        mock_video.generate.side_effect = RuntimeError("LTX-Video OOM on Arc GPU")

        mock_image = MagicMock()
        mock_image.generate.return_value = SimpleNamespace(image_bytes=_make_png_bytes(64, 64))

        worker = StudioVisualWorker(image_engine=mock_image, video_engine=mock_video)
        scene = ScenePlan(
            scene_id=1,
            title="Fallback Test",
            narration_text="Testing tiered fallback.",
            visual_prompt="Studio host",
            duration_seconds=1.0,
            modality=VisualModality.ANIMATED_VIDEO,
            camera_motion="slow pan right",
            seed=42,
        )

        artifact = worker.render_scene(scene, resolution=(64, 64), fps=8, target_frames=8)
        assert mock_video.generate.called
        assert mock_image.generate.called
        assert artifact.frames is not None
        assert len(artifact.frames) == 8
        assert artifact.frames[0].shape == (64, 64, 3)

    def test_sdxl_failure_falls_back_to_slide_compositor(self) -> None:
        """Verify SlideCompositor renders valid frames when both LTX-Video and SDXL fail."""
        mock_video = MagicMock()
        mock_video.generate.side_effect = RuntimeError("Video error")
        mock_image = MagicMock()
        mock_image.generate.side_effect = RuntimeError("Image error")

        worker = StudioVisualWorker(image_engine=mock_image, video_engine=mock_video)
        scene = ScenePlan(
            scene_id=1,
            title="Slide Fallback",
            narration_text="Graceful fallback active.",
            visual_prompt="Clean slide",
            duration_seconds=1.0,
            modality=VisualModality.ANIMATED_VIDEO,
        )
        artifact = worker.render_scene(scene, resolution=(64, 64), fps=8, target_frames=8)
        assert artifact.frames is not None
        assert len(artifact.frames) == 8


class TestAudioMasteringAndDucking:
    """Verification suite for -14 LUFS normalization and -22 dB ducking."""

    def test_normalize_lufs_targets_minus_14_lufs(self) -> None:
        """Verify normalize_lufs scales quiet speech waveform to ~ -14 LUFS."""
        engine = AmbientAudioDuckingEngine(sample_rate=24000)
        t = np.linspace(0.0, 1.0, 24000, endpoint=False, dtype=np.float32)
        quiet_voice = 0.02 * np.sin(2.0 * np.pi * 220.0 * t)
        norm = engine.normalize_lufs(quiet_voice, target_lufs=-14.0)
        rms = float(np.sqrt(np.mean(np.square(norm))))
        measured_lufs = 20.0 * math.log10(rms) - 0.691
        assert abs(measured_lufs - (-14.0)) <= 1.0
        assert float(np.max(np.abs(norm))) <= 0.98

    def test_apply_ducking_respects_minus_22_db(self) -> None:
        """Verify explicit -22 dB ducking attenuates ambient bed during speech."""
        engine = AmbientAudioDuckingEngine(sample_rate=24000)
        voice = np.ones(12000, dtype=np.float32) * 0.3
        ambient = np.ones(12000, dtype=np.float32) * 0.5
        env = engine.compute_smoothed_gain_envelope(voice, duck_db=-22.0)
        expected_gain = 10.0 ** (-22.0 / 20.0)
        assert float(env[-1]) <= expected_gain + 0.01
        mixed = engine.apply_ducking(voice, ambient, duck_db=-22.0)
        assert len(mixed) == 12000


class TestStudioMemoryUnload:
    """Verification suite for POST /api/models/unload endpoint."""

    def test_unload_models_endpoint_returns_ok(self) -> None:
        """Verify POST /api/models/unload cleanly unloads cached engines."""
        resp = client.post("/api/models/unload")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "ok"
        assert isinstance(data["unloaded_count"], int)
