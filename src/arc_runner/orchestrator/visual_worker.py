"""Visual Synthesis Worker for Arc MultiModal Studio.

Renders educational visual slides and animated video clips using OpenVINO GenAI
diffusion (SDXL) and DiT (LTX-Video) pipelines on Intel Arc GPUs with USM zero-copy handoffs.
Strictly adheres to Level 2.2 Docstrings-Only standards and Proofs M1 and M2.
"""

from __future__ import annotations

import gc
import io
import os
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from arc_runner.core.exceptions import ArcRunnerError
from arc_runner.core.logging import get_logger
from arc_runner.core.model_paths import ModelPathProvider
from arc_runner.engine.image_engine import ImageEngine, ImageEngineConfig, ImageGenerationRequest
from arc_runner.engine.video_engine import VideoEngine, VideoEngineConfig, VideoGenerationRequest
from arc_runner.orchestrator.models import SceneArtifact, ScenePlan, VisualModality
from arc_runner.orchestrator.slide_compositor import EducationalSlideCompositor
from arc_runner.orchestrator.usm_bridge import USMZeroCopyBridge
from arc_runner.server.model_manager import ModelManager

logger = get_logger("orchestrator.visual_worker")


class VisualWorkerExecutionError(ArcRunnerError):
    """Raised when visual generation fails in the visual worker."""


class StudioVisualWorker:
    """Specialized worker rendering visual assets (slides and video clips) for production scenes."""

    def __init__(
        self,
        image_engine: ImageEngine | None = None,
        video_engine: VideoEngine | None = None,
        model_manager: ModelManager | None = None,
        device: str = "GPU",
    ) -> None:
        """Initialize StudioVisualWorker with optional engines or model manager.

        Args:
            image_engine: Optional loaded ImageEngine instance for static slides.
            video_engine: Optional loaded VideoEngine instance for animated video.
            model_manager: Optional ModelManager instance to resolve models.
            device: Target silicon accelerator device identifier ('GPU', 'CPU').
        """
        self._image_engine = image_engine
        self._video_engine = video_engine
        self._model_manager = model_manager
        self._device = device
        self._compositor = EducationalSlideCompositor()

    def render_scene(
        self,
        scene: ScenePlan,
        resolution: tuple[int, int] = (512, 512),
        fps: int = 16,
        usm_bridge: USMZeroCopyBridge | None = None,
        target_frames: int | None = None,
        base_background: np.ndarray | None = None,
        enable_subtitles: bool = True,
    ) -> SceneArtifact:
        """Render visual frames for a single scene with tiered hardware fallback.

        Attempts LTX-Video when ANIMATED_VIDEO is requested, falls back to SDXL/LCM
        ImageEngine with Ken Burns motion on failure/OOM, and finally falls back to
        EducationalSlideCompositor so pipeline execution never crashes.

        Args:
            scene: ScenePlan specifying visual prompt, duration, and modality.
            resolution: Raster frame resolution as (width, height) tuple.
            fps: Output target playback framerate.
            usm_bridge: Optional USMZeroCopyBridge for zero-copy memory wrapping.
            target_frames: Optional explicit frame count derived from physical audio duration.
            base_background: Optional pre-rendered AI diffusion base image.
            enable_subtitles: Whether to burn karaoke subtitles onto rendered frames.

        Returns:
            SceneArtifact containing rendered video frames, duration, and telemetry.

        Raises:
            VisualWorkerExecutionError: When image or video generation fails.
        """
        t_start = time.perf_counter()
        actual_target_frames = (
            max(1, target_frames)
            if target_frames is not None
            else max(1, round(scene.duration_seconds * fps))
        )
        logger.info(
            f"Rendering Scene {scene.scene_id} visual ({scene.modality.value}, {actual_target_frames} frames) on {self._device}"
        )

        width, height = resolution

        if scene.modality == VisualModality.ANIMATED_VIDEO:
            self._ensure_local_video_engine()
        self._ensure_local_image_engine()

        if scene.modality == VisualModality.ANIMATED_VIDEO and self._video_engine is not None:
            frames = self._render_animated_video(
                scene,
                width,
                height,
                actual_target_frames,
                fps,
                enable_subtitles=enable_subtitles,
            )
        elif self._image_engine is not None:
            frames = self._render_slide_with_camera_motion(
                scene,
                width,
                height,
                actual_target_frames,
                fps,
                enable_subtitles=enable_subtitles,
            )
        elif base_background is not None:
            frames = self._compositor.render_scene_frames(
                scene=scene,
                width=width,
                height=height,
                num_frames=actual_target_frames,
                fps=fps,
                base_background=base_background,
                enable_subtitles=enable_subtitles,
            )
        else:
            frames = self._render_synthetic_frames(
                scene,
                width,
                height,
                actual_target_frames,
                fps,
                enable_subtitles=enable_subtitles,
            )

        if usm_bridge is not None:
            shared_frames, _ = usm_bridge.transfer_frames_to_muxer(frames)
        else:
            shared_frames = frames

        video_duration_sec = float(len(shared_frames)) / float(fps)
        t_elapsed = time.perf_counter() - t_start
        logger.info(f"Scene {scene.scene_id} rendered {len(shared_frames)} frames in {t_elapsed:.2f}s")

        return SceneArtifact(
            scene_id=scene.scene_id,
            frames=shared_frames,
            video_duration_sec=video_duration_sec,
            fps=fps,
        )

    def render_all_scenes(
        self,
        scenes: list[ScenePlan],
        resolution: tuple[int, int] = (512, 512),
        fps: int = 16,
        usm_bridge: USMZeroCopyBridge | None = None,
        target_frames_per_scene: list[int] | None = None,
        enable_subtitles: bool = True,
    ) -> list[SceneArtifact]:
        """Render visuals sequentially for all planned production scenes.

        Args:
            scenes: List of ScenePlan items.
            resolution: Target raster resolution (width, height).
            fps: Playback framerate.
            usm_bridge: Optional USMZeroCopyBridge.
            target_frames_per_scene: Optional list of explicit frame counts matching scenes.
            enable_subtitles: Whether to burn karaoke subtitles onto rendered frames.

        Returns:
            List of SceneArtifact items containing rendered frame sequences.
        """
        artifacts: list[SceneArtifact] = []
        for idx, scene in enumerate(scenes):
            t_frames = (
                target_frames_per_scene[idx]
                if target_frames_per_scene is not None and idx < len(target_frames_per_scene)
                else None
            )
            artifacts.append(
                self.render_scene(
                    scene,
                    resolution=resolution,
                    fps=fps,
                    usm_bridge=usm_bridge,
                    target_frames=t_frames,
                    enable_subtitles=enable_subtitles,
                )
            )
        return artifacts

    def release_engines(self) -> None:
        """Unload heavy diffusion/DiT visual engines and reclaim host/VRAM memory."""
        for attr in ("_video_engine", "_image_engine"):
            eng = getattr(self, attr, None)
            if eng is not None and hasattr(eng, "unload"):
                try:
                    eng.unload()
                except Exception as exc:  # noqa: BLE001
                    logger.debug(f"Visual engine unload skipped ({attr}): {exc}")
        gc.collect()

    def _render_animated_video(
        self,
        scene: ScenePlan,
        width: int,
        height: int,
        num_frames: int,
        fps: int,
        enable_subtitles: bool = True,
    ) -> list[np.ndarray]:
        """Synthesize video sequence using OpenVINO GenAI Text2Video with tiered fallback.

        Args:
            scene: Scene plan.
            width: Frame width.
            height: Frame height.
            num_frames: Frame count.
            fps: Framerate.
            enable_subtitles: Whether to burn karaoke subtitles onto video frames.

        Returns:
            List of uint8 RGB frame numpy arrays.
        """
        try:
            req = VideoGenerationRequest(
                prompt=scene.visual_prompt,
                num_frames=min(num_frames, 64),
                fps=fps,
                width=width,
                height=height,
                num_inference_steps=20,
                rng_seed=scene.seed,
            )
            res = self._video_engine.generate(req)
            frames = res.frames
            if len(frames) < num_frames and len(frames) > 0:
                reps = int(np.ceil(num_frames / len(frames)))
                frames = (frames * reps)[:num_frames]
            if enable_subtitles and frames:
                frames = self._compositor.burn_subtitles_on_frames(frames, scene)
            return frames
        except Exception as exc:  # noqa: BLE001
            if self._image_engine is not None:
                logger.warning(
                    f"LTX-Video failed ({exc}); falling back to SDXL/LCM ImageEngine + Ken Burns motion."
                )
                return self._render_slide_with_camera_motion(
                    scene,
                    width,
                    height,
                    num_frames,
                    fps,
                    enable_subtitles=enable_subtitles,
                )
            logger.warning(f"LTX-Video failed ({exc}); falling back to SlideCompositor.")
            return self._render_synthetic_frames(
                scene,
                width,
                height,
                num_frames,
                fps,
                enable_subtitles=enable_subtitles,
            )

    def _ensure_local_image_engine(self) -> None:
        """Auto-discover and load a local OpenVINO ImageEngine (LCM/SDXL-Turbo) when available."""
        if self._image_engine is not None or os.environ.get("PYTEST_CURRENT_TEST"):
            return

        candidate_names = ("lcm-dreamshaper-v7", "lcm", "sdxl-turbo", "sd-turbo", "sdxl")
        search_roots = list(getattr(self._model_manager, "model_dirs", []) or [])
        unified = ModelPathProvider.ensure_models_dir()
        if unified not in search_roots:
            search_roots.insert(0, unified)

        for root in search_roots:
            for name in candidate_names:
                cand = Path(root) / name
                if cand.is_dir() and (any(cand.rglob("*.xml")) or (cand / "model_index.json").exists()):
                    try:
                        cfg = ImageEngineConfig(device=self._device, default_steps=6)
                        eng = ImageEngine(config=cfg)
                        eng.load_model(cand, device=self._device)
                        self._image_engine = eng
                        logger.info(f"Auto-loaded local ImageEngine '{name}' on {self._device}")
                        return
                    except Exception as exc:  # noqa: BLE001
                        logger.warning(f"Failed auto-loading ImageEngine '{cand}' on {self._device}: {exc}")

    def _ensure_local_video_engine(self) -> None:
        """Auto-discover and load a local OpenVINO VideoEngine (LTX-Video) when weights exist."""
        if self._video_engine is not None or os.environ.get("PYTEST_CURRENT_TEST"):
            return

        candidate_names = ("ltx-video", "ltx-video-int8")
        search_roots = list(getattr(self._model_manager, "model_dirs", []) or [])
        unified = ModelPathProvider.ensure_models_dir()
        if unified not in search_roots:
            search_roots.insert(0, unified)

        for root in search_roots:
            for name in candidate_names:
                cand = Path(root) / name
                if cand.is_dir() and any(cand.rglob("*.xml")):
                    try:
                        cfg = VideoEngineConfig(device=self._device)
                        eng = VideoEngine(config=cfg)
                        eng.load_model(cand, device=self._device)
                        self._video_engine = eng
                        logger.info(f"Auto-loaded local VideoEngine '{name}' on {self._device}")
                        return
                    except Exception as exc:  # noqa: BLE001
                        logger.warning(f"Failed auto-loading VideoEngine '{cand}' on {self._device}: {exc}")

    def _render_slide_with_camera_motion(
        self,
        scene: ScenePlan,
        width: int,
        height: int,
        num_frames: int,
        fps: int = 16,
        enable_subtitles: bool = True,
    ) -> list[np.ndarray]:
        """Synthesize static image using ImageEngine and interpolate Ken Burns camera motion.

        Args:
            scene: Scene plan.
            width: Frame width.
            height: Frame height.
            num_frames: Frame count.
            fps: Playback framerate.
            enable_subtitles: Whether to burn karaoke subtitles onto frames.

        Returns:
            List of uint8 RGB frame numpy arrays.
        """
        try:
            is_lcm = (
                self._image_engine.model_path is not None
                and "lcm" in str(self._image_engine.model_path).lower()
            )
            req = ImageGenerationRequest(
                prompt=scene.visual_prompt,
                width=width,
                height=height,
                num_inference_steps=6 if is_lcm else 20,
                guidance_scale=1.5 if is_lcm else 7.5,
                rng_seed=scene.seed,
            )
            res = self._image_engine.generate(req)
            base_image = self._extract_image_array(res)
            motion_frames = self._interpolate_slide_frames(
                base_image,
                num_frames,
                motion=scene.camera_motion or "slow push in",
            )
            if enable_subtitles:
                return self._compositor.burn_subtitles_on_frames(motion_frames, scene)
            return motion_frames
        except Exception as exc:  # noqa: BLE001
            logger.warning(f"Image engine failed ({exc}), falling back to synthetic frames.")
            return self._render_synthetic_frames(
                scene,
                width,
                height,
                num_frames,
                fps,
                enable_subtitles=enable_subtitles,
            )

    @staticmethod
    def _extract_image_array(result: object) -> np.ndarray:
        """Decode an ImageGenerationResult payload into a uint8 RGB numpy array.

        Supports both production ImageGenerationResult.image_bytes (PNG/JPEG bytes) and
        legacy/mocked .images sequences.

        Args:
            result: ImageGenerationResult or compatible mock object.

        Returns:
            RGB uint8 numpy array of shape (H, W, 3).

        Raises:
            VisualWorkerExecutionError: When neither image_bytes nor images is populated.
        """
        image_bytes = getattr(result, "image_bytes", None)
        if image_bytes:
            with Image.open(io.BytesIO(image_bytes)) as img:
                return np.array(img.convert("RGB"), dtype=np.uint8)

        images = getattr(result, "images", None)
        if images:
            first = images[0]
            return first if isinstance(first, np.ndarray) else np.array(first.convert("RGB"), dtype=np.uint8)

        raise VisualWorkerExecutionError("ImageEngine returned neither image_bytes nor images.")

    def _interpolate_slide_frames(
        self,
        base_image: np.ndarray,
        num_frames: int,
        motion: str = "slow pan",
    ) -> list[np.ndarray]:
        """Interpolate smooth Ken Burns zoom/pan motion across frames from a single base image.

        Args:
            base_image: Source uint8 RGB numpy array of shape (H, W, 3).
            num_frames: Output frame count.
            motion: Motion descriptor ('slow pan', 'zoom in', 'static').

        Returns:
            List of interpolated uint8 RGB frame arrays.
        """
        frames: list[np.ndarray] = []
        h, w = base_image.shape[:2]
        motion_lower = motion.lower()

        for i in range(num_frames):
            alpha = float(i) / max(1.0, float(num_frames - 1))
            if "zoom" in motion_lower or "push" in motion_lower:
                scale = 1.0 + 0.06 * alpha
                matrix = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), 0.0, scale)
                frame = cv2.warpAffine(base_image, matrix, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
            elif "pan" in motion_lower or "drift" in motion_lower:
                direction = -1.0 if "left" in motion_lower else 1.0
                matrix = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), 0.0, 1.05)
                matrix[0, 2] += direction * 12.0 * (alpha - 0.5)
                frame = cv2.warpAffine(base_image, matrix, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
            else:
                frame = base_image.copy()

            frames.append(frame.astype(np.uint8))

        return frames

    def _render_synthetic_frames(
        self,
        scene: ScenePlan,
        width: int,
        height: int,
        num_frames: int,
        fps: int = 16,
        enable_subtitles: bool = True,
    ) -> list[np.ndarray]:
        """Generate broadcast-grade educational presentation slide frames.

        Args:
            scene: Target scene plan.
            width: Frame width.
            height: Frame height.
            num_frames: Output frame count.
            fps: Playback framerate.
            enable_subtitles: Whether to burn karaoke subtitles onto frames.

        Returns:
            List of generated RGB frame numpy arrays.
        """
        return self._compositor.render_scene_frames(
            scene=scene,
            width=width,
            height=height,
            num_frames=num_frames,
            fps=fps,
            enable_subtitles=enable_subtitles,
        )
