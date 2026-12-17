"""Asynchronous Media and Modality API endpoints for Arc Runner.

Provides REST and streaming interfaces for Speech-to-Text (Whisper),
Text-to-Speech (Kokoro), Text-to-Image (Stable Diffusion / GenAI),
and Text-to-Video (LTX-Video / GenAI).
"""

from __future__ import annotations

import base64
import io
from pathlib import Path
import tempfile
import time
from typing import Any, Literal, Optional

from fastapi import APIRouter, HTTPException, Request, Response
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from arc_runner.core.exceptions import EngineUnavailableError, ModelNotFoundError
from arc_runner.core.logging import get_logger
from arc_runner.server.errors import hidden_error
from arc_runner.server.worker import get_worker

logger = get_logger(__name__)

router = APIRouter(prefix="/api", tags=["Media Modalities"])

VIDEO_MODEL_CANDIDATES = ("ltx-video", "ltx-video-int8")


def _resolve_video_model_dir(model_mgr: Any, model_id: str) -> Path:
    """Resolve the LTX-Video directory, falling back to an installed candidate that has weights.

    The studio asks for the default 'ltx-video', but the installed weights can live in any of the
    LTX candidate folders (for example 'ltx-video-int8'). A folder without ``model_index.json``
    cannot load, so the first candidate folder that has one is used instead. When no candidate has
    weights the requested folder is returned unchanged so the load error names it.

    Args:
        model_mgr: Server ModelManager resolving model ids to directories.
        model_id: Requested model id or filesystem path.

    Returns:
        Path: Directory holding the video model to load.
    """
    try:
        resolved = model_mgr.resolve_model_path(model_id) if hasattr(model_mgr, "resolve_model_path") else Path(model_id)
    except Exception:
        resolved = Path(model_id).resolve()
    if (resolved / "model_index.json").is_file():
        return resolved
    for name in VIDEO_MODEL_CANDIDATES:
        try:
            candidate = model_mgr.resolve_model_path(name)
        except Exception:
            continue
        if candidate != resolved and (candidate / "model_index.json").is_file():
            logger.info(
                "Video model fallback: requested folder has no model_index.json",
                extra={"requested": str(resolved), "resolved": str(candidate), "candidate": name},
            )
            return candidate
    return resolved


class TranscribeRequest(BaseModel):
    """Payload for speech-to-text audio transcription."""

    audio_path: Optional[str] = None
    audio_base64: Optional[str] = None
    model_id: str = "whisper-base"
    device: str = "GPU"
    language: Optional[str] = None


class TTSRequest(BaseModel):
    """Payload for text-to-speech voice synthesis."""

    prompt: str = Field(..., min_length=1)
    model_id: str = "kokoro-82m"
    voice: str = "af_heart"
    speed: float = Field(1.0, ge=0.5, le=2.0)
    device: str = "GPU"


class GenerateImageRequest(BaseModel):
    """Payload for text-to-image synthesis."""

    prompt: str = Field(..., min_length=1)
    negative_prompt: Optional[str] = None
    model_id: str = "sd-1.5"
    device: str = "GPU"
    steps: int = Field(20, ge=1, le=100)
    guidance_scale: float = Field(7.5, ge=1.0, le=20.0)
    width: int = Field(512, ge=64, le=2048)
    height: int = Field(512, ge=64, le=2048)
    seed: Optional[int] = None


VIDEO_NEGATIVE_PROMPT = "worst quality, inconsistent motion, blurry, jittery, distorted"


class GenerateVideoRequest(BaseModel):
    """Payload for text-to-video motion synthesis.

    The text encoder (T5 for LTX-Video) does not fit on a 15 GB shared-memory Arc iGPU, so a
    request can put it on the CPU while the transformer and the VAE run on the GPU. A component
    field left unset uses ``device``.

    The defaults follow the LTX-Video model card: 25 frames (the frame count must be 8n+1, 25 is
    one second at 25 fps), 20 denoising steps, guidance 3.0 and the card's negative prompt when
    the request sends none.
    """

    prompt: str = Field(..., min_length=1)
    negative_prompt: Optional[str] = None
    model_id: str = "ltx-video"
    device: str = "GPU"
    text_encode_device: Optional[Literal["GPU", "CPU"]] = None
    transformer_device: Optional[Literal["GPU", "CPU"]] = None
    vae_device: Optional[Literal["GPU", "CPU"]] = None
    frames: int = Field(25, ge=8, le=128)
    fps: int = Field(25, ge=8, le=60)
    steps: int = Field(20, ge=1, le=100)
    guidance_scale: float = Field(3.0, ge=1.0, le=20.0)
    width: int = Field(512, ge=64, le=1024)
    height: int = Field(512, ge=64, le=1024)
    seed: Optional[int] = None


@router.post("/audio/transcribe")
async def transcribe_audio(payload: TranscribeRequest, request: Request) -> dict[str, Any]:
    """Transcribe speech audio file or base64 stream using Whisper on Intel Arc GPU/CPU.

    Args:
        payload: TranscribeRequest with audio file path or base64 data.
        request: FastAPI HTTP request instance.

    Returns:
        dict: Transcription text, duration, latency, and real-time factor (RTF).
    """
    model_mgr = request.app.state.model_manager
    t_start = time.perf_counter()

    tmp_file: Optional[Path] = None
    try:
        if payload.audio_base64:
            decoded = base64.b64decode(payload.audio_base64)
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
                f.write(decoded)
                tmp_file = Path(f.name)
            audio_path = tmp_file
        elif payload.audio_path:
            audio_path = Path(payload.audio_path).resolve()
            if not audio_path.is_file():
                raise HTTPException(status_code=404, detail=f"Audio file not found: {payload.audio_path}")
        else:
            raise HTTPException(status_code=400, detail="Either audio_path or audio_base64 must be provided.")

        from arc_runner.engine.audio_engine import AudioEngine, AudioEngineConfig

        try:
            resolved_model = model_mgr.resolve_model_path(payload.model_id) if hasattr(model_mgr, "resolve_model_path") else Path(payload.model_id)
        except Exception:
            resolved_model = Path(payload.model_id).resolve()
        cfg = AudioEngineConfig(device=payload.device, language=payload.language)
        engine = AudioEngine(cfg)

        def _run_transcribe() -> Any:
            engine.load_model(resolved_model, device=payload.device)
            return engine.transcribe(audio_path, language=payload.language)

        res = await get_worker(request.app).submit(lambda ctx: _run_transcribe())
        latency_s = time.perf_counter() - t_start

        return {
            "text": res.text,
            "language": res.language,
            "audio_duration_s": res.audio_duration_s,
            "latency_s": latency_s,
            "rtf": res.rtf,
            "device": payload.device,
            "model_id": payload.model_id,
        }
    except HTTPException:
        raise
    except EngineUnavailableError:
        raise
    except Exception as exc:
        raise hidden_error("audio transcription failed", exc, "Audio transcription failed", model=payload.model_id) from exc
    finally:
        if tmp_file and tmp_file.exists():
            try:
                tmp_file.unlink()
            except OSError:
                pass


@router.post("/audio/tts")
async def synthesize_speech(payload: TTSRequest, request: Request) -> Response:
    """Synthesize high-fidelity speech waveform from text prompt using Kokoro on Intel silicon.

    Args:
        payload: TTSRequest specifying prompt, voice character, and speed.
        request: FastAPI HTTP request instance.

    Returns:
        Response: Streaming binary WAV audio with telemetry headers.
    """
    model_mgr = request.app.state.model_manager
    t_start = time.perf_counter()

    try:
        from arc_runner.engine.audio_engine import AudioEngine, AudioEngineConfig

        try:
            resolved_model = model_mgr.resolve_model_path(payload.model_id) if hasattr(model_mgr, "resolve_model_path") else Path(payload.model_id)
        except Exception:
            resolved_model = Path(payload.model_id).resolve()
        cfg = AudioEngineConfig(device=payload.device, default_tts_voice=payload.voice)
        engine = AudioEngine(cfg)

        def _run_tts() -> tuple[bytes, float, int]:
            engine.load_model(resolved_model, device=payload.device)
            res = engine.synthesize(payload.prompt, voice=payload.voice, speed=payload.speed)
            buf = io.BytesIO()
            engine.save_audio_wav(res.audio_samples, buf, sample_rate=res.sample_rate)
            return buf.getvalue(), res.duration_s, res.sample_rate

        wav_bytes, duration_s, sample_rate = await get_worker(request.app).submit(lambda ctx: _run_tts())
        latency_s = time.perf_counter() - t_start
        rtf = latency_s / max(0.001, duration_s)

        headers = {
            "Content-Type": "audio/wav",
            "Content-Disposition": f'inline; filename="synthesized_{payload.voice}.wav"',
            "X-Audio-Duration": f"{duration_s:.3f}",
            "X-Latency-Sec": f"{latency_s:.3f}",
            "X-RTF": f"{rtf:.4f}",
            "X-Sample-Rate": str(sample_rate),
        }
        return Response(content=wav_bytes, media_type="audio/wav", headers=headers)
    except (EngineUnavailableError, ModelNotFoundError):
        raise
    except Exception as exc:
        raise hidden_error("speech synthesis failed", exc, "Speech synthesis failed", model=payload.model_id) from exc


@router.get(
    "/vision/models",
    operation_id="list_vision_models",
    responses={500: {"description": "Model directory could not be read"}},
)
async def list_vision_models(request: Request) -> dict[str, Any]:
    """List locally installed text-to-image models for the vision pane.

    Args:
        request: FastAPI HTTP request carrying the model manager.

    Returns:
        dict[str, Any]: Installed model folder names and the default one.
    """
    model_mgr = request.app.state.model_manager
    models_dir = Path(getattr(model_mgr, "models_dir", Path("models")))
    installed = sorted(
        entry.name
        for entry in models_dir.iterdir()
        if entry.is_dir() and (entry / "model_index.json").exists()
    ) if models_dir.is_dir() else []
    default = next((m for m in installed if "lcm" in m.lower() or "dreamshaper" in m.lower()), installed[0] if installed else None)
    return {"models": installed, "default": default}


@router.post("/vision/generate-image")
async def generate_image(payload: GenerateImageRequest, request: Request) -> Response:
    """Generate image from text prompt using OpenVINO GenAI Text2Image pipeline.

    Args:
        payload: GenerateImageRequest specifying prompt, resolution, and guidance.
        request: FastAPI HTTP request instance.

    Returns:
        Response: Binary PNG image with step rate and raster throughput telemetry headers.
    """
    model_mgr = request.app.state.model_manager
    t_start = time.perf_counter()

    try:
        from arc_runner.engine.image_engine import (
            ImageEngine,
            ImageEngineConfig,
            ImageGenerationRequest,
        )

        try:
            resolved_model = model_mgr.resolve_model_path(payload.model_id) if hasattr(model_mgr, "resolve_model_path") else Path(payload.model_id)
        except Exception:
            resolved_model = Path(payload.model_id).resolve()
        cfg = ImageEngineConfig(device=payload.device, default_steps=payload.steps, default_guidance_scale=payload.guidance_scale)
        engine = ImageEngine(cfg)

        def _run_gen() -> tuple[bytes, Any]:
            engine.load_model(resolved_model, device=payload.device)
            gen_req = ImageGenerationRequest(
                prompt=payload.prompt,
                negative_prompt=payload.negative_prompt,
                num_inference_steps=payload.steps,
                guidance_scale=payload.guidance_scale,
                width=payload.width,
                height=payload.height,
                rng_seed=payload.seed,
            )
            res = engine.generate(gen_req)
            return res.image_bytes, res

        image_bytes, result_obj = await get_worker(request.app).submit(lambda ctx: _run_gen())
        latency_s = time.perf_counter() - t_start

        it_rate = getattr(result_obj.breakdown, "iteration_rate_it_s", None)
        mp_s = getattr(result_obj.breakdown, "megapixels_per_sec", 0.0)

        headers = {
            "Content-Type": "image/png",
            "Content-Disposition": 'inline; filename="generated_image.png"',
            "X-Latency-Sec": f"{latency_s:.3f}",
            "X-Step-Rate": f"{it_rate:.2f}" if it_rate is not None else "n/a",
            "X-Megapixels-Per-Sec": f"{mp_s:.3f}",
            "X-Width": str(payload.width),
            "X-Height": str(payload.height),
        }
        return Response(content=image_bytes, media_type="image/png", headers=headers)
    except (EngineUnavailableError, ModelNotFoundError):
        raise
    except Exception as exc:
        raise hidden_error("image generation failed", exc, "Image generation failed", model=payload.model_id) from exc


@router.post("/vision/generate-video")
async def generate_video(payload: GenerateVideoRequest, request: Request) -> Response:
    """Generate video sequence from prompt using OpenVINO GenAI Text2Video pipeline.

    Args:
        payload: GenerateVideoRequest specifying prompt, frame count, and FPS.
        request: FastAPI HTTP request instance.

    Returns:
        Response: Binary MP4 video stream with telemetry headers.
    """
    model_mgr = request.app.state.model_manager
    t_start = time.perf_counter()

    try:
        from arc_runner.engine.video_engine import (
            VideoEngine,
            VideoEngineConfig,
            VideoGenerationRequest,
        )

        resolved_model = _resolve_video_model_dir(model_mgr, payload.model_id)
        cfg = VideoEngineConfig(
            device=payload.device,
            text_encode_device=payload.text_encode_device,
            transformer_device=payload.transformer_device,
            vae_device=payload.vae_device,
            default_steps=payload.steps,
            default_guidance_scale=payload.guidance_scale,
        )
        cache = getattr(request.app.state, "video_engines", None)
        if cache is None:
            cache = {}
            request.app.state.video_engines = cache
        cache_key = ":".join(
            (
                str(resolved_model),
                payload.device,
                payload.text_encode_device or "",
                payload.transformer_device or "",
                payload.vae_device or "",
            )
        )
        entry = cache.get(cache_key)
        if entry is None:
            entry = {"engine": VideoEngine(config=cfg), "loaded": False}
            cache[cache_key] = entry
        engine = entry["engine"]

        def _run_video() -> tuple[bytes, Any]:
            if not entry["loaded"]:
                engine.load_model(resolved_model, device=payload.device)
                entry["loaded"] = True
            v_req = VideoGenerationRequest(
                prompt=payload.prompt,
                negative_prompt=payload.negative_prompt or VIDEO_NEGATIVE_PROMPT,
                num_frames=payload.frames,
                fps=payload.fps,
                num_inference_steps=payload.steps,
                guidance_scale=payload.guidance_scale,
                width=payload.width,
                height=payload.height,
                rng_seed=payload.seed,
            )
            res = engine.generate(v_req)
            with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp_mp4:
                tmp_mp4_path = Path(tmp_mp4.name)
            try:
                encoded_path = engine.encode_video(res.frames, tmp_mp4_path, fps=payload.fps, container="mp4")
                video_data = Path(encoded_path).read_bytes()
            finally:
                tmp_mp4_path.unlink(missing_ok=True)
            return video_data, res

        video_bytes, result_obj = await get_worker(request.app).submit(lambda ctx: _run_video())
        latency_s = time.perf_counter() - t_start

        headers = {
            "Content-Type": "video/mp4",
            "Content-Disposition": 'inline; filename="generated_video.mp4"',
            "X-Latency-Sec": f"{latency_s:.3f}",
            "X-Frames": str(payload.frames),
            "X-FPS": str(payload.fps),
        }
        return Response(content=video_bytes, media_type="video/mp4", headers=headers)
    except (EngineUnavailableError, ModelNotFoundError):
        raise
    except Exception as exc:
        raise hidden_error("video generation failed", exc, "Video generation failed", model=payload.model_id) from exc
