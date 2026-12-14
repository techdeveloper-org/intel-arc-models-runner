"""FastAPI REST and Server-Sent Events (SSE) streaming routes for Arc MultiModal Studio.

Provides endpoints for launching studio production pipelines, streaming real-time stage progress,
executing automated multi-model co-benchmarks, and retrieving completed MP4 video artifacts.
Strictly adheres to Level 2.2 Docstrings-Only standards and Proofs M1-M5.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import FileResponse, StreamingResponse

from arc_runner.benchmark.multimodal_runner import MultiModelCoBenchmarker
from arc_runner.core.exceptions import EngineUnavailableError
from arc_runner.core.logging import get_logger
from arc_runner.orchestrator.models import (
    BenchmarkRequest,
    MultiModelBenchmarkReport,
    PipelineStage,
    ScenePlan,
    StudioArtifactPayload,
    StudioPlanRequest,
    StudioPlanResponse,
    StudioProjectRequest,
    StudioSceneRegenRequest,
)
from arc_runner.orchestrator.pipeline import StudioPipeline
from arc_runner.server.errors import hidden_error
from arc_runner.server.worker import JobContext, get_worker

logger = get_logger("server.routes_studio")
router = APIRouter(prefix="/v1/studio", tags=["Arc MultiModal Studio"])

_PIPELINE = StudioPipeline()
_BENCHMARKER = MultiModelCoBenchmarker(pipeline=_PIPELINE)
_PROJECT_CACHE: dict[str, StudioArtifactPayload] = {}


def _resolve_pipeline(raw_request: Request) -> StudioPipeline:
    """Return the StudioPipeline bound to the application's ModelManager when available.

    Args:
        raw_request: Active FastAPI HTTP request.

    Returns:
        StudioPipeline instance sharing the server ModelManager.
    """
    app_manager = getattr(raw_request.app.state, "model_manager", None)
    if app_manager is not None and _PIPELINE._manager is not app_manager:
        _PIPELINE._manager = app_manager
        _PIPELINE._director._model_manager = app_manager
        _PIPELINE._audio_worker._model_manager = app_manager
        _PIPELINE._visual_worker._model_manager = app_manager
    return _PIPELINE


@router.post(
    "/plan",
    response_model=StudioPlanResponse,
    summary="Stage 1 -> Stage 2: Generate Editable Script & Storyboard",
)
async def plan_studio_storyboard(
    request: StudioPlanRequest,
    raw_request: Request,
) -> StudioPlanResponse:
    """Decompose raw user context into an editable multi-scene storyboard.

    Args:
        request: Validated StudioPlanRequest with context, avatar anchor, tone, and duration.
        raw_request: Injected FastAPI HTTP request.

    Returns:
        StudioPlanResponse containing structured scenes ready for Stage 2 editing.

    Raises:
        HTTPException: If planning fails or input validation is rejected.
    """
    pipeline = _resolve_pipeline(raw_request)
    project_req = StudioProjectRequest(
        prompt=request.prompt,
        target_duration_sec=request.target_duration_sec,
        visual_modality=request.visual_modality,
        avatar_anchor=request.avatar_anchor,
        tone_language=request.tone_language,
        aspect_ratio=request.aspect_ratio,
        fixed_seed=request.fixed_seed,
    )
    try:
        scenes = await get_worker(raw_request.app).submit(lambda ctx: pipeline.plan_scenes(project_req))
        total_est = round(sum(s.duration_seconds for s in scenes), 1)
        title = scenes[0].title if scenes else "Studio Production"
        return StudioPlanResponse(
            title=title,
            total_estimated_duration_sec=total_est,
            aspect_ratio=request.aspect_ratio,
            avatar_anchor=request.avatar_anchor,
            fixed_seed=request.fixed_seed,
            scenes=scenes,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except EngineUnavailableError:
        raise
    except Exception as exc:
        raise hidden_error("studio storyboard planning failed", exc, f"Planning failed: {exc}") from exc


@router.post(
    "/plan/scene",
    response_model=ScenePlan,
    summary="Regenerate a Single Storyboard Scene",
)
async def regenerate_studio_scene(
    request: StudioSceneRegenRequest,
    raw_request: Request,
) -> ScenePlan:
    """Regenerate narration and visual prompt for a single scene in Stage 2.

    Args:
        request: StudioSceneRegenRequest containing brief context and target scene.
        raw_request: Injected FastAPI HTTP request.

    Returns:
        Updated ScenePlan object.

    Raises:
        HTTPException: If single-scene regeneration fails.
    """
    pipeline = _resolve_pipeline(raw_request)
    try:
        return await get_worker(raw_request.app).submit(
            lambda ctx: pipeline._director.regenerate_single_scene(
                prompt=request.prompt,
                scene=request.scene,
                avatar_anchor=request.avatar_anchor,
                tone_language=request.tone_language,
                fixed_seed=request.fixed_seed,
            )
        )
    except EngineUnavailableError:
        raise
    except Exception as exc:
        raise hidden_error("scene regeneration failed", exc, f"Scene regeneration failed: {exc}") from exc


@router.post(
    "/generate",
    response_model=StudioArtifactPayload,
    summary="Dispatch Multi-Modal Video Production Pipeline",
)
async def generate_studio_project(
    request: StudioProjectRequest,
    raw_request: Request,
    stream: bool = Query(default=False, description="Whether to stream real-time SSE progress events"),
) -> Any:
    """Execute end-to-end multi-modal video generation from creative brief prompt.

    Args:
        request: Validated StudioProjectRequest specifying prompt, duration, and styling.
        raw_request: Injected FastAPI HTTP request holding the application state.
        stream: Query flag enabling Server-Sent Events (SSE) streaming format.

    Returns:
        StudioArtifactPayload JSON response or StreamingResponse of SSE event objects.

    Raises:
        HTTPException: If pipeline execution encounters fatal generation failure.
    """
    pipeline = _resolve_pipeline(raw_request)
    worker = get_worker(raw_request.app)
    if stream:
        queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()
        loop = asyncio.get_running_loop()

        def progress_cb(stg: PipelineStage, pct: float, msg: str) -> None:
            loop.call_soon_threadsafe(
                queue.put_nowait,
                {"stage": stg.value, "progress": pct, "message": msg},
            )

        def run_pipeline(ctx: JobContext) -> StudioArtifactPayload:
            """Execute the studio pipeline on the worker thread."""
            return pipeline.execute(request, progress_cb)

        async def pipeline_task() -> None:
            try:
                payload = await worker.submit(run_pipeline)
                _PROJECT_CACHE[payload.project_id] = payload
                await queue.put(
                    {
                        "stage": "COMPLETED",
                        "progress": 100.0,
                        "project_id": payload.project_id,
                        "video_url": f"/v1/studio/projects/{payload.project_id}/video",
                        "payload": payload.model_dump(),
                    }
                )
            except Exception as exc:  # noqa: BLE001
                err_msg = f"Studio pipeline failed ({type(exc).__name__}). Check server logs for details."
                logger.error("studio sse pipeline failed", extra={"error_class": type(exc).__name__, "error_detail": str(exc)[:1000]}, exc_info=exc)
                await queue.put({"stage": "FAILED", "error": err_msg})
            finally:
                await queue.put(None)

        asyncio.create_task(pipeline_task())

        async def event_generator() -> AsyncIterator[str]:
            yield f"data: {json.dumps({'stage': 'INITIATED', 'progress': 0.0, 'message': 'Project accepted by orchestrator'})}\n\n"
            while True:
                item = await queue.get()
                if item is None:
                    break
                yield f"data: {json.dumps(item)}\n\n"

        return StreamingResponse(event_generator(), media_type="text/event-stream")

    try:
        payload = await worker.submit(lambda ctx: pipeline.execute(request))
        _PROJECT_CACHE[payload.project_id] = payload
        return payload
    except EngineUnavailableError:
        raise
    except Exception as exc:
        raise hidden_error("studio pipeline failed", exc, "Studio pipeline failed") from exc


@router.post(
    "/benchmark",
    response_model=MultiModelBenchmarkReport,
    summary="Run Multi-Model Co-Benchmarking Suite",
)
async def run_multimodal_benchmark(
    request: BenchmarkRequest,
    raw_request: Request,
) -> MultiModelBenchmarkReport:
    """Execute automated hardware co-benchmarking across multi-modal models and compute Cloud ROI.

    Args:
        request: Validated BenchmarkRequest specifying iterations, warmup passes, and silicon strategy.
        raw_request: Injected FastAPI HTTP request holding the application state.

    Returns:
        MultiModelBenchmarkReport with sample means, 95% confidence intervals, and Cloud cost savings.

    Raises:
        HTTPException: If benchmark execution fails.
    """
    try:
        return await get_worker(raw_request.app).submit(
            lambda ctx: _BENCHMARKER.run_co_benchmark(
                prompt=request.prompt,
                iterations=request.iterations,
                warmup_runs=request.warmup_runs,
                strategy=request.strategy,
            )
        )
    except EngineUnavailableError:
        raise
    except Exception as exc:
        raise hidden_error("co-benchmark failed", exc, "Co-benchmark failed") from exc


@router.get(
    "/projects/{project_id}",
    response_model=StudioArtifactPayload,
    summary="Retrieve Completed Project Artifact Metadata",
)
async def get_project_metadata(
    project_id: str,
) -> StudioArtifactPayload:
    """Retrieve metadata, telemetry, and script plan for completed production project.

    Args:
        project_id: Unique project run identifier.

    Returns:
        StudioArtifactPayload for requested project.

    Raises:
        HTTPException: If project identifier is not found.
    """
    if project_id in _PROJECT_CACHE:
        return _PROJECT_CACHE[project_id]

    raise HTTPException(status_code=404, detail=f"Project '{project_id}' not found in active session cache.")


@router.get(
    "/projects/{project_id}/video",
    summary="Download Rendered MP4 Video Binary Container",
)
async def download_project_video(
    project_id: str,
) -> FileResponse:
    """Stream binary MP4 container file for completed production project.

    Args:
        project_id: Unique project run identifier.

    Returns:
        FileResponse streaming MP4 video file.

    Raises:
        HTTPException: If video file does not exist.
    """
    if project_id in _PROJECT_CACHE:
        path = Path(_PROJECT_CACHE[project_id].video_output_path)
        if path.exists():
            return FileResponse(path=str(path), media_type="video/mp4", filename=path.name)

    raise HTTPException(status_code=404, detail=f"Video file for project '{project_id}' not found.")
