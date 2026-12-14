"""FastAPI application factory and middleware orchestration for Intel Arc Models Runner daemon.

Provides centralized request tracing, CORS policy enforcement, structured domain exception handling,
and hardware telemetry exposition.
"""

from arc_runner._version import __version__
import asyncio
from contextlib import asynccontextmanager
import hmac
import os
from pathlib import Path
import re
import time
from typing import Any, AsyncIterator, Callable, Dict, Optional
import uuid

from fastapi import FastAPI, Request, Response
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.base import BaseHTTPMiddleware

from arc_runner.core.constants import SHUTDOWN_JOIN_S
from arc_runner.core.exceptions import ArcRunnerError, EngineUnavailableError, ModelLoadError, ModelNotFoundError
from arc_runner.core.logging import (
    clear_request_context,
    get_logger,
    set_request_context,
)
from arc_runner.devices.detector import DeviceDetector
from arc_runner.devices.models import DeviceType
from arc_runner.server.anthropic_schemas import error_envelope, new_request_id
from arc_runner.server.batch_pipeline import BatchExecutionPipeline
from arc_runner.server.model_manager import ModelManager
from arc_runner.server.routes_anthropic import probe_router as anthropic_probe_router
from arc_runner.server.routes_anthropic import router as anthropic_router
from arc_runner.server.routes_batch import router as batch_router
from arc_runner.server.routes_embeddings import embeddings_router
from arc_runner.server.routes_lora import router as lora_router
from arc_runner.server.routes_media import router as media_router
from arc_runner.server.routes_ollama import router as ollama_router
from arc_runner.server.routes_openai import router as openai_router
from arc_runner.server.routes_studio import router as studio_router
from arc_runner.server.routes_ui import get_ui_dashboard, router as ui_router
from arc_runner.server.worker import SerialWorker
from arc_runner.server.security import (
    CORS_ORIGINS_ENV,
    LOCAL_ORIGIN_REGEX,
    BrowserGuardMiddleware,
    HostValidationMiddleware,
)

logger = get_logger("server.app")


API_KEY_ENV = "ARC_API_KEY"
_OPEN_PATHS = frozenset({"/", "/health", "/docs", "/openapi.json"})
_OPEN_STATIC_PREFIX = "/static/"
_PROBE_PATH = "/api/hello"
_ANTHROPIC_PATH_PREFIX = "/v1/messages"
_REQUEST_ID = re.compile(r"^[A-Za-z0-9._-]{1,64}$")


class ApiKeyMiddleware(BaseHTTPMiddleware):
    """Requires the configured API key (Authorization: Bearer or X-API-Key) on every route except a fixed open list.

    Open without a key: exactly "/", "/health", "/docs", "/openapi.json", paths below "/static/", GET and HEAD on
    "/api/hello" (the Claude Code startup probe) and OPTIONS requests (CORS preflights cannot carry the key).
    The "/ui" page is not exempt.

    Either header may carry the key, because Claude Code sends the token in Authorization (ANTHROPIC_AUTH_TOKEN)
    or in x-api-key (ANTHROPIC_API_KEY). Both are always compared, in constant time.
    """

    def __init__(self, app: Any, api_key: str) -> None:
        """Store the expected key.

        Args:
            app: Downstream ASGI application.
            api_key: Expected key; compared in constant time.
        """
        super().__init__(app)
        self._api_key = api_key.encode("utf-8")

    async def dispatch(self, request: Request, call_next: Callable[[Request], Any]) -> Response:
        """Reject requests without the right key.

        Args:
            request: Incoming request.
            call_next: Downstream handler.

        Returns:
            Response: 401 JSON for a missing or wrong key, otherwise the downstream response.
        """
        path = request.url.path
        if (
            request.method == "OPTIONS"
            or path in _OPEN_PATHS
            or path.startswith(_OPEN_STATIC_PREFIX)
            or (path == _PROBE_PATH and request.method in ("GET", "HEAD"))
        ):
            return await call_next(request)
        header = request.headers.get("authorization", "")
        bearer = header[7:] if header.lower().startswith("bearer ") else ""
        header_key = request.headers.get("x-api-key", "")
        matches = [hmac.compare_digest(supplied.encode("utf-8"), self._api_key) for supplied in (bearer, header_key)]
        if not any(matches):
            if request.url.path.startswith(_ANTHROPIC_PATH_PREFIX):
                request_id = new_request_id()
                return JSONResponse(
                    status_code=401,
                    content=error_envelope("authentication_error", "missing or invalid API key", request_id),
                    headers={"request-id": request_id},
                )
            return JSONResponse(status_code=401, content={"error": "missing or invalid API key", "code": "UNAUTHORIZED"})
        return await call_next(request)


class LoggingMiddleware(BaseHTTPMiddleware):
    """Intercepts requests to manage MDC correlation IDs and log latency telemetry."""

    async def dispatch(self, request: Request, call_next: Callable[[Request], Any]) -> Response:
        """Process incoming request within an MDC tracing scope.

        Args:
            request: Incoming HTTP request instance.
            call_next: ASGI downstream application handler.

        Returns:
            HTTP response with injected X-Request-ID header.
        """
        supplied = request.headers.get("x-request-id", "")
        req_id = supplied if _REQUEST_ID.fullmatch(supplied) else f"req-{uuid.uuid4().hex[:8]}"
        client_ip = request.client.host if request.client else "-"
        set_request_context(request_id=req_id, client_ip=client_ip)

        logger.info(f"Ingress: {request.method} {request.url.path}")
        start_time = time.perf_counter()

        try:
            response: Response = await call_next(request)
            elapsed_ms = (time.perf_counter() - start_time) * 1000.0
            response.headers["X-Request-ID"] = req_id
            logger.info(f"Egress: {request.method} {request.url.path} -> {response.status_code} ({elapsed_ms:.1f}ms)")
            return response
        except Exception as exc:
            elapsed_ms = (time.perf_counter() - start_time) * 1000.0
            logger.error(f"Failed: {request.method} {request.url.path} -> {exc} ({elapsed_ms:.1f}ms)", exc_info=True)
            raise
        finally:
            clear_request_context()


@asynccontextmanager
async def _lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Own the SerialWorker lifecycle: start it on startup, stop it off the event loop on shutdown.

    Models are unloaded only when the worker thread joined cleanly, so a wedged engine is
    never touched from another thread.

    Args:
        app: The application whose state receives ``worker``.

    Yields:
        None: Control to the running application.
    """
    worker = SerialWorker()
    worker.start()
    app.state.worker = worker
    try:
        yield
    finally:
        joined = await asyncio.to_thread(worker.stop, SHUTDOWN_JOIN_S)
        if joined:
            app.state.model_manager.unload_all()


def create_app(
    model_manager: Optional[ModelManager] = None,
    batch_pipeline: Optional[BatchExecutionPipeline] = None,
    debug: bool = False,
) -> FastAPI:
    """Instantiate and configure the FastAPI daemon server application.

    Args:
        model_manager: Optional pre-configured ModelManager instance.
        batch_pipeline: Optional pre-configured BatchExecutionPipeline instance.
        debug: If True, enables API docs endpoints and verbose tracebacks.

    Returns:
        Configured FastAPI application instance.
    """
    app = FastAPI(
        lifespan=_lifespan,
        title="Intel Arc Models Runner Daemon",
        description="High-throughput local LLM runner optimized for Intel Arc GPUs and AI Boost NPUs",
        version=__version__,
        docs_url="/docs" if debug else None,
        redoc_url=None,
    )

    manager = model_manager or ModelManager()
    app.state.model_manager = manager
    pipeline = batch_pipeline or BatchExecutionPipeline()
    app.state.batch_pipeline = pipeline

    api_key = os.environ.get(API_KEY_ENV, "").strip()
    if api_key:
        app.add_middleware(ApiKeyMiddleware, api_key=api_key)
    extra_origins = [item.strip() for item in os.environ.get(CORS_ORIGINS_ENV, "").split(",") if item.strip()]
    app.add_middleware(BrowserGuardMiddleware, extra_origins=extra_origins)
    app.add_middleware(LoggingMiddleware)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=extra_origins,
        allow_origin_regex=LOCAL_ORIGIN_REGEX,
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.add_middleware(HostValidationMiddleware)

    @app.exception_handler(ModelNotFoundError)
    async def model_not_found_handler(request: Request, exc: ModelNotFoundError) -> JSONResponse:
        """Handle ModelNotFoundError with RFC 7807 compliant error JSON."""
        return JSONResponse(
            status_code=404,
            content={"error": exc.message, "code": exc.error_code},
        )

    @app.exception_handler(EngineUnavailableError)
    async def engine_unavailable_handler(request: Request, exc: EngineUnavailableError) -> JSONResponse:
        """Map EngineUnavailableError to 503 so clients know to retry later."""
        return JSONResponse(
            status_code=503,
            content={"error": exc.message, "code": exc.error_code},
        )

    @app.exception_handler(ArcRunnerError)
    async def arc_runner_error_handler(request: Request, exc: ArcRunnerError) -> JSONResponse:
        """Handle typed domain exceptions with matching HTTP status codes.

        The message of a 5xx can hold filesystem paths and library text, so it goes to the log and the client
        gets a stable message (for a ModelLoadError, the failure and the device only).
        """
        message = exc.message
        if exc.status_code >= 500:
            logger.error(
                "request failed",
                extra={"error_class": type(exc).__name__, "error_detail": exc.message[:1000]},
            )
            if isinstance(exc, ModelLoadError):
                message = f"Failed to load model on {exc.device}"
        return JSONResponse(
            status_code=exc.status_code,
            content={"error": message, "code": exc.error_code},
        )

    @app.exception_handler(RequestValidationError)
    async def validation_error_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
        """Handle Pydantic schema validation failures with HTTP 422 payload."""
        return JSONResponse(
            status_code=422,
            content={"error": "Request validation failed", "details": jsonable_encoder(exc.errors())},
        )

    @app.api_route("/health", methods=["GET", "HEAD"], include_in_schema=False)
    async def health(request: Request) -> Any:
        """Liveness probe that touches no model, engine or lock.

        The route is always open (no API key required) and never blocks the event loop.
        A busy worker is still healthy; only a wedged worker returns HTTP 503.

        Returns:
            Dict[str, Any]: ``{"status": "ok"|"wedged", "busy": bool, "busy_for_s": float|None}``.
        """
        worker = getattr(request.app.state, "worker", None)
        cb_scheduler = getattr(request.app.state, "cb_scheduler", None)
        sched_st = cb_scheduler.status() if cb_scheduler is not None and hasattr(cb_scheduler, "status") else None
        thermal_mon = getattr(request.app.state, "thermal_monitor", None)
        t_data = thermal_mon.get_health_telemetry() if thermal_mon is not None and hasattr(thermal_mon, "get_health_telemetry") else None

        if worker is None:
            data: Dict[str, Any] = {"status": "ok", "busy": False, "busy_for_s": None}
            if sched_st is not None:
                data["scheduler_status"] = sched_st
            if t_data is not None:
                data["thermal"] = t_data.get("thermal")
                data["power"] = t_data.get("power")
            return data
        if getattr(worker, "_wedged", False):
            err_data: Dict[str, Any] = {"status": "wedged", "busy": False, "busy_for_s": None}
            if sched_st is not None:
                err_data["scheduler_status"] = sched_st
            if t_data is not None:
                err_data["thermal"] = t_data.get("thermal")
                err_data["power"] = t_data.get("power")
            return JSONResponse(status_code=503, content=err_data)
        busy_for_s = getattr(worker, "busy_for_s", None)
        resp_data: Dict[str, Any] = {"status": "ok", "busy": busy_for_s is not None, "busy_for_s": busy_for_s}
        if sched_st is not None:
            resp_data["scheduler_status"] = sched_st
        if t_data is not None:
            resp_data["thermal"] = t_data.get("thermal")
            resp_data["power"] = t_data.get("power")
        return resp_data

    @app.get("/api/telemetry")
    async def get_telemetry(request: Request) -> Dict[str, Any]:
        """Return measured silicon telemetry plus the resident model inventory.

        Every metric carries ``valid`` and, when false, a ``reason``; derived
        percentages are present only when both operands were measured.

        Returns:
            Dictionary with metrics, derived values, NPU state and loaded models.
        """
        from arc_runner.devices import telemetry

        loaded = request.app.state.model_manager.loaded_models()
        payload = await asyncio.to_thread(telemetry.collect_silicon_telemetry)
        payload["npu"] = telemetry.npu_status([item["key"] for item in loaded])
        payload["models"] = loaded
        return payload

    @app.get("/api/devices")
    async def get_devices() -> Dict[str, Any]:
        """Hardware topology telemetry endpoint returning live silicon states and silicon tier profile.

        Returns:
            Dictionary containing detected GPU, NPU, CPU capabilities and SiliconProfile tier.
        """
        from arc_runner.devices.silicon_profiles import SiliconProfiler

        detector = DeviceDetector()
        topology = await asyncio.to_thread(detector.detect_topology)
        profile = SiliconProfiler().detect_profile()

        return {
            "status": "healthy",
            "silicon_tier": profile.tier.value,
            "silicon_profile": {
                "tier": profile.tier.value,
                "gpu_name": profile.gpu_name,
                "npu_present": profile.npu_present,
                "npu_architecture": profile.npu_architecture,
                "theoretical_bandwidth_gb_s": profile.theoretical_bandwidth_gb_s,
                "recommended_gamma": profile.recommended_gamma,
                "recommended_kv_cache_precision": profile.recommended_kv_cache_precision,
                "supports_heterogeneous_fusion": profile.supports_heterogeneous_fusion,
            },
            "device_summary": topology.model_dump(),
            "usm_shared_memory_ready": any(d.has_usm for d in topology.devices if d.device_type == DeviceType.GPU),
            "npu_boost_ready": topology.has_intel_npu,
        }

    static_dir = Path(__file__).parent / "static"
    if static_dir.exists():
        app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

    app.include_router(ui_router)
    app.include_router(media_router)
    app.include_router(embeddings_router)
    app.include_router(lora_router)
    app.include_router(batch_router)
    app.include_router(ollama_router)
    app.include_router(openai_router)
    app.include_router(anthropic_router)
    app.include_router(anthropic_probe_router)
    app.include_router(studio_router)

    # Explicit browser routes keep the single-page UI bookmarkable and make
    # direct navigation/reload work without catching or shadowing API paths.
    for ui_path in (
        "/cockpit",
        "/chat",
        "/audio",
        "/vision",
        "/models/ollama",
        "/models/hub",
        "/benchmarks",
        "/embeddings",
        "/studio",
    ):
        app.add_api_route(
            ui_path,
            get_ui_dashboard,
            methods=["GET"],
            include_in_schema=False,
            name=f"ui_{ui_path.strip('/').replace('/', '_')}",
        )

    return app
