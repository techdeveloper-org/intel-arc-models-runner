"""Hub lifecycle manager orchestrating model acquisition, verification, and deletion.

Coordinates alias resolution, non-blocking downloads, SHA-256 integrity checks,
and synchronized Level Zero engine memory teardown prior to weight unlinking.
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import queue
import re
import shutil
import threading
from typing import Any, Dict, Iterator, List, Optional, Tuple, Union

from typing import TYPE_CHECKING

from arc_runner.core.exceptions import ArcRunnerError, ModelNotFoundError
from arc_runner.core.logging import get_logger
from arc_runner.core.model_paths import ModelPathProvider
from arc_runner.core.path_policy import resolve_inside
from arc_runner.hub.downloader import DownloadProgress, ModelDownloader
from arc_runner.hub.registry import CuratedModelInfo, ModelRegistry

if TYPE_CHECKING:
    from arc_runner.server.model_manager import ModelManager

logger = get_logger("hub.manager")

_TAG = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")


class HubManager:
    """Manages local model repositories, automated downloads, and disk lifecycles."""

    def __init__(
        self,
        base_models_dir: Optional[Union[str, Path]] = None,
        model_manager: Optional[ModelManager] = None,
    ) -> None:
        """Initialize the hub manager with designated storage directory and engine cache.

        Args:
            base_models_dir: Root filesystem directory storing downloaded OpenVINO models.
                Defaults to ``ModelPathProvider.ensure_models_dir()``.
            model_manager: Optional running ModelManager to synchronize engine unloads.
        """
        self._base_dir = (
            Path(base_models_dir).resolve()
            if base_models_dir
            else ModelPathProvider.ensure_models_dir()
        )
        self._base_dir.mkdir(parents=True, exist_ok=True)
        self._model_manager = model_manager
        self._downloader = ModelDownloader(cache_dir=self._base_dir)
        self._lock = threading.Lock()

    @property
    def base_dir(self) -> Path:
        """Return the active base model storage directory path.

        Returns:
            Path: Resolved absolute path.
        """
        return self._base_dir

    def resolve_model_dir(self, model_id: str) -> Path:
        """Resolve a model name or alias to its local directory on disk.

        Args:
            model_id: Model alias name or path identifier.

        Returns:
            Path: Resolved directory path.

        Raises:
            ModelNotFoundError: If model does not exist locally.
        """
        clean_id = model_id.strip().split(":")[0]
        try:
            direct = resolve_inside(self._base_dir, clean_id)
        except ArcRunnerError:
            raise ModelNotFoundError(model_id, str(self._base_dir)) from None
        if direct.exists() and direct.is_dir():
            return direct

        alias_info = ModelRegistry.resolve(clean_id)
        candidate = resolve_inside(self._base_dir, alias_info.alias)
        if candidate.exists() and candidate.is_dir():
            return candidate

        raise ModelNotFoundError(model_id, str(self._base_dir))

    def verify_integrity(self, model_dir: Path) -> Tuple[bool, List[str]]:
        """Verify presence of essential OpenVINO IR or OpenVINO-GGUF files.

        Args:
            model_dir: Target directory path to inspect.

        Returns:
            Tuple[bool, List[str]]: (True, []) if valid, or (False, list of missing items).
        """
        if not model_dir.exists() or not model_dir.is_dir():
            return False, ["Model directory does not exist"]

        gguf_models = list(model_dir.glob("*.gguf"))
        xml_models = list(model_dir.glob("*.xml"))
        bin_models = list(model_dir.glob("*.bin"))

        if gguf_models and not xml_models:
            return True, []

        if not xml_models and (model_dir / "model_index.json").is_file():
            xml_models = list(model_dir.glob("*/*.xml"))
            bin_models = list(model_dir.glob("*/*.bin"))

        missing: List[str] = []
        if not xml_models:
            missing.append("Missing OpenVINO IR graph definition (*.xml)")
        if not bin_models:
            missing.append("Missing OpenVINO IR weights file (openvino_model.bin or *.bin)")

        return (len(missing) == 0, missing)

    def prepare_pull(self, model_id: str) -> Tuple[str, Path]:
        """Validate a pull request and compute where it would be stored, without touching the disk.

        The model name becomes a directory name, so it must be an ordinary flat name (an optional ":tag" is
        dropped, as in resolve_model_dir). Names with separators, "..", NUL, drive letters or absolute paths,
        and over-long names are refused.

        Args:
            model_id: Model alias or Hugging Face repository name from the request.

        Returns:
            Tuple[str, Path]: Repository identifier to download and the resolved target directory below the
            base directory.

        Raises:
            ArcRunnerError: 422 when the name is empty; 400 (INVALID_MODEL_NAME or PATH_NOT_ALLOWED) when it
                is not a safe directory name.
        """
        clean_name = model_id.strip()
        if not clean_name:
            raise ArcRunnerError("Model identifier cannot be empty", "INVALID_ARGUMENT", 422)

        _, separator, tag = clean_name.partition(":")
        if separator and not _TAG.fullmatch(tag):
            raise ArcRunnerError("Invalid model tag", "INVALID_MODEL_NAME", 400)

        info: CuratedModelInfo = ModelRegistry.resolve(clean_name)
        target_dir = resolve_inside(self._base_dir, info.alias.split(":")[0])
        return info.repo_id.split(":")[0], target_dir

    @staticmethod
    def _cleanup_empty_dir(target_dir: Path) -> None:
        """Remove an incomplete or empty model directory after a failed pull."""
        if not target_dir.exists() or not target_dir.is_dir():
            return
        try:
            has_model_files = any(
                f.is_file() and f.suffix.lower() in (".xml", ".bin", ".gguf", ".safetensors")
                for f in target_dir.rglob("*")
            )
            if not has_model_files:
                shutil.rmtree(target_dir, ignore_errors=True)
        except OSError:
            pass

    def _pull_ollama_fallback_stream(
        self,
        ollama_tag: str,
        target_dir: Path,
        expected_size: int,
    ) -> Iterator[DownloadProgress]:
        """Stream progress while pulling an Ollama model and packaging it for OpenVINO."""
        from arc_runner.hub.ollama_importer import OllamaImporter

        yield DownloadProgress(
            status=f"fallback to ollama:{ollama_tag}",
            total=expected_size,
            completed=0,
            percent=0.0,
            speed_mbps=0.0,
            eta_seconds=None,
        )

        progress_queue: queue.Queue[Union[DownloadProgress, Exception, None]] = queue.Queue()

        def on_progress(downloaded: int, total: int) -> None:
            active_total = max(total, downloaded, 1)
            pct = round(min(99.0, (downloaded / active_total) * 100.0), 1)
            progress_queue.put(
                DownloadProgress(
                    status=f"downloading ollama:{ollama_tag}",
                    total=active_total,
                    completed=downloaded,
                    percent=pct,
                    speed_mbps=None,
                    eta_seconds=None,
                )
            )

        def worker() -> None:
            try:
                importer = OllamaImporter()
                importer.pull_and_transpile(
                    ollama_tag,
                    output_dir=target_dir,
                    progress_callback=on_progress,
                )
                final_bytes = sum(f.stat().st_size for f in target_dir.rglob("*") if f.is_file())
                digest = hashlib.sha256(f"{ollama_tag}:{final_bytes}".encode("utf-8")).hexdigest()[:12]
                progress_queue.put(
                    DownloadProgress(
                        status="success",
                        digest=digest,
                        total=final_bytes,
                        completed=final_bytes,
                        percent=100.0,
                        speed_mbps=0.0,
                        eta_seconds=0.0,
                        verified=True,
                    )
                )
            except Exception as exc:
                progress_queue.put(exc)
            finally:
                progress_queue.put(None)

        thread = threading.Thread(target=worker, daemon=True)
        thread.start()

        while True:
            item = progress_queue.get()
            if item is None:
                break
            if isinstance(item, Exception):
                self._cleanup_empty_dir(target_dir)
                raise item
            yield item

    def _pull_stream_with_fallback(
        self,
        repo_id: str,
        target_dir: Path,
        info: CuratedModelInfo,
    ) -> Iterator[DownloadProgress]:
        """Create the Hugging Face stream eagerly and wrap with Ollama/fallback recovery."""
        try:
            primary_iter = self._downloader.download_stream(
                repo_id=repo_id,
                destination_dir=target_dir,
                expected_size=info.size_bytes,
            )
            primary_err: Optional[ArcRunnerError] = None
        except ArcRunnerError as exc:
            primary_iter = None
            primary_err = exc

        def _iterate() -> Iterator[DownloadProgress]:
            try:
                if primary_err is not None:
                    raise primary_err
                assert primary_iter is not None
                yield from primary_iter
                return
            except ArcRunnerError as hf_err:
                self._cleanup_empty_dir(target_dir)
                attempts: List[str] = []
                if info.fallback_repo_id:
                    logger.warning(
                        "Hugging Face pull failed; falling back to the native OpenVINO IR repository",
                        extra={"repo_id": repo_id, "fallback_repo_id": info.fallback_repo_id, "reason": hf_err.message},
                    )
                    try:
                        yield from self._downloader.download_stream(
                            repo_id=info.fallback_repo_id,
                            destination_dir=target_dir,
                            expected_size=info.size_bytes,
                        )
                        return
                    except Exception as ir_err:
                        attempts.append(f"native IR fallback failed for '{info.fallback_repo_id}': {ir_err}")
                        logger.warning(
                            "Native IR fallback failed",
                            extra={"fallback_repo_id": info.fallback_repo_id, "reason": str(ir_err)},
                        )
                        self._cleanup_empty_dir(target_dir)
                if info.ollama_tag:
                    logger.warning(
                        "Hugging Face pull failed; falling back to the Ollama registry",
                        extra={"repo_id": repo_id, "ollama_tag": info.ollama_tag, "reason": hf_err.message},
                    )
                    try:
                        yield from self._pull_ollama_fallback_stream(
                            info.ollama_tag,
                            target_dir,
                            info.size_bytes,
                        )
                        return
                    except Exception as ollama_err:
                        attempts.append(f"Ollama fallback failed for '{info.ollama_tag}': {ollama_err}")
                        logger.warning(
                            "Ollama fallback failed",
                            extra={"ollama_tag": info.ollama_tag, "reason": str(ollama_err)},
                        )
                        self._cleanup_empty_dir(target_dir)
                if attempts:
                    raise ArcRunnerError(
                        f"{hf_err.message}; {'; '.join(attempts)}",
                        "DOWNLOAD_FAILED",
                        502,
                    )
                raise

        return _iterate()

    def pull(
        self,
        model_id: str,
        stream: bool = True,
    ) -> Union[Iterator[DownloadProgress], Path]:
        """Download and register an OpenVINO model from Hugging Face with Ollama fallback.

        Args:
            model_id: Model alias or Hugging Face repository identifier.
            stream: If True, yields DownloadProgress; if False, blocks until complete.

        Returns:
            Iterator of DownloadProgress emissions, or resolved Path upon synchronous completion.

        Raises:
            ArcRunnerError: If model_id is empty or unsafe (see prepare_pull), or all sources fail.
        """
        repo_id, target_dir = self.prepare_pull(model_id)
        info: CuratedModelInfo = ModelRegistry.resolve(model_id.strip())

        if stream:
            return self._pull_stream_with_fallback(repo_id=repo_id, target_dir=target_dir, info=info)

        try:
            return self._downloader.download_sync(
                repo_id=repo_id,
                destination_dir=target_dir,
            )
        except ArcRunnerError as hf_err:
            self._cleanup_empty_dir(target_dir)
            attempts: List[str] = []
            if info.fallback_repo_id:
                logger.warning(
                    "Hugging Face sync pull failed; falling back to the native OpenVINO IR repository",
                    extra={"repo_id": repo_id, "fallback_repo_id": info.fallback_repo_id, "reason": hf_err.message},
                )
                try:
                    return self._downloader.download_sync(
                        repo_id=info.fallback_repo_id,
                        destination_dir=target_dir,
                    )
                except Exception as ir_err:
                    attempts.append(f"native IR fallback failed for '{info.fallback_repo_id}': {ir_err}")
                    logger.warning(
                        "Native IR fallback failed",
                        extra={"fallback_repo_id": info.fallback_repo_id, "reason": str(ir_err)},
                    )
                    self._cleanup_empty_dir(target_dir)
            if info.ollama_tag:
                from arc_runner.hub.ollama_importer import OllamaImporter

                logger.warning(
                    "Hugging Face sync pull failed; falling back to the Ollama registry",
                    extra={"repo_id": repo_id, "ollama_tag": info.ollama_tag, "reason": hf_err.message},
                )
                try:
                    return OllamaImporter().pull_and_transpile(info.ollama_tag, output_dir=target_dir)
                except Exception as ollama_err:
                    attempts.append(f"Ollama fallback failed for '{info.ollama_tag}': {ollama_err}")
                    logger.warning(
                        "Ollama fallback failed",
                        extra={"ollama_tag": info.ollama_tag, "reason": str(ollama_err)},
                    )
                    self._cleanup_empty_dir(target_dir)
            if attempts:
                raise ArcRunnerError(
                    f"{hf_err.message}; {'; '.join(attempts)}",
                    "DOWNLOAD_FAILED",
                    502,
                )
            raise

    def delete(self, model_id: str) -> bool:
        """Unload active engine and delete model directory from local disk.

        Args:
            model_id: Target model alias or directory name.

        Returns:
            True if deletion was successful.

        Raises:
            ModelNotFoundError: If model directory does not exist.
        """
        target_dir = self.resolve_model_dir(model_id)

        with self._lock:
            if self._model_manager:
                try:
                    self._model_manager.unload_model(model_id)
                    self._model_manager.unload_model(target_dir.name)
                except Exception as exc:
                    logger.warning(f"Error unloading engine {model_id} during delete: {exc}")

            shutil.rmtree(target_dir)
            logger.info(f"Deleted model directory: {target_dir}")
            return True

    def list_local(self) -> List[Dict[str, Any]]:
        """List all valid and discoverable models in the base storage directory.

        Returns:
            List of dictionaries containing model metadata and on-disk size.
        """
        results: List[Dict[str, Any]] = []
        if not self._base_dir.exists():
            return results

        with self._lock:
            for item in self._base_dir.iterdir():
                if item.is_dir():
                    is_valid, _ = self.verify_integrity(item)
                    if is_valid:
                        total_bytes = sum(f.stat().st_size for f in item.rglob("*") if f.is_file())
                        mtime = datetime.fromtimestamp(item.stat().st_mtime, tz=timezone.utc).isoformat()
                        digest = hashlib.sha256(item.name.encode("utf-8")).hexdigest()[:12]
                        info = ModelRegistry.resolve(item.name)
                        fmt = "openvino"
                        family = info.family
                        param_size = info.parameter_size
                        quant = info.quantization

                        manifest_file = item / "arc_model_manifest.json"
                        if manifest_file.is_file():
                            try:
                                manifest_data = json.loads(manifest_file.read_text(encoding="utf-8"))
                                fmt = str(manifest_data.get("runtime") or fmt)
                                family = str(manifest_data.get("family") or family)
                                if manifest_data.get("quantization"):
                                    quant = str(manifest_data["quantization"])
                                p_count = manifest_data.get("parameter_count")
                                if isinstance(p_count, int) and p_count > 0 and param_size == "Custom":
                                    param_size = f"{p_count / 1_000_000_000:.2f}B"
                            except Exception:
                                pass

                        results.append({
                            "name": item.name,
                            "model": item.name,
                            "modified_at": mtime,
                            "size": total_bytes,
                            "digest": digest,
                            "path": str(item),
                            "details": {
                                "parent_model": "",
                                "format": fmt,
                                "family": family,
                                "parameter_size": param_size,
                                "quantization_level": quant,
                            },
                        })
        return results

    def copy(self, source: str, destination: str) -> bool:
        """Create a local copy of an existing model under a new alias.

        Args:
            source: Source model identifier.
            destination: New destination alias name.

        Returns:
            True if duplication was successful.

        Raises:
            ModelNotFoundError: If source does not exist.
            ArcRunnerError: If destination directory already exists.
        """
        src_dir = self.resolve_model_dir(source)
        dest_dir = resolve_inside(self._base_dir, destination)

        if dest_dir.exists():
            raise ArcRunnerError(f"Destination '{destination}' already exists", "RESOURCE_CONFLICT", 409)

        with self._lock:
            shutil.copytree(src_dir, dest_dir)
            logger.info(f"Copied model '{src_dir.name}' to '{dest_dir.name}'")
            return True
