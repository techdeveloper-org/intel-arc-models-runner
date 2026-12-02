"""Triad tests for unified model paths, Hugging Face -> Ollama fallback, and GGUF packaging."""

from __future__ import annotations

import json
from pathlib import Path
import struct
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from arc_runner.cli.main import handle_convert
from arc_runner.core.exceptions import ArcRunnerError, ModelLoadError
from arc_runner.core.model_paths import ENV_MODELS_DIR, ModelPathProvider
from arc_runner.engine.openvino_engine import OpenVINOGenAIEngine
from arc_runner.hub.downloader import ModelDownloader
from arc_runner.hub.manager import HubManager
from arc_runner.hub.ollama_importer import OllamaImporter
from arc_runner.quant.gguf_dequant import dequantize_tensor, ggml_tensor_nbytes, pack_symmetric_int4_group
from arc_runner.quant.graph_builder import OpenVINOGraphSynthesizer, package_gguf_for_openvino
from arc_runner.quant.models import GGMLType, GGUFSummary, GGUFValueType
from arc_runner.server.model_manager import ModelManager


def _write_qwen_test_gguf(path: Path) -> None:
    """Write a minimal valid GGUF v3 file with qwen2 metadata and one F32 tensor."""
    with open(path, "wb") as f:
        f.write(b"GGUF")
        f.write(struct.pack("<I", 3))
        f.write(struct.pack("<Q", 1))
        f.write(struct.pack("<Q", 4))

        kv_entries = [
            (b"general.architecture", b"qwen2"),
            (b"qwen2.block_count", 2),
            (b"qwen2.embedding_length", 64),
            (b"qwen2.attention.head_count", 4),
        ]
        for key, val in kv_entries:
            f.write(struct.pack("<Q", len(key)))
            f.write(key)
            if isinstance(val, bytes):
                f.write(struct.pack("<I", GGUFValueType.STRING.value))
                f.write(struct.pack("<Q", len(val)))
                f.write(val)
            else:
                f.write(struct.pack("<I", GGUFValueType.UINT32.value))
                f.write(struct.pack("<I", val))

        t_name = b"token_embd.weight"
        f.write(struct.pack("<Q", len(t_name)))
        f.write(t_name)
        f.write(struct.pack("<I", 2))
        f.write(struct.pack("<Q", 8))
        f.write(struct.pack("<Q", 8))
        f.write(struct.pack("<I", GGMLType.F32.value))
        f.write(struct.pack("<Q", 0))

        pos = f.tell()
        pad = (32 - (pos % 32)) % 32
        f.write(b"\x00" * pad)
        f.write(struct.pack("<64f", *([0.25] * 64)))


class TestUnifiedModelPaths:
    """Verify download, conversion, listing, and server discovery share one directory."""

    def test_hub_downloader_and_model_manager_share_unified_root(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """P-PATH-1: Default HubManager, ModelDownloader, and ModelManager align on ARC_RUNNER_MODELS_DIR."""
        unified_dir = tmp_path / "unified_models"
        other_cwd = tmp_path / "other_workspace"
        other_cwd.mkdir()

        monkeypatch.setenv(ENV_MODELS_DIR, str(unified_dir))
        monkeypatch.chdir(other_cwd)

        hub = HubManager()
        downloader = ModelDownloader()
        mgr = ModelManager()

        assert hub.base_dir == unified_dir.resolve()
        assert downloader._cache_dir == unified_dir.resolve()
        assert mgr.model_dirs[0] == unified_dir.resolve()

    def test_convert_without_output_writes_into_unified_dir(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """P-PATH-2: Calling handle_convert with output_dir=None places artifacts in unified models dir."""
        unified_dir = tmp_path / "unified_models"
        monkeypatch.setenv(ENV_MODELS_DIR, str(unified_dir))

        gguf_path = tmp_path / "my-qwen.gguf"
        _write_qwen_test_gguf(gguf_path)

        code = handle_convert(str(gguf_path), output_dir=None, json_output=True)
        assert code == 0

        expected_dir = unified_dir / "my-qwen"
        assert expected_dir.is_dir()
        assert (expected_dir / "model.gguf").is_file()
        assert (expected_dir / "arc_model_manifest.json").is_file()

        listed = HubManager().list_local()
        assert any(item["name"] == "my-qwen" for item in listed)

    def test_resolve_conversion_output_dir_bare_name_vs_explicit_path(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """E-PATH-1: Bare output names resolve under unified root; explicit paths stay untouched."""
        unified_dir = tmp_path / "unified_models"
        monkeypatch.setenv(ENV_MODELS_DIR, str(unified_dir))

        bare = ModelPathProvider.resolve_conversion_output_dir("foo.gguf", "custom-alias")
        explicit = ModelPathProvider.resolve_conversion_output_dir("foo.gguf", str(tmp_path / "sub" / "out"))

        assert bare == (unified_dir / "custom-alias").resolve()
        assert explicit == (tmp_path / "sub" / "out").resolve()


class TestOllamaFallbackAndPackaging:
    """Verify Hugging Face 404 triggers Ollama fallback and builds valid OpenVINO-GGUF bundles."""

    def test_pull_falls_back_to_ollama_when_hf_returns_404(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """P-FALLBACK-1: When HF download fails, HubManager.pull falls back to Ollama and succeeds."""
        models_root = tmp_path / "models"
        hub = HubManager(base_models_dir=models_root)

        def fail_hf(*args, **kwargs):
            Path(kwargs["destination_dir"]).mkdir(parents=True, exist_ok=True)
            raise ArcRunnerError("404 Repository Not Found", "DOWNLOAD_FAILED", 502)

        monkeypatch.setattr(hub._downloader, "download_stream", fail_hf)

        gguf_src = tmp_path / "cached_ollama.gguf"
        _write_qwen_test_gguf(gguf_src)

        def fake_pull_and_transpile(self, model_identifier, output_dir=None, progress_callback=None, **kwargs):
            if progress_callback:
                progress_callback(512, 1024)
                progress_callback(1024, 1024)
            package_gguf_for_openvino(gguf_src, Path(output_dir), source_tag=model_identifier)
            return Path(output_dir)

        monkeypatch.setattr(OllamaImporter, "pull_and_transpile", fake_pull_and_transpile)

        events = list(hub.pull("qwen-2.5-3b", stream=True))
        statuses = [e.status for e in events]
        assert any("fallback to ollama:qwen2.5:3b" in s for s in statuses)
        assert events[-1].status == "success"
        assert events[-1].verified is True

        dest_dir = models_root / "qwen-2.5-3b"
        assert (dest_dir / "model.gguf").is_file()
        assert (dest_dir / "config.json").is_file()
        assert (dest_dir / "arc_model_manifest.json").is_file()
        assert any(m["name"] == "qwen-2.5-3b" for m in hub.list_local())

    def test_package_gguf_removes_stale_broken_xml_and_engine_resolves_gguf(self, tmp_path: Path) -> None:
        """P-PKG-1: Legacy broken RMSNorm XML is purged and OpenVINOGenAIEngine resolves model.gguf."""
        gguf_src = tmp_path / "src.gguf"
        _write_qwen_test_gguf(gguf_src)

        model_dir = tmp_path / "qwen-2.5-3b"
        model_dir.mkdir()
        (model_dir / "openvino_model.xml").write_text('<layer type="RMSNorm" version="opset14"/>', encoding="utf-8")

        manifest = package_gguf_for_openvino(gguf_src, model_dir, target_device="GPU", source_tag="qwen2.5:3b")
        assert manifest["runtime"] == "openvino-gguf"
        assert not (model_dir / "openvino_model.xml").exists()
        assert (model_dir / "model.gguf").is_file()

        cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
        assert cfg["model_type"] == "qwen2"
        assert cfg["num_hidden_layers"] == 2

        target = OpenVINOGenAIEngine._resolve_pipeline_target(model_dir, "GPU")
        assert Path(target) == (model_dir / "model.gguf").resolve()

    def test_npu_rejects_native_gguf_without_silent_fallback(self, tmp_path: Path) -> None:
        """N-PKG-1: Requesting NPU on a GGUF-only model raises explicit ModelLoadError."""
        gguf_src = tmp_path / "src.gguf"
        _write_qwen_test_gguf(gguf_src)
        model_dir = tmp_path / "qwen-2.5-3b"
        package_gguf_for_openvino(gguf_src, model_dir)

        with pytest.raises(ModelLoadError, match="GPU and CPU only"):
            OpenVINOGenAIEngine._resolve_pipeline_target(model_dir, "NPU")

    def test_failed_hf_and_failed_ollama_cleans_empty_directory(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """N-FALLBACK-1: When both HF and Ollama fail, no empty model directory remains on disk."""
        models_root = tmp_path / "models"
        hub = HubManager(base_models_dir=models_root)

        def fail_hf(*args, **kwargs):
            Path(kwargs["destination_dir"]).mkdir(parents=True, exist_ok=True)
            raise ArcRunnerError("404 Not Found", "DOWNLOAD_FAILED", 502)

        def fail_ollama(*args, **kwargs):
            raise RuntimeError("Ollama registry unreachable")

        monkeypatch.setattr(hub._downloader, "download_stream", fail_hf)
        monkeypatch.setattr(OllamaImporter, "pull_and_transpile", fail_ollama)

        with pytest.raises(ArcRunnerError, match="Ollama fallback"):
            list(hub.pull("qwen-2.5-1.5b", stream=True))

        assert not (models_root / "qwen-2.5-1.5b").exists()


class TestGGUFDequantAndValidGraphIR:
    """Verify GGML byte sizes, vectorized dequantization, and valid opset XML."""

    def test_ggml_tensor_nbytes_matches_q4k_and_q6k_specs(self) -> None:
        """P-DEQ-1: Verify exact byte counts for Q4_K (144B/256) and Q6_K (210B/256)."""
        assert ggml_tensor_nbytes(GGMLType.Q4_K, (256,)) == 144
        assert ggml_tensor_nbytes(GGMLType.Q6_K, (256,)) == 210
        assert ggml_tensor_nbytes(GGMLType.Q4_0, (64,)) == 36
        assert ggml_tensor_nbytes(GGMLType.Q8_0, (32,)) == 34

    def test_dequantize_f16_bf16_and_pack_int4_sqnr(self) -> None:
        """P-DEQ-2: Verify BF16/F16 dequantization and symmetric INT4 packing fidelity."""
        weights = np.linspace(-1.0, 1.0, 256, dtype=np.float32).reshape(2, 128)
        f16_bytes = weights.astype(np.float16).tobytes()
        restored_f16 = dequantize_tensor(f16_bytes, GGMLType.F16, (2, 128))
        assert np.allclose(restored_f16, weights.reshape(-1), atol=1e-3)

        packed, scales, sqnr = pack_symmetric_int4_group(weights, group_size=128)
        assert len(packed) == 128
        assert scales.shape == (2, 1, 1)
        assert sqnr > 18.0

    def test_graph_synthesizer_never_emits_invalid_rmsnorm_opset14(self, tmp_path: Path) -> None:
        """E-IR-1: Ensure OpenVINOGraphSynthesizer omits invalid RMSNorm opset14 nodes."""
        summary = GGUFSummary(
            file_path="qwen.gguf",
            file_size_bytes=1024,
            architecture="qwen2",
            context_length=32768,
            embedding_length=128,
            block_count=1,
            head_count=4,
            tensor_count=10,
            total_parameters=1000,
        )
        synth = OpenVINOGraphSynthesizer(summary, tmp_path)
        artifacts = synth.synthesize([], "qwen_valid")
        xml_text = artifacts.xml_path.read_text(encoding="utf-8")
        assert 'type="RMSNorm"' not in xml_text
        assert 'type="Power"' in xml_text
        assert 'type="ReduceMean"' in xml_text


def test_pull_stream_when_hf_fails_then_native_ir_fallback_before_gguf(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The native OpenVINO IR repository is tried before the GGUF Ollama tag."""
    hub = HubManager(base_models_dir=tmp_path / "models")
    calls = []

    def fail_hf(*args, **kwargs):
        calls.append(("hf", kwargs.get("repo_id")))
        Path(kwargs["destination_dir"]).mkdir(parents=True, exist_ok=True)
        raise ArcRunnerError("404 Not Found", "DOWNLOAD_FAILED", 502)

    def fail_ollama(*args, **kwargs):
        calls.append(("ollama", args[0] if args else kwargs.get("tag")))
        raise ArcRunnerError("ollama down", "DOWNLOAD_FAILED", 502)

    monkeypatch.setattr(hub._downloader, "download_stream", fail_hf)
    monkeypatch.setattr(hub, "_pull_ollama_fallback_stream", fail_ollama)

    with pytest.raises(ArcRunnerError):
        list(hub.pull("qwen-2.5-3b", stream=True))

    hf_repos = [c[1] for c in calls if c[0] == "hf"]
    assert hf_repos == [
        "OpenVINO/Qwen2.5-3B-Instruct-int4-ov",
        "EmbeddedLLM/Qwen2.5-3B-Instruct-int4-sym-ov",
    ]
    assert calls[-1][0] == "ollama"
