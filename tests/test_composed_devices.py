"""Composed device strings and the default-device environment override.

Prefill dominates a long prompt, and OpenVINO can split one model across the Arc GPU and the CPU
(`HETERO:GPU,CPU` measured 199 tok/s against 60 tok/s on GPU alone for an 8.4k prompt). The engine
must accept such a composition while still refusing an unknown device, and a launcher must be able
to make one the default without touching every request.
"""

from __future__ import annotations

import pathlib

import pytest

from arc_runner.core.exceptions import DeviceNotFoundError
from arc_runner.engine.openvino_engine import OpenVINOGenAIEngine, normalize_device_string


@pytest.mark.parametrize(
    ("given", "expected"),
    [
        ("gpu", "GPU"),
        ("GPU.0", "GPU.0"),
        ("NPU", "NPU"),
        ("CPU", "CPU"),
        ("HETERO:GPU,CPU", "HETERO:GPU,CPU"),
        ("hetero:gpu,cpu", "HETERO:GPU,CPU"),
        ("MULTI:GPU,NPU", "MULTI:GPU,NPU"),
        ("AUTO:GPU,CPU", "AUTO:GPU,CPU"),
        ("AUTO", "AUTO"),
    ],
)
def test_normalize_device_string_shouldAcceptKnownCompositions(given: str, expected: str) -> None:
    """Every documented single device and composition is normalised, never rejected."""
    assert normalize_device_string(given) == expected


@pytest.mark.parametrize("given", ["TPU", "HETERO:GPU,TPU", "MULTI:", "", "HETERO", "GPU,"])
def test_normalize_device_string_shouldRejectAnUnknownDevice(given: str) -> None:
    """An unknown device or a half-written composition is an error, not a silent CPU fallback."""
    with pytest.raises(DeviceNotFoundError):
        normalize_device_string(given)


def _bare_manager(model_manager, monkeypatch: pytest.MonkeyPatch):
    """Build a ModelManager without compiling anything.

    Args:
        model_manager: The module under test.
        monkeypatch: Pytest patch helper.

    Returns:
        model_manager.ModelManager: A manager whose model resolution is stubbed out.
    """
    import threading

    manager = model_manager.ModelManager.__new__(model_manager.ModelManager)
    manager._cache = {}
    manager._lock = threading.RLock()
    manager._max_loaded_models = 2
    manager.lora_manager = None
    manager._build_kv_manager = lambda _path: None
    monkeypatch.setattr(manager, "resolve_model_path", lambda model_id: pathlib.Path("D:/ai-models/arc-runner") / model_id, raising=False)
    return manager


def test_get_or_load_engine_shouldPreferTheDefaultDeviceEnv_whenTheRequestKeepsTheGpuDefault(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A launcher can make GPU+CPU the default without editing every request."""
    from arc_runner.server import model_manager

    captured: dict[str, str] = {}

    class _Engine:
        def __init__(self, **_kwargs: object) -> None:
            """Accept the manager's constructor keywords."""

        def load_model(self, model_path: str, device: str, **kwargs: object) -> None:
            captured["device"] = device

        @property
        def is_loaded(self) -> bool:
            return True

    monkeypatch.setenv("ARC_DEFAULT_DEVICE", "HETERO:GPU,CPU")
    monkeypatch.setattr(model_manager, "OpenVINOGenAIEngine", _Engine)
    manager = _bare_manager(model_manager, monkeypatch)

    manager.get_or_load_engine("qwen-2.5-coder-3b", "GPU")

    assert captured["device"] == "HETERO:GPU,CPU"


def test_engine_shouldKeepAnExplicitNonGpuDevice_whenTheDefaultDeviceEnvIsSet(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The override replaces the GPU default only; an explicit NPU request stays on the NPU."""
    from arc_runner.server import model_manager

    captured: dict[str, str] = {}

    class _Engine:
        def __init__(self, **_kwargs: object) -> None:
            """Accept the manager's constructor keywords."""

        def load_model(self, model_path: str, device: str, **kwargs: object) -> None:
            captured["device"] = device

        @property
        def is_loaded(self) -> bool:
            return True

    monkeypatch.setenv("ARC_DEFAULT_DEVICE", "HETERO:GPU,CPU")
    monkeypatch.setattr(model_manager, "OpenVINOGenAIEngine", _Engine)
    manager = _bare_manager(model_manager, monkeypatch)

    manager.get_or_load_engine("qwen-2.5-coder-3b", "NPU")

    assert captured["device"] == "NPU"
