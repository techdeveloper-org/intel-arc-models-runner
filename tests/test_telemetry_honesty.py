"""Honesty guards for silicon telemetry.

The studio must never display a number it did not measure. These tests pin the
contract of ``arc_runner.devices.telemetry`` and the ``/api/telemetry`` route:

1. when a metric has no honest value the payload carries ``value=None``,
   ``valid=False`` and a ``reason`` - never a zero, never a default;
2. a derived percentage exists only when both operands are valid;
3. the studio assets contain no hard-coded utilisation literals.
"""

from __future__ import annotations

import re
from pathlib import Path
from unittest import mock

from fastapi.testclient import TestClient
import pytest

from arc_runner.devices import telemetry
from arc_runner.server.app import create_app
from arc_runner.server.model_manager import ModelManager

ROOT = Path(__file__).resolve().parents[1]
STATIC = ROOT / "src" / "arc_runner" / "server" / "static"
TEMPLATES = ROOT / "src" / "arc_runner" / "server" / "templates"


class _FakeSysman:
    """Minimal Sysman stand-in with explicit per-metric answers."""

    def __init__(self, memory=(None, None), freq=None, power=None, temp=(None, False), reasons=None):
        self._memory = memory
        self._freq = freq
        self._power = power
        self._temp = temp
        self._reasons = reasons or {}

    def query_gpu_memory(self, device_index: int = 0):
        return self._memory

    def query_gpu_frequency_mhz(self, device_index: int = 0):
        return self._freq

    def query_package_power(self, device_index: int = 0, sample_interval_s: float = 0.02):
        return self._power

    def get_temperature(self, device_index: int = 0):
        from arc_runner.devices.sysman import ThermalReading

        temp_c, valid = self._temp
        return ThermalReading(temp_c=temp_c, valid=valid)

    def get_unavailable_reason(self, metric: str):
        return self._reasons.get(metric)


def test_collect_silicon_telemetry_no_reading_never_invents_value(monkeypatch) -> None:
    """Every metric without a sensor reading is None + valid False + a reason."""
    monkeypatch.setattr(telemetry, "read_system_memory", lambda: (None, None, "OS memory query unavailable"))
    fake = _FakeSysman(
        memory=(None, None),
        reasons={
            "gpu_free_memory": "only system memory modules exist",
            "gpu_frequency": "no frequency domains enumerated",
            "package_power": "energy counter unavailable",
        },
    )
    payload = telemetry.collect_silicon_telemetry(sysman=fake)

    for name in ("memory_total_mb", "memory_free_mb", "frequency_mhz", "package_power_w", "temperature_c"):
        metric = payload["metrics"][name]
        assert metric["value"] is None, f"{name} reported a value with no sensor"
        assert metric["valid"] is False
    assert payload["derived"]["memory_used_pct"] is None
    assert payload["derived"]["memory_used_mb"] is None
    assert payload["metrics"]["memory_free_mb"]["reason"], "a missing metric must explain itself"


def test_collect_silicon_telemetry_derives_percentage_only_from_valid_readings() -> None:
    """Used memory and percentage are computed from measured total and free memory."""
    fake = _FakeSysman(memory=(16384, 8192), freq=1450.0, power=18.5, temp=(58.0, True))
    payload = telemetry.collect_silicon_telemetry(sysman=fake)

    assert payload["metrics"]["memory_total_mb"]["value"] == 16384
    assert payload["metrics"]["memory_free_mb"]["value"] == 8192
    assert payload["derived"]["memory_used_mb"] == 8192
    assert payload["derived"]["memory_used_pct"] == 50.0
    assert payload["metrics"]["frequency_mhz"]["value"] == 1450.0
    assert payload["metrics"]["package_power_w"]["value"] == 18.5
    assert payload["metrics"]["temperature_c"]["value"] == 58.0
    assert all(m["valid"] for m in payload["metrics"].values())


def test_collect_silicon_telemetry_missing_free_memory_blocks_percentage(monkeypatch) -> None:
    """A total without a free reading yields the total and no percentage."""
    monkeypatch.setattr(telemetry, "read_system_memory", lambda: (None, None, "OS memory query unavailable"))
    fake = _FakeSysman(memory=(32768, None), reasons={"gpu_free_memory": "integrated GPU exposes no free on-board memory"})
    payload = telemetry.collect_silicon_telemetry(sysman=fake)

    assert payload["metrics"]["memory_total_mb"]["valid"] is True
    assert payload["metrics"]["memory_free_mb"]["valid"] is False
    assert payload["derived"]["memory_used_pct"] is None
    assert payload["derived"]["memory_used_mb"] is None


@pytest.fixture()
def client(tmp_path: Path) -> TestClient:
    """TestClient with an isolated model directory."""
    return TestClient(create_app(model_manager=ModelManager(model_dirs=[tmp_path]), debug=True))


def test_telemetry_route_returns_measured_payload(client: TestClient) -> None:
    """The route serves the collector payload plus the loaded-model inventory."""
    with mock.patch.object(
        telemetry,
        "collect_silicon_telemetry",
        return_value={
            "generated_at": "2026-12-12T00:00:00Z",
            "metrics": {},
            "derived": {"memory_used_mb": None, "memory_used_pct": None},
            "devices": [],
            "npu": {"utilisation_available": False, "reason": "Level Zero does not expose NPU utilisation", "state": "idle"},
        },
    ):
        resp = client.get("/api/telemetry")
    assert resp.status_code == 200
    body = resp.json()
    assert body["npu"]["utilisation_available"] is False
    assert body["npu"]["reason"]
    assert "models" in body


def test_studio_assets_have_no_hardcoded_utilisation() -> None:
    """No invented percentages may survive in the cockpit markup or telemetry poller."""
    app_js = (STATIC / "js" / "app.js").read_text(encoding="utf-8")
    index_html = (TEMPLATES / "index.html").read_text(encoding="utf-8")

    assert not re.search(r"gpuPct\s*=\s*0\.", app_js), "app.js still invents a GPU percentage"
    assert not re.search(r"npuPct\s*=\s*0\.", app_js), "app.js still invents an NPU percentage"
    assert not re.search(r'id="gpu-vram-radial-text"[^>]*>\s*\d+%', index_html), "markup still ships a fake percentage"
    assert 'id="gpu-vram-radial-text" x="70" y="66"' in index_html


def test_collect_prefers_device_readings_over_system_memory(monkeypatch) -> None:
    """A device total+free pair wins over an OS memory figure, and says so."""
    monkeypatch.setattr(telemetry, "read_system_memory", lambda: (32768.0, 24576.0, None))
    fake = _FakeSysman(memory=(8192, 2048))
    payload = telemetry.collect_silicon_telemetry(sysman=fake)

    assert payload["derived"]["memory_source"] == "device"
    assert payload["derived"]["memory_used_pct"] == 75.0
    assert payload["metrics"]["system_memory_total_mb"]["value"] == 32768.0


def test_collect_falls_back_to_system_memory_when_device_free_is_absent(monkeypatch) -> None:
    """An integrated GPU exposes no free device memory, so OS memory is used and labelled."""
    monkeypatch.setattr(telemetry, "read_system_memory", lambda: (32400.0, 16200.0, None))
    fake = _FakeSysman(memory=(8015, None), reasons={"gpu_free_memory": "only system memory modules exist"})
    payload = telemetry.collect_silicon_telemetry(sysman=fake)

    assert payload["derived"]["memory_source"] == "system"
    assert payload["derived"]["memory_used_pct"] == 50.0
    assert payload["derived"]["memory_used_mb"] == 16200.0
    # the device total is still reported separately, unmodified
    assert payload["metrics"]["memory_total_mb"]["value"] == 8015


def test_collect_reports_no_percentage_when_both_sources_fail(monkeypatch) -> None:
    """With no device pair and no OS figure, the derived block stays empty."""
    monkeypatch.setattr(telemetry, "read_system_memory", lambda: (None, None, "GlobalMemoryStatusEx unavailable"))
    fake = _FakeSysman(memory=(8015, None), reasons={"gpu_free_memory": "only system memory modules exist"})
    payload = telemetry.collect_silicon_telemetry(sysman=fake)

    assert payload["derived"]["memory_source"] is None
    assert payload["derived"]["memory_used_pct"] is None
    assert payload["metrics"]["system_memory_available_mb"]["valid"] is False
    assert payload["metrics"]["system_memory_available_mb"]["reason"]
