"""Measured silicon telemetry with explicit validity.

Every value this module returns is either a reading taken from the driver or
``None`` with a reason. Nothing is defaulted, estimated or interpolated: the
project's honesty rule applies to the cockpit exactly as it applies to the
benchmark tables.

Sources:

- ``LevelZeroSysman.query_gpu_memory`` - device memory total (core API) and
  free on-board memory (Sysman).
- ``LevelZeroSysman.query_gpu_frequency_mhz`` - current GPU core frequency.
- ``LevelZeroSysman.query_package_power`` - package power from two energy
  counter snapshots (blocks for the sample interval).
- ``LevelZeroSysman.get_temperature`` - GPU core temperature.

Level Zero exposes no NPU utilisation counter, so the NPU block reports what
this process can actually observe (whether an NPU engine is loaded) and says
plainly that utilisation is unavailable.
"""

from __future__ import annotations

import ctypes
import os
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Sequence

NPU_UTILISATION_REASON = (
    "Level Zero exposes no NPU utilisation counter; the studio reports NPU workload through "
    "the engines it has loaded, never a percentage it cannot measure"
)


@dataclass
class Metric:
    """One measured quantity, or one measured absence with a reason."""

    name: str
    value: Optional[float]
    unit: str
    valid: bool
    source: str
    reason: Optional[str] = None

    def as_dict(self) -> Dict[str, Any]:
        """Return the metric as a JSON-safe mapping."""
        return asdict(self)


@dataclass
class SiliconTelemetry:
    """Complete measured telemetry snapshot for the cockpit."""

    generated_at: str
    metrics: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    derived: Dict[str, Optional[float]] = field(default_factory=dict)
    npu: Dict[str, Any] = field(default_factory=dict)
    devices: List[Dict[str, Any]] = field(default_factory=list)


def _metric(
    name: str,
    value: Optional[float],
    unit: str,
    source: str,
    reason: Optional[str] = None,
) -> Metric:
    """Build a metric whose validity follows from whether a reading exists.

    Args:
        name: Metric key used by the UI.
        value: Measured value, or None when no honest reading exists.
        unit: Unit label ("MB", "MHz", "W", "C").
        source: Where the reading came from.
        reason: Why the reading is missing; required when value is None.

    Returns:
        Metric: The metric with ``valid`` set from ``value is not None``.
    """
    valid = value is not None
    return Metric(
        name=name,
        value=None if value is None else float(value),
        unit=unit,
        valid=valid,
        source=source,
        reason=None if valid else (reason or "sensor returned no reading"),
    )


def npu_status(loaded_models: Sequence[str] = ()) -> Dict[str, Any]:
    """Describe observed NPU workload from the engines this process has loaded.

    Args:
        loaded_models: Engine keys currently resident in the model manager.

    Returns:
        Dict[str, Any]: State (``loaded``/``idle``), the NPU engines observed and
        the explicit reason utilisation cannot be reported.
    """
    npu_engines = [name for name in loaded_models if "npu" in str(name).lower()]
    return {
        "utilisation_available": False,
        "reason": NPU_UTILISATION_REASON,
        "state": "loaded" if npu_engines else "idle",
        "engines": npu_engines,
    }


class _MemoryStatusEx(ctypes.Structure):
    """MEMORYSTATUSEX as declared by the Windows API."""

    _fields_ = [
        ("dwLength", ctypes.c_ulong),
        ("dwMemoryLoad", ctypes.c_ulong),
        ("ullTotalPhys", ctypes.c_ulonglong),
        ("ullAvailPhys", ctypes.c_ulonglong),
        ("ullTotalPageFile", ctypes.c_ulonglong),
        ("ullAvailPageFile", ctypes.c_ulonglong),
        ("ullTotalVirtual", ctypes.c_ulonglong),
        ("ullAvailVirtual", ctypes.c_ulonglong),
        ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
    ]


def read_system_memory() -> tuple[Optional[float], Optional[float], Optional[str]]:
    """Read total and available physical memory from the operating system.

    Used as the honest fallback for integrated GPUs, where Level Zero reports a
    device total but no free on-board memory (there is no dedicated VRAM to
    free). Windows uses ``GlobalMemoryStatusEx``; Linux reads ``/proc/meminfo``.

    Returns:
        Tuple[Optional[float], Optional[float], Optional[str]]: total MB, available MB
        and, when either is missing, the reason.
    """
    if os.name == "nt":
        try:
            kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
            status = _MemoryStatusEx()
            status.dwLength = ctypes.sizeof(_MemoryStatusEx)
            if not kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                return None, None, f"GlobalMemoryStatusEx failed with winerror {ctypes.GetLastError()}"
            return (
                round(status.ullTotalPhys / (1024 * 1024), 1),
                round(status.ullAvailPhys / (1024 * 1024), 1),
                None,
            )
        except Exception as exc:  # noqa: BLE001
            return None, None, f"GlobalMemoryStatusEx raised {type(exc).__name__}: {exc}"

    try:
        info: Dict[str, float] = {}
        with open("/proc/meminfo", "r", encoding="ascii") as handle:
            for line in handle:
                key, _, rest = line.partition(":")
                info[key.strip()] = float(rest.strip().split()[0])
        total_mb = info.get("MemTotal", 0.0) / 1024.0
        avail_mb = info.get("MemAvailable", 0.0) / 1024.0
        if total_mb > 0 and avail_mb > 0:
            return round(total_mb, 1), round(avail_mb, 1), None
        return None, None, "/proc/meminfo did not report MemTotal and MemAvailable"
    except Exception as exc:  # noqa: BLE001
        return None, None, f"/proc/meminfo could not be read: {type(exc).__name__}: {exc}"


def collect_silicon_telemetry(
    sysman: Optional[Any] = None,
    device_index: int = 0,
    power_sample_interval_s: float = 0.02,
) -> Dict[str, Any]:
    """Collect every measured metric the driver will answer for one device.

    Args:
        sysman: Sysman instance; a real ``LevelZeroSysman`` is created when omitted.
        device_index: Hardware device index to query.
        power_sample_interval_s: Window for the two-sample package power reading.

    Returns:
        Dict[str, Any]: Payload with ``metrics`` (each carrying ``valid`` and ``reason``),
        ``derived`` values that require two valid readings, and the NPU block.
    """
    if sysman is None:
        from arc_runner.devices.sysman import LevelZeroSysman

        sysman = LevelZeroSysman()

    metrics: Dict[str, Dict[str, Any]] = {}

    def reason_for(metric_name: str, fallback: str) -> str:
        reason = None
        getter = getattr(sysman, "get_unavailable_reason", None)
        if callable(getter):
            reason = getter(metric_name)
        return reason or fallback

    total_mb: Optional[int] = None
    free_mb: Optional[int] = None
    try:
        total_mb, free_mb = sysman.query_gpu_memory(device_index=device_index)
    except Exception as exc:  # noqa: BLE001 - a driver fault must surface as an invalid metric
        reason = f"memory query raised {type(exc).__name__}: {exc}"
        metrics["memory_total_mb"] = _metric("memory_total_mb", None, "MB", "level_zero", reason).as_dict()
        metrics["memory_free_mb"] = _metric("memory_free_mb", None, "MB", "sysman", reason).as_dict()
    else:
        if "memory_total_mb" not in metrics:
            metrics["memory_total_mb"] = _metric(
                "memory_total_mb",
                total_mb,
                "MB",
                "level_zero",
                reason_for("gpu_memory_total", "core API reported no device memory total"),
            ).as_dict()
            metrics["memory_free_mb"] = _metric(
                "memory_free_mb",
                free_mb,
                "MB",
                "sysman",
                reason_for("gpu_free_memory", "Sysman reported no free on-board memory"),
            ).as_dict()

    try:
        freq = sysman.query_gpu_frequency_mhz(device_index=device_index)
    except Exception as exc:  # noqa: BLE001
        freq = None
        metrics["frequency_mhz"] = _metric(
            "frequency_mhz", None, "MHz", "sysman", f"frequency query raised {type(exc).__name__}: {exc}"
        ).as_dict()
    if "frequency_mhz" not in metrics:
        metrics["frequency_mhz"] = _metric(
            "frequency_mhz",
            freq,
            "MHz",
            "sysman",
            reason_for("gpu_frequency", "Sysman reported no frequency domain"),
        ).as_dict()

    try:
        power_w = sysman.query_package_power(device_index=device_index, sample_interval_s=power_sample_interval_s)
    except Exception as exc:  # noqa: BLE001
        power_w = None
        metrics["package_power_w"] = _metric(
            "package_power_w", None, "W", "sysman", f"power query raised {type(exc).__name__}: {exc}"
        ).as_dict()
    if "package_power_w" not in metrics:
        metrics["package_power_w"] = _metric(
            "package_power_w",
            power_w,
            "W",
            "sysman",
            reason_for("package_power", "no package energy counter is exposed"),
        ).as_dict()

    try:
        reading = sysman.get_temperature(device_index=device_index)
        temp_c = getattr(reading, "temp_c", None)
        temp_valid = bool(getattr(reading, "valid", False))
    except Exception as exc:  # noqa: BLE001
        temp_c, temp_valid = None, False
        metrics["temperature_c"] = _metric(
            "temperature_c", None, "C", "sysman", f"temperature query raised {type(exc).__name__}: {exc}"
        ).as_dict()
    if "temperature_c" not in metrics:
        metrics["temperature_c"] = _metric(
            "temperature_c",
            temp_c if temp_valid else None,
            "C",
            "sysman",
            reason_for("temperature", "no temperature sensor reported a reading"),
        ).as_dict()

    try:
        sys_total, sys_avail, sys_reason = read_system_memory()
    except Exception as exc:  # noqa: BLE001 - the OS query must never break the payload
        sys_total, sys_avail, sys_reason = None, None, f"system memory query raised {type(exc).__name__}: {exc}"
    metrics["system_memory_total_mb"] = _metric(
        "system_memory_total_mb", sys_total, "MB", "operating_system",
        sys_reason or "the operating system reported no physical memory total",
    ).as_dict()
    metrics["system_memory_available_mb"] = _metric(
        "system_memory_available_mb", sys_avail, "MB", "operating_system",
        sys_reason or "the operating system reported no available physical memory",
    ).as_dict()

    used_mb: Optional[float] = None
    used_pct: Optional[float] = None
    memory_source: Optional[str] = None

    if metrics["memory_total_mb"]["valid"] and metrics["memory_free_mb"]["valid"]:
        total = float(metrics["memory_total_mb"]["value"])
        free = float(metrics["memory_free_mb"]["value"])
        if total > 0:
            used_mb = max(0.0, total - free)
            used_pct = round(used_mb / total * 100.0, 1)
            memory_source = "device"
    elif metrics["system_memory_total_mb"]["valid"] and metrics["system_memory_available_mb"]["valid"]:
        total = float(metrics["system_memory_total_mb"]["value"])
        available = float(metrics["system_memory_available_mb"]["value"])
        if total > 0:
            used_mb = max(0.0, total - available)
            used_pct = round(used_mb / total * 100.0, 1)
            memory_source = "system"

    return SiliconTelemetry(
        generated_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        metrics=metrics,
        derived={
            "memory_used_mb": used_mb,
            "memory_used_pct": used_pct,
            "memory_source": memory_source,
        },
        npu=npu_status(),
    ).__dict__
