"""Device memory probe tests.

`DeviceInfo.total_memory_mb` and `free_memory_mb` are part of the public device
schema that `/api/devices` serialises. Level Zero can measure the GPU total, so
leaving the field null while `/api/telemetry` reports a number tells clients two
different things about the same silicon. These tests pin the honest rule: a
measured reading is attached, an unmeasurable one stays null, and nothing is ever
defaulted to zero.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple
from unittest import mock

from arc_runner.devices.detector import DeviceDetector
from arc_runner.devices.models import DeviceType, SystemTopology


class FakeSysman:
    """Level Zero stand-in that reports per-index memory or raises on demand."""

    def __init__(
        self,
        readings: Optional[Dict[int, Tuple[Optional[int], Optional[int]]]] = None,
        error: Optional[Exception] = None,
        available: bool = True,
    ) -> None:
        self.is_available = available
        self._readings = readings or {}
        self._error = error
        self.asked: List[int] = []

    def query_gpu_memory(self, device_index: int = 0) -> Tuple[Optional[int], Optional[int]]:
        """Return the canned reading for one GPU index.

        Args:
            device_index: GPU index the detector asked about.

        Returns:
            Tuple[Optional[int], Optional[int]]: Total and free megabytes.

        Raises:
            Exception: The configured driver fault, when one was requested.
        """
        self.asked.append(device_index)
        if self._error is not None:
            raise self._error
        return self._readings.get(device_index, (None, None))


def _detect(devices: List[str], sysman: FakeSysman) -> SystemTopology:
    """Run the detector against a fake OpenVINO core.

    Args:
        devices: Device identifiers the fake runtime reports.
        sysman: Level Zero stand-in handed to the detector.

    Returns:
        SystemTopology: The topology the detector produced.
    """
    core = mock.MagicMock()
    core.available_devices = devices
    core.get_property.side_effect = lambda device, name: {
        "FULL_DEVICE_NAME": "Intel(R) Arc(TM) Graphics (iGPU)",
        "OPTIMIZATION_CAPABILITIES": ["FP16", "GPU_USM_MEMORY"],
    }.get(name, "")
    with mock.patch("openvino.Core", return_value=core):
        return DeviceDetector(sysman_client=sysman).detect_topology()


def _device(topology: SystemTopology, device_type: DeviceType) -> object:
    """Return the first device of a kind.

    Args:
        topology: Topology produced by the detector.
        device_type: Kind to look for.

    Returns:
        DeviceInfo-like object: The matching device.
    """
    return next(device for device in topology.devices if device.device_type == device_type)


def test_detect_topology_should_fillGpuMemory_whenSysmanReportsIt() -> None:
    """A readable Level Zero total reaches DeviceInfo; the unobtainable free value stays null."""
    sysman = FakeSysman(readings={0: (8015, None)})
    topology = _detect(["GPU", "NPU", "CPU"], sysman)

    gpu = _device(topology, DeviceType.GPU)
    assert gpu.total_memory_mb == 8015
    assert gpu.free_memory_mb is None


def test_detect_topology_should_leaveGpuMemoryNull_whenSysmanRaises() -> None:
    """A driver fault is an absent reading, never a zero."""
    sysman = FakeSysman(error=RuntimeError("zeDeviceGetMemoryProperties fault"))
    topology = _detect(["GPU", "CPU"], sysman)

    gpu = _device(topology, DeviceType.GPU)
    assert gpu.total_memory_mb is None
    assert gpu.free_memory_mb is None


def test_detect_topology_should_skipMemoryProbe_whenLevelZeroUnavailable() -> None:
    """Without Level Zero the probe is not attempted at all and the fields stay null."""
    sysman = FakeSysman(readings={0: (8015, None)}, available=False)
    topology = _detect(["GPU", "CPU"], sysman)

    gpu = _device(topology, DeviceType.GPU)
    assert gpu.total_memory_mb is None
    assert sysman.asked == []


def test_detect_topology_should_notProbeMemory_forCpuAndNpu() -> None:
    """Only GPUs have a Level Zero memory property; CPU and NPU are never queried."""
    sysman = FakeSysman(readings={0: (8015, None)})
    topology = _detect(["GPU", "NPU", "CPU"], sysman)

    assert sysman.asked == [0]
    assert _device(topology, DeviceType.CPU).total_memory_mb is None
    assert _device(topology, DeviceType.NPU).total_memory_mb is None


def test_detect_topology_should_indexGpuMemory_byGpuOrder() -> None:
    """Each GPU asks for its own Level Zero index, in enumeration order."""
    sysman = FakeSysman(readings={0: (8015, None), 1: (16384, 9000)})
    topology = _detect(["GPU.0", "GPU.1", "CPU"], sysman)

    gpus = [device for device in topology.devices if device.device_type == DeviceType.GPU]
    assert sysman.asked == [0, 1]
    assert [gpu.total_memory_mb for gpu in gpus] == [8015, 16384]
    assert [gpu.free_memory_mb for gpu in gpus] == [None, 9000]
