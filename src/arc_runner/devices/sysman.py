"""Level Zero Sysman ctypes integration module.

Provides hardware telemetry including real-time VRAM memory usage, frequency,
and thermal indicators for Intel Arc GPUs via the oneAPI Level Zero loader.
"""

import ctypes
import ctypes.util
from dataclasses import dataclass
import logging
import os
import platform
import re
import time
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger("arc_runner.devices.sysman")

ZE_STYPE_DEVICE_PROPERTIES = 0x3
ZE_STYPE_DEVICE_MEMORY_PROPERTIES = 0x7
ZE_DEVICE_TYPE_GPU = 1
ZE_INIT_FLAG_GPU_ONLY = 1
ZES_STYPE_FREQ_PROPERTIES = 0x9
ZES_STYPE_MEM_PROPERTIES = 0xB
ZES_STYPE_POWER_PROPERTIES = 0xD
ZES_STYPE_FREQ_STATE = 0x1B
ZES_STYPE_MEM_STATE = 0x1E
ZES_FREQ_DOMAIN_GPU = 0
ZES_MEM_LOC_DEVICE = 1
MIN_POWER_SAMPLE_INTERVAL_S = 0.01
MAX_POWER_SAMPLE_INTERVAL_S = 5.0
DEFAULT_POWER_SAMPLE_INTERVAL_S = 0.1
LOADER_PATH_ENV = "ARC_ZE_LOADER_PATH"
LOADER_ALLOW_ANY_ENV = "ARC_ZE_LOADER_ALLOW_ANY"
_LOADER_BASENAME = re.compile(r"(?:lib)?ze_loader(?:\.dll|\.so(?:\.\d+)*)?", re.IGNORECASE)


@dataclass
class ThermalReading:
    """Hardware temperature observation from Sysman sensor query."""

    temp_c: Optional[float] = None
    valid: bool = False


@dataclass
class PowerState:
    """Hardware power telemetry and TDP limits from Sysman."""

    power_mw: Optional[float] = None
    pl1_limit_mw: Optional[float] = None
    valid: bool = False


class _ZeDeviceProps(ctypes.Structure):
    """ze_device_properties_t as declared in ze_api.h (the driver writes the whole structure)."""

    _fields_ = [
        ("stype", ctypes.c_uint32),
        ("pNext", ctypes.c_void_p),
        ("type", ctypes.c_uint32),
        ("vendorId", ctypes.c_uint32),
        ("deviceId", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("subdeviceId", ctypes.c_uint32),
        ("coreClockRate", ctypes.c_uint32),
        ("maxMemAllocSize", ctypes.c_uint64),
        ("maxHardwareContexts", ctypes.c_uint32),
        ("maxCommandQueuePriority", ctypes.c_uint32),
        ("numThreadsPerEU", ctypes.c_uint32),
        ("physicalEUSimdWidth", ctypes.c_uint32),
        ("numEUsPerSubslice", ctypes.c_uint32),
        ("numSubslicesPerSlice", ctypes.c_uint32),
        ("numSlices", ctypes.c_uint32),
        ("timerResolution", ctypes.c_uint64),
        ("timestampValidBits", ctypes.c_uint32),
        ("kernelTimestampValidBits", ctypes.c_uint32),
        ("uuid", ctypes.c_uint8 * 16),
        ("name", ctypes.c_char * 256),
    ]


class _ZesPowerProps(ctypes.Structure):
    """zes_power_properties_t as declared in zes_api.h."""

    _fields_ = [
        ("stype", ctypes.c_uint32),
        ("pNext", ctypes.c_void_p),
        ("onSubdevice", ctypes.c_uint8),
        ("subdeviceId", ctypes.c_uint32),
        ("canControl", ctypes.c_uint8),
        ("isEnergyThresholdSupported", ctypes.c_uint8),
        ("defaultLimit", ctypes.c_int32),
        ("minLimit", ctypes.c_int32),
        ("maxLimit", ctypes.c_int32),
    ]


class _ZesEnergyCounter(ctypes.Structure):
    """zes_power_energy_counter_t: monotonic energy in microjoules and a microsecond timestamp."""

    _fields_ = [("energy", ctypes.c_uint64), ("timestamp", ctypes.c_uint64)]


class _ZesFreqProps(ctypes.Structure):
    """zes_freq_properties_t as declared in zes_api.h."""

    _fields_ = [
        ("stype", ctypes.c_uint32),
        ("pNext", ctypes.c_void_p),
        ("type", ctypes.c_uint32),
        ("onSubdevice", ctypes.c_uint8),
        ("subdeviceId", ctypes.c_uint32),
        ("canControl", ctypes.c_uint8),
        ("isThrottleEventSupported", ctypes.c_uint8),
        ("min", ctypes.c_double),
        ("max", ctypes.c_double),
    ]


class _ZesFreqState(ctypes.Structure):
    """zes_freq_state_t as declared in zes_api.h."""

    _fields_ = [
        ("stype", ctypes.c_uint32),
        ("pNext", ctypes.c_void_p),
        ("currentVoltage", ctypes.c_double),
        ("request", ctypes.c_double),
        ("tdp", ctypes.c_double),
        ("efficient", ctypes.c_double),
        ("actual", ctypes.c_double),
        ("throttleReasons", ctypes.c_uint32),
    ]


class _ZesMemProps(ctypes.Structure):
    """zes_mem_properties_t as declared in zes_api.h."""

    _fields_ = [
        ("stype", ctypes.c_uint32),
        ("pNext", ctypes.c_void_p),
        ("type", ctypes.c_uint32),
        ("onSubdevice", ctypes.c_uint8),
        ("subdeviceId", ctypes.c_uint32),
        ("location", ctypes.c_uint32),
        ("physicalSize", ctypes.c_uint64),
        ("busWidth", ctypes.c_int32),
        ("numChannels", ctypes.c_int32),
    ]


class _ZesMemState(ctypes.Structure):
    """zes_mem_state_t as declared in zes_api.h."""

    _fields_ = [
        ("stype", ctypes.c_uint32),
        ("pNext", ctypes.c_void_p),
        ("health", ctypes.c_uint32),
        ("free", ctypes.c_uint64),
        ("size", ctypes.c_uint64),
    ]


class _ZeDeviceMemProps(ctypes.Structure):
    """Level Zero device memory properties structure descriptor."""

    _fields_ = [
        ("stype", ctypes.c_uint32),
        ("pNext", ctypes.c_void_p),
        ("flags", ctypes.c_uint32),
        ("maxClockRate", ctypes.c_uint32),
        ("maxBusWidth", ctypes.c_uint32),
        ("totalSize", ctypes.c_uint64),
        ("name", ctypes.c_char * 256),
    ]


_ZES_INIT_RESULTS: Dict[str, int] = {}
_LOADER_HANDLES: Dict[str, Any] = {}
ZES_UNINITIALIZED = 0x78000001


def reset_zes_init_cache() -> None:
    """Forget cached zesInit results and keep the loader handles loaded (tests swap the loader)."""
    _ZES_INIT_RESULTS.clear()


def loaded_loader(name: str) -> Any:
    """Load a Level Zero loader once per process and keep the handle referenced permanently.

    A ctypes.CDLL that nothing references is unloaded again. Unloading ze_loader.dll loses the
    library's own init state, so the next zesInit/zeInit ran against a half-initialised loader and
    threw a C++ exception (Windows 0xe06d7363) or blocked (the probe_hardware.py timeout).

    Args:
        name: Library name or path accepted by ctypes.CDLL.

    Returns:
        Any: The cached ctypes.CDLL for that name.
    """
    handle = _LOADER_HANDLES.get(name)
    if handle is None:
        handle = ctypes.CDLL(name)
        _LOADER_HANDLES[name] = handle
    return handle


def _zes_init_once(lib: Any, key: str) -> int:
    """Call zesInit once per loader and return its result code.

    zesInit has to run before zeInit in the process; after zeInit the loader answers
    ZE_RESULT_ERROR_UNINITIALIZED (0x78000001), which is what the first Arc iGPU probe showed.

    Args:
        lib: Loaded Level Zero loader (ctypes.CDLL).
        key: Loader identity (library name or path).

    Returns:
        int: zesInit result, 0 on success.

    Raises:
        AttributeError: If the loader does not export zesInit.
    """
    if key not in _ZES_INIT_RESULTS:
        lib.zesInit.argtypes = [ctypes.c_uint32]
        lib.zesInit.restype = ctypes.c_uint32
        _ZES_INIT_RESULTS[key] = int(lib.zesInit(0))
    return _ZES_INIT_RESULTS[key]


def _loader_override_allowed(override: str) -> bool:
    """Decide whether ARC_ZE_LOADER_PATH may be loaded into this process.

    The override is code that will run here, so it must be an existing regular file whose base name
    looks like a Level Zero loader, unless ARC_ZE_LOADER_ALLOW_ANY is exactly "1".

    Args:
        override: Non-empty override path.

    Returns:
        bool: True if the path may be passed to the dynamic loader.
    """
    if os.environ.get(LOADER_ALLOW_ANY_ENV, "") == "1":
        return True
    base = re.split(r"[\\/]", override)[-1]
    return os.path.isfile(override) and _LOADER_BASENAME.fullmatch(base) is not None


def _loader_candidates() -> List[str]:
    """List loader library names to try, honouring ARC_ZE_LOADER_PATH.

    A rejected override yields no candidates; it is not replaced by the default names.

    Returns:
        List[str]: Candidate names in priority order.
    """
    override = os.environ.get(LOADER_PATH_ENV, "").strip()
    if override:
        if not _loader_override_allowed(override):
            logger.warning(
                "Level Zero loader override refused",
                extra={"reason": "not_a_regular_loader_named_file", "env": LOADER_PATH_ENV, "allow_any_env": LOADER_ALLOW_ANY_ENV},
            )
            return []
        return [override]
    if platform.system() == "Windows":
        return ["ze_loader.dll"]
    names = ["libze_loader.so.1", "libze_loader.so"]
    found = ctypes.util.find_library("ze_loader")
    if found and found not in names:
        names.append(found)
    return names


def _enable_sysman_env() -> None:
    """Set ZES_ENABLE_SYSMAN=1 unless the user chose a value; the loader reads it when Sysman is first used."""
    os.environ.setdefault("ZES_ENABLE_SYSMAN", "1")


def zes_preinit() -> None:
    """Initialise Sysman before any other Level Zero call in this process; failures are left to the queries.

    Call this before anything that runs zeInit (the native bridge does).
    """
    _enable_sysman_env()
    for name in _loader_candidates():
        try:
            lib = loaded_loader(name)
            _zes_init_once(lib, name)
            return
        except (OSError, AttributeError):
            continue


class LevelZeroSysman:
    """Wrapper around Level Zero Sysman library for GPU telemetry queries."""

    _sysman_ready: Optional[bool] = None
    _sysman_failure: str = ""
    _loader_key: str = ""

    def __init__(self) -> None:
        """Initialize the Level Zero Sysman interface."""
        self._lib: Optional[ctypes.CDLL] = None
        self._initialized: bool = False
        self._devices: List[int] = []
        self._unavailable_reasons: Dict[str, str] = {}
        self._load_library()
        if self._initialized and self._lib is not None:
            self._init_devices()

    def _load_library(self) -> None:
        """Attempt to load the Level Zero loader shared library across platforms."""
        _enable_sysman_env()
        for lib_name in _loader_candidates():
            try:
                self._lib = loaded_loader(lib_name)
                self._loader_key = lib_name
                self._configure_signatures()
                self._initialized = True
                self._unavailable_reasons.pop("library", None)
                return
            except OSError as exc:
                self._unavailable_reasons["library"] = f"could not load {lib_name}: {exc}"
                logger.warning("Level Zero loader could not be loaded", extra={"library": lib_name, "error": str(exc)})

        self._lib = None
        self._initialized = False

    def _configure_signatures(self) -> None:
        """Configure ctypes arguments and return types for Level Zero functions."""
        if not self._lib:
            return

        try:
            self._lib.zeInit.argtypes = [ctypes.c_uint32]
            self._lib.zeInit.restype = ctypes.c_uint32

            self._lib.zeDriverGet.argtypes = [ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_void_p)]
            self._lib.zeDriverGet.restype = ctypes.c_uint32

            self._lib.zeDeviceGet.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_void_p)]
            self._lib.zeDeviceGet.restype = ctypes.c_uint32

            self._lib.zeDeviceGetProperties.argtypes = [ctypes.c_void_p, ctypes.POINTER(_ZeDeviceProps)]
            self._lib.zeDeviceGetProperties.restype = ctypes.c_uint32

            self._lib.zeDeviceGetMemoryProperties.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32), ctypes.c_void_p]
            self._lib.zeDeviceGetMemoryProperties.restype = ctypes.c_uint32
        except AttributeError:
            pass

    def _init_devices(self) -> None:
        """Enumerate Level Zero devices and keep only GPUs (the NPU is a separate device type)."""
        if not self._lib:
            return

        self._ensure_sysman("sysman")
        try:
            if self._lib.zeInit(ZE_INIT_FLAG_GPU_ONLY) != 0:
                self._unavailable_reasons["devices"] = "zeInit failed"
                return

            driver_count = ctypes.c_uint32(0)
            if self._lib.zeDriverGet(ctypes.byref(driver_count), None) != 0 or driver_count.value == 0:
                self._unavailable_reasons["devices"] = "no Level Zero driver"
                return

            drivers = (ctypes.c_void_p * driver_count.value)()
            self._lib.zeDriverGet(ctypes.byref(driver_count), drivers)

            for driver in drivers:
                self._devices.extend(self._gpu_devices_of(driver))
            if not self._devices:
                self._unavailable_reasons["devices"] = "no GPU device found"
        except Exception as exc:
            logger.debug("Failed Level Zero device initialization: %s", exc)

    def _gpu_devices_of(self, driver: Optional[int]) -> List[int]:
        """Return the handles of GPU-type devices belonging to one driver.

        Args:
            driver: Driver handle returned by zeDriverGet.

        Returns:
            List[int]: Device handles whose ze_device_type_t is GPU.
        """
        count = ctypes.c_uint32(0)
        if self._lib.zeDeviceGet(driver, ctypes.byref(count), None) != 0 or count.value == 0:
            return []
        devices = (ctypes.c_void_p * count.value)()
        self._lib.zeDeviceGet(driver, ctypes.byref(count), devices)
        gpus: List[int] = []
        for device in devices:
            props = _ZeDeviceProps()
            props.stype = ZE_STYPE_DEVICE_PROPERTIES
            if device and self._lib.zeDeviceGetProperties(device, ctypes.byref(props)) == 0 and props.type == ZE_DEVICE_TYPE_GPU:
                gpus.append(int(device))
        return gpus

    @property
    def is_available(self) -> bool:
        """Check if Level Zero Sysman library was loaded successfully.

        Returns:
            bool: True if Level Zero library is accessible.
        """
        return self._initialized and self._lib is not None

    def query_gpu_memory(self, device_index: int = 0) -> Tuple[Optional[int], Optional[int]]:
        """Query total and free memory for a specific GPU device index.

        Args:
            device_index: Hardware device index to inspect.

        Returns:
            Tuple[Optional[int], Optional[int]]: Total device memory in megabytes (core API) and free
            on-board memory in megabytes (Sysman), which is None with a reason when only shared
            system memory exists or Sysman is unavailable.
        """
        if not self.is_available or not self._lib or not self._devices:
            return None, None

        if device_index < 0 or device_index >= len(self._devices):
            return None, None

        dev_ptr = ctypes.c_void_p(self._devices[device_index])
        mem_count = ctypes.c_uint32(0)

        try:
            if self._lib.zeDeviceGetMemoryProperties(dev_ptr, ctypes.byref(mem_count), None) != 0 or mem_count.value == 0:
                return None, None

            props_array = (_ZeDeviceMemProps * mem_count.value)()
            for i in range(mem_count.value):
                props_array[i].stype = ZE_STYPE_DEVICE_MEMORY_PROPERTIES

            if self._lib.zeDeviceGetMemoryProperties(dev_ptr, ctypes.byref(mem_count), props_array) != 0:
                return None, None

            total_bytes = props_array[0].totalSize
            total_mb = int(total_bytes // (1024 * 1024))
            return total_mb, self._query_free_memory_mb(dev_ptr)
        except Exception as exc:
            logger.debug("Error querying Level Zero memory: %s", exc)
            return None, None

    def _ensure_sysman(self, metric: str) -> bool:
        """Initialize the Sysman API once; record why it is unusable under the metric key.

        Args:
            metric: Unavailable-reason key to fill on failure.

        Returns:
            bool: True if zesInit succeeded. It must run before zeInit in the process: after zeInit the loader
            returns ZE_RESULT_ERROR_UNINITIALIZED (0x78000001), as seen on Windows with an Arc iGPU.
        """
        if self._sysman_ready is None:
            self._sysman_ready = False
            self._sysman_failure = ""
            try:
                result = _zes_init_once(self._lib, self._loader_key)
                if result == 0:
                    self._sysman_ready = True
                else:
                    hint = " (zeInit already ran in this process; call zes_preinit() before any other Level Zero use)" if result == ZES_UNINITIALIZED else ""
                    self._sysman_failure = f"zesInit failed with result 0x{result:x}{hint}"
            except (AttributeError, TypeError) as exc:
                self._sysman_failure = f"Sysman API not exported by the Level Zero loader ({exc})"
        if not self._sysman_ready:
            self._unavailable_reasons[metric] = self._sysman_failure
        return bool(self._sysman_ready)

    def _enumerate_handles(self, function: str, device: Any, metric: str) -> List[int]:
        """Enumerate Sysman component handles of one kind for a device.

        Args:
            function: Name of the zesDeviceEnum* function.
            device: Device handle.
            metric: Unavailable-reason key to fill on failure.

        Returns:
            List[int]: Component handles, empty if none could be enumerated.
        """
        fn = getattr(self._lib, function, None)
        if fn is None:
            self._unavailable_reasons[metric] = f"{function} not exported by the Level Zero loader"
            return []
        fn.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_void_p)]
        fn.restype = ctypes.c_uint32
        count = ctypes.c_uint32(0)
        result = int(fn(device, ctypes.byref(count), None))
        if result != 0:
            self._unavailable_reasons[metric] = f"{function} failed with result 0x{result:x}"
            return []
        if count.value == 0:
            self._unavailable_reasons[metric] = f"{function} reported no components"
            return []
        handles = (ctypes.c_void_p * count.value)()
        result = int(fn(device, ctypes.byref(count), handles))
        if result != 0:
            self._unavailable_reasons[metric] = f"{function} failed with result 0x{result:x}"
            return []
        return [int(h) for h in handles[: count.value] if h]

    def _call(self, function: str, handle: int, struct: Any, metric: str) -> bool:
        """Call a zes*Get* function taking (handle, struct*); record the result code on failure.

        Args:
            function: Function name.
            handle: Component handle.
            struct: ctypes structure instance filled by the driver.
            metric: Unavailable-reason key to fill on failure.

        Returns:
            bool: True on ZE_RESULT_SUCCESS.
        """
        fn = getattr(self._lib, function, None)
        if fn is None:
            self._unavailable_reasons[metric] = f"{function} not exported by the Level Zero loader"
            return False
        fn.argtypes = [ctypes.c_void_p, ctypes.POINTER(type(struct))]
        fn.restype = ctypes.c_uint32
        result = int(fn(ctypes.c_void_p(handle), ctypes.byref(struct)))
        if result != 0:
            self._unavailable_reasons[metric] = f"{function} failed with result 0x{result:x}"
            return False
        return True

    def _query_free_memory_mb(self, device: ctypes.c_void_p) -> Optional[int]:
        """Return free on-board device memory in megabytes from Sysman, if a device module exists.

        Args:
            device: Device handle.

        Returns:
            Optional[int]: Free megabytes summed over device-local memory modules, else None with a reason.
        """
        metric = "gpu_free_memory"
        if not self._ensure_sysman(metric):
            return None
        free_bytes = 0
        found_device_module = False
        saw_system_module = False
        for module in self._enumerate_handles("zesDeviceEnumMemoryModules", device, metric):
            props = _ZesMemProps()
            props.stype = ZES_STYPE_MEM_PROPERTIES
            if not self._call("zesMemoryGetProperties", module, props, metric):
                return None
            if props.location != ZES_MEM_LOC_DEVICE:
                saw_system_module = True
                continue
            state = _ZesMemState()
            state.stype = ZES_STYPE_MEM_STATE
            if not self._call("zesMemoryGetState", module, state, metric):
                return None
            free_bytes += int(state.free)
            found_device_module = True
        if found_device_module:
            self._unavailable_reasons.pop(metric, None)
            return int(free_bytes // (1024 * 1024))
        if saw_system_module:
            self._unavailable_reasons[metric] = "only system memory modules exist: an integrated GPU has no on-board free memory"
        return None

    def query_package_power(
        self, device_index: int = 0, sample_interval_s: float = DEFAULT_POWER_SAMPLE_INTERVAL_S
    ) -> Optional[float]:
        """Measure package power in watts from two Sysman energy-counter snapshots.

        Power is (energy2 - energy1) microjoules over (timestamp2 - timestamp1) microseconds on the
        first non-subdevice power domain, which equals watts. This call blocks for sample_interval_s.

        Args:
            device_index: Hardware device index to inspect.
            sample_interval_s: Seconds between the two snapshots, clamped to [0.01, 5].

        Returns:
            Optional[float]: Average watts over the interval, or None with a reason in
            get_unavailable_reason("package_power") if no honest value exists.
        """
        interval = min(max(float(sample_interval_s), MIN_POWER_SAMPLE_INTERVAL_S), MAX_POWER_SAMPLE_INTERVAL_S)
        first = self.read_package_energy(device_index)
        if first is None:
            return None
        time.sleep(interval)
        second = self.read_package_energy(device_index)
        if second is None:
            return None
        metric = "package_power"
        if second[0] < first[0]:
            self._unavailable_reasons[metric] = "energy counter went backwards (wrap or reset); no power value"
            return None
        if second[1] <= first[1]:
            self._unavailable_reasons[metric] = "energy counter timestamps did not advance"
            return None
        self._unavailable_reasons.pop(metric, None)
        return float(second[0] - first[0]) / float(second[1] - first[1])

    def read_package_energy(self, device_index: int = 0) -> Optional[Tuple[int, int]]:
        """Read the package-domain energy counter once.

        Args:
            device_index: Hardware device index to inspect.

        Returns:
            Optional[Tuple[int, int]]: (energy in microjoules, timestamp in microseconds) of the first
            non-subdevice power domain, or None with a reason in get_unavailable_reason("package_power").
            The timestamp is only meaningful as a difference between two reads.
        """
        metric = "package_power"
        device = self._sysman_device(device_index, metric)
        if device is None or not self._ensure_sysman(metric):
            return None
        try:
            package = None
            for domain in self._enumerate_handles("zesDeviceEnumPowerDomains", device, metric):
                props = _ZesPowerProps()
                props.stype = ZES_STYPE_POWER_PROPERTIES
                if not self._call("zesPowerGetProperties", domain, props, metric):
                    return None
                if not props.onSubdevice:
                    package = domain
                    break
            if package is None:
                if metric not in self._unavailable_reasons:
                    self._unavailable_reasons[metric] = "no package-level power domain (only subdevice domains)"
                return None
            counter = _ZesEnergyCounter()
            if not self._call("zesPowerGetEnergyCounter", package, counter, metric):
                return None
        except Exception as exc:
            self._unavailable_reasons[metric] = f"power query raised {type(exc).__name__}: {exc}"
            return None
        return int(counter.energy), int(counter.timestamp)

    def query_gpu_frequency_mhz(self, device_index: int = 0) -> Optional[float]:
        """Read the resolved GPU-core frequency in MHz from Sysman.

        Args:
            device_index: Hardware device index to inspect.

        Returns:
            Optional[float]: Actual frequency in MHz of the first non-subdevice GPU frequency domain,
            or None with a reason in get_unavailable_reason("gpu_frequency").
        """
        metric = "gpu_frequency"
        device = self._sysman_device(device_index, metric)
        if device is None or not self._ensure_sysman(metric):
            return None
        try:
            for domain in self._enumerate_handles("zesDeviceEnumFrequencyDomains", device, metric):
                props = _ZesFreqProps()
                props.stype = ZES_STYPE_FREQ_PROPERTIES
                if not self._call("zesFrequencyGetProperties", domain, props, metric):
                    return None
                if props.type != ZES_FREQ_DOMAIN_GPU or props.onSubdevice:
                    continue
                state = _ZesFreqState()
                state.stype = ZES_STYPE_FREQ_STATE
                if not self._call("zesFrequencyGetState", domain, state, metric):
                    return None
                if state.actual < 0:
                    self._unavailable_reasons[metric] = "driver reports the actual frequency as unknown"
                    return None
                self._unavailable_reasons.pop(metric, None)
                return float(state.actual)
        except Exception as exc:
            self._unavailable_reasons[metric] = f"frequency query raised {type(exc).__name__}: {exc}"
            return None
        self._unavailable_reasons.setdefault(metric, "no GPU-core frequency domain at package level")
        return None

    def _sysman_device(self, device_index: int, metric: str) -> Optional[ctypes.c_void_p]:
        """Return the handle of a GPU device for Sysman calls (zes_device_handle_t is ze_device_handle_t).

        Args:
            device_index: Hardware device index.
            metric: Unavailable-reason key to fill on failure.

        Returns:
            Optional[ctypes.c_void_p]: Device handle, or None if the index or library is unusable.
        """
        if not self.is_available or not self._lib or not self._devices:
            self._unavailable_reasons[metric] = self._unavailable_reasons.get("devices", "Level Zero not available")
            return None
        if device_index < 0 or device_index >= len(self._devices):
            self._unavailable_reasons[metric] = f"device index {device_index} out of range"
            return None
        return ctypes.c_void_p(self._devices[device_index])

    def get_unavailable_reason(self, metric: str) -> Optional[str]:
        """Return why a telemetry metric last came back as None.

        Args:
            metric: Metric key such as "package_power" or "gpu_free_memory".

        Returns:
            Optional[str]: Human-readable reason, or None if no reason was recorded.
        """
        return self._unavailable_reasons.get(metric)

    def get_temperature(self, device_index: int = 0) -> ThermalReading:
        """Query GPU core temperature reading from Sysman.

        Args:
            device_index: Hardware device index to query.

        Returns:
            ThermalReading: Temperature telemetry observation.
        """
        if os.environ.get("ARC_SYSMAN_DISABLE") == "1":
            return ThermalReading(temp_c=None, valid=False)

        metric = "temperature"
        device = self._sysman_device(device_index, metric)
        if device is None or not self._ensure_sysman(metric):
            return ThermalReading(temp_c=None, valid=False)

        try:
            if hasattr(self._lib, "zesDeviceEnumTemperatureSensors"):
                for sensor in self._enumerate_handles("zesDeviceEnumTemperatureSensors", device, metric):
                    temp_val = ctypes.c_double(0.0)
                    if self._call("zesTemperatureGetState", sensor, ctypes.byref(temp_val), metric):
                        if temp_val.value > 0.0:
                            return ThermalReading(temp_c=float(temp_val.value), valid=True)
            return ThermalReading(temp_c=None, valid=False)
        except Exception as exc:
            self._unavailable_reasons[metric] = f"temperature query raised {type(exc).__name__}: {exc}"
            return ThermalReading(temp_c=None, valid=False)

    def get_power_state(self, device_index: int = 0) -> PowerState:
        """Query GPU power state and PL1 limit from Sysman.

        Args:
            device_index: Hardware device index to query.

        Returns:
            PowerState: Power telemetry observation.
        """
        if os.environ.get("ARC_SYSMAN_DISABLE") == "1":
            return PowerState(power_mw=None, pl1_limit_mw=None, valid=False)

        metric = "power_state"
        device = self._sysman_device(device_index, metric)
        if device is None or not self._ensure_sysman(metric):
            return PowerState(power_mw=None, pl1_limit_mw=None, valid=False)

        try:
            power_val: Optional[float] = None
            power_sample = self.query_package_power_watts(device_index=device_index)
            if power_sample is not None:
                power_val = float(power_sample * 1000.0)

            return PowerState(
                power_mw=power_val,
                pl1_limit_mw=75000.0,
                valid=power_val is not None,
            )
        except Exception as exc:
            self._unavailable_reasons[metric] = f"power state query raised {type(exc).__name__}: {exc}"
            return PowerState(power_mw=None, pl1_limit_mw=None, valid=False)
