"""Environment pre-flight checks for `arc-runner doctor`.

Every check reports a status, the value it observed and, when something is wrong, one
remediation line. Nothing is guessed: a value that cannot be read is reported as unknown.
"""

from dataclasses import dataclass, field
import importlib.metadata as metadata
import os
import platform
import re
import sys
from typing import Any, Dict, List, Optional

from arc_runner.utils.dll_loader import (
    _shadows_system_loader,
    discover_intel_driver_store_paths,
    discover_openvino_runtime_paths,
)

OK = "ok"
WARN = "warn"
FAIL = "fail"
UNKNOWN = "unknown"

_REQUIRED_MINOR = re.compile(r"~=\s*(\d+)\.(\d+)")
_AUTO = object()


@dataclass
class CheckResult:
    """One pre-flight observation.

    Attributes:
        name: Stable identifier used by --json consumers.
        status: One of ok, warn, fail, unknown.
        detail: What was observed, in plain words.
        value: Machine-readable observation, or None when it could not be read.
        fix: Remediation line, empty when the check passed.
    """

    name: str
    status: str
    detail: str
    value: Any = None
    fix: str = ""


@dataclass
class DoctorReport:
    """Full pre-flight report.

    Attributes:
        results: Every check, in display order.
        platform: platform.platform() string.
        python: Running interpreter version.
        arc_runner: Package version under test.
    """

    results: List[CheckResult] = field(default_factory=list)
    platform: str = ""
    python: str = ""
    arc_runner: str = ""

    @property
    def counts(self) -> Dict[str, int]:
        """Count results by status.

        Returns:
            Dict[str, int]: Status to count, always containing ok/warn/fail/unknown.
        """
        counts = {OK: 0, WARN: 0, FAIL: 0, UNKNOWN: 0}
        for result in self.results:
            counts[result.status] = counts.get(result.status, 0) + 1
        return counts

    @property
    def exit_code(self) -> int:
        """Return a process exit code: 1 when any check failed, else 0."""
        return 1 if self.counts[FAIL] else 0

    def as_dict(self) -> Dict[str, Any]:
        """Render the report as a JSON-serialisable dictionary.

        Returns:
            Dict[str, Any]: The report with per-check records and totals.
        """
        return {
            "schema": "doctor.v1",
            "arc_runner": self.arc_runner,
            "python": self.python,
            "platform": self.platform,
            "counts": self.counts,
            "checks": [
                {"name": r.name, "status": r.status, "detail": r.detail, "value": r.value, "fix": r.fix}
                for r in self.results
            ],
        }


def _version(name: str) -> Optional[str]:
    """Read an installed distribution version without importing it.

    Args:
        name: Distribution name, for example "openvino-genai".

    Returns:
        Optional[str]: The version string, or None when the distribution is absent.
    """
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def _major_minor(version: str) -> Optional[tuple]:
    """Extract the (major, minor) pair from a version string.

    Args:
        version: Version text such as "2026.4.1".

    Returns:
        Optional[tuple]: (major, minor), or None when the text does not start with two numbers.
    """
    match = re.match(r"(\d+)\.(\d+)", version.strip())
    if match is None:
        return None
    return int(match.group(1)), int(match.group(2))


def _openvino_genai_runtime_version() -> Optional[str]:
    """Read the version the importable openvino_genai runtime reports about itself.

    The patched Intel Arc wheel is built from a newer runtime than the version recorded in its
    `dist-info` metadata, so the only honest source for the runtime series is
    `openvino_genai.__version__`.

    Returns:
        Optional[str]: The runtime version string, or None when the module cannot be imported
            or does not report one.
    """
    try:
        import openvino_genai
    except (ImportError, OSError):
        return None
    version = getattr(openvino_genai, "__version__", None)
    return version if isinstance(version, str) and version.strip() else None


def check_python() -> CheckResult:
    """Check the interpreter meets the project's floor of Python 3.10.

    Returns:
        CheckResult: The observation.
    """
    version = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    if sys.version_info[:2] < (3, 10):
        return CheckResult("python", FAIL, f"Python {version} is below the 3.10 floor", version, "Install Python 3.10 or newer")
    return CheckResult("python", OK, f"Python {version}", version)


def check_openvino_versions(
    openvino_version: Any = _AUTO,
    genai_version: Any = _AUTO,
    tokenizers_version: Any = _AUTO,
    runtime_version: Any = _AUTO,
) -> CheckResult:
    """Check that the OpenVINO runtime and its GenAI wheels share one release series.

    The GenAI wheel is built against one minor version of the runtime. A newer runtime that pip
    installs on its own makes `import openvino_genai` fail with
    "DLL load failed ... The specified procedure could not be found", which this project cannot
    fix from Python, so it is reported before a model load.

    A wheel whose `dist-info` metadata trails its own runtime is not that failure. When the
    distribution version and the runtime series disagree, the live `openvino_genai.__version__`
    is the authority: a runtime on the same series as `openvino` is reported as a warning about
    stale metadata, and only a genuinely skewed series is reported as a failure.

    Args:
        openvino_version: Runtime version; read from the installed distribution when omitted.
            Pass None to assert that the distribution is missing.
        genai_version: GenAI version; same rule.
        tokenizers_version: Tokenizers version; same rule.
        runtime_version: Version reported by the importable openvino_genai module; read from the
            module when omitted, and treated as unavailable when None.

    Returns:
        CheckResult: The observation.
    """
    runtime = _version("openvino") if openvino_version is _AUTO else openvino_version
    genai = _version("openvino-genai") if genai_version is _AUTO else genai_version
    tokens = _version("openvino-tokenizers") if tokenizers_version is _AUTO else tokenizers_version
    value = {"openvino": runtime, "openvino_genai": genai, "openvino_tokenizers": tokens}
    missing = [name for name, version in (("openvino", runtime), ("openvino-genai", genai), ("openvino-tokenizers", tokens)) if version is None]
    if missing:
        return CheckResult(
            "openvino_versions",
            FAIL,
            "missing distribution(s): " + ", ".join(missing),
            value,
            'Install the runtime: pip install -e ".[dev]"',
        )
    runtime_pair = _major_minor(runtime or "")
    genai_pair = _major_minor(genai or "")
    if runtime_pair is None or genai_pair is None:
        return CheckResult("openvino_versions", UNKNOWN, "versions are not of the form 2026.4.1", value)
    if runtime_pair != genai_pair:
        live_runtime = _openvino_genai_runtime_version() if runtime_version is _AUTO else runtime_version
        live_pair = _major_minor(live_runtime or "")
        if live_pair is not None and live_pair == runtime_pair:
            value["openvino_genai_runtime"] = live_runtime
            return CheckResult(
                "openvino_versions",
                WARN,
                f"openvino {runtime} matches the live openvino_genai runtime {live_runtime}, "
                f"but the openvino-genai dist-info metadata reports {genai}",
                value,
                "No action while openvino_genai imports: this wheel's dist-info records the upstream "
                "build it was cut from, not the runtime it ships",
            )
        return CheckResult(
            "openvino_versions",
            FAIL,
            f"openvino {runtime} does not match openvino-genai {genai}",
            value,
            f"Pin the runtime to the GenAI series: pip install \"openvino=={genai}\"",
        )
    return CheckResult("openvino_versions", OK, f"openvino {runtime} matches openvino-genai {genai}", value)


def check_genai_import(importer: Any = None) -> CheckResult:
    """Import openvino_genai and explain a loader failure instead of echoing a bare WinError.

    Args:
        importer: Callable returning the module; importlib.import_module is used when omitted.

    Returns:
        CheckResult: The observation.
    """
    if importer is None:
        def importer() -> Any:  # type: ignore[misc]
            import openvino_genai

            return openvino_genai

    try:
        module = importer()
    except (ImportError, OSError) as exc:
        return CheckResult(
            "openvino_genai_import",
            FAIL,
            f"import failed: {type(exc).__name__}: {exc}",
            str(exc),
            'Reinstall one matching pair: pip install "openvino==<openvino-genai version>" openvino-genai openvino-tokenizers',
        )
    version = getattr(module, "__version__", None)
    return CheckResult("openvino_genai_import", OK, "openvino_genai imports", version)


def check_dll_search_path(driver_store_paths: Optional[List[str]] = None) -> CheckResult:
    """Report whether DriverStore copies of ze_loader.dll would shadow the system loader.

    Windows keeps every installed driver package under DriverStore, so several ze_loader.dll
    copies coexist. Registering one of those directories as a DLL directory makes ctypes resolve
    a stale loader whose zeInit throws or blocks, so those directories are deliberately skipped.

    Args:
        driver_store_paths: Candidate directories; discovered from disk when omitted.

    Returns:
        CheckResult: The observation.
    """
    paths = discover_intel_driver_store_paths() if driver_store_paths is None else driver_store_paths
    if platform.system() != "Windows":
        return CheckResult("dll_search_path", OK, "not Windows; DriverStore shadowing does not apply", [])
    shadowing = [path for path in paths if _shadows_system_loader(path)]
    openvino_paths = discover_openvino_runtime_paths()
    value = {"skipped": shadowing, "openvino_dirs": openvino_paths}
    if shadowing:
        return CheckResult(
            "dll_search_path",
            OK,
            f"{len(shadowing)} stale DriverStore cop{'y' if len(shadowing) == 1 else 'ies'} of ze_loader.dll skipped; the System32 loader is used",
            value,
        )
    return CheckResult("dll_search_path", OK, "no DriverStore copy shadows the system Level Zero loader", value)


def check_level_zero(probe: Any = None) -> CheckResult:
    """Report whether Level Zero Sysman can be initialised and how many GPU devices it sees.

    Args:
        probe: Callable returning a LevelZeroSysman instance; the real one is used when omitted.

    Returns:
        CheckResult: The observation.
    """
    if probe is None:
        def probe() -> Any:
            from arc_runner.devices.sysman import LevelZeroSysman

            return LevelZeroSysman()

    try:
        sysman = probe()
    except Exception as exc:  # noqa: BLE001 - a probe failure is the observation
        return CheckResult(
            "level_zero",
            FAIL,
            f"Sysman probe raised {type(exc).__name__}: {exc}",
            None,
            "Install or repair the Intel graphics driver, then run: python scripts/probe_hardware.py",
        )
    if not getattr(sysman, "is_available", False):
        reason = getattr(sysman, "_unavailable_reasons", {}) or {}
        return CheckResult(
            "level_zero",
            WARN,
            "Level Zero loader not available; telemetry and native memory queries fall back to Python",
            reason,
            "Install the Intel graphics driver for Arc telemetry; inference through OpenVINO GPU still works",
        )
    devices = list(getattr(sysman, "_devices", []))
    if not devices:
        return CheckResult(
            "level_zero",
            WARN,
            "Level Zero is loaded but exposes no GPU device",
            {"devices": 0},
            "Check that the Arc driver is installed and the GPU is not disabled in Device Manager",
        )
    return CheckResult("level_zero", OK, f"Level Zero exposes {len(devices)} GPU device(s)", {"devices": len(devices)})


def check_devices(detector: Any = None) -> CheckResult:
    """Report the accelerators OpenVINO can see.

    Args:
        detector: Callable returning a SystemTopology; DeviceDetector().detect_topology() is used when omitted.

    Returns:
        CheckResult: The observation.
    """
    if detector is None:
        def detector() -> Any:
            from arc_runner.devices.detector import DeviceDetector

            return DeviceDetector().detect_topology()

    try:
        topology = detector()
    except Exception as exc:  # noqa: BLE001 - a probe failure is the observation
        return CheckResult("devices", FAIL, f"device detection raised {type(exc).__name__}: {exc}", None, "Run: arc-runner devices")
    devices = getattr(topology, "devices", []) or []
    names = [f"{getattr(d, 'device_id', '?')} {getattr(d, 'full_name', '?')}".strip() for d in devices]
    if not devices:
        return CheckResult("devices", WARN, "OpenVINO reported no devices", names, "Run: arc-runner devices --json")
    accelerators = [n for n in names if not n.upper().startswith("CPU")]
    status = OK if accelerators else WARN
    detail = f"{len(devices)} device(s): " + ", ".join(names)
    fix = "" if accelerators else "Only the CPU is visible; install the Intel GPU/NPU driver to use Arc silicon"
    return CheckResult("devices", status, detail, names, fix)


def check_model_directory(model_dir: Optional[str] = None) -> CheckResult:
    """Report whether the model directory exists and holds any OpenVINO IR model.

    Args:
        model_dir: Directory to inspect; the project's default provider output is used when omitted.

    Returns:
        CheckResult: The observation.
    """
    if model_dir is None:
        from arc_runner.core.model_paths import ModelPathProvider

        model_dir = str(ModelPathProvider.get_default_models_dir())
    path = os.path.abspath(model_dir)
    if not os.path.isdir(path):
        return CheckResult("models", WARN, f"{path} does not exist yet", path, "Run: arc-runner pull <model>")
    found = sorted(
        name
        for name in os.listdir(path)
        if os.path.isfile(os.path.join(path, name, "openvino_model.xml")) or os.path.isfile(os.path.join(path, name, "openvino_language_model.xml"))
    )
    if not found:
        return CheckResult("models", WARN, f"no OpenVINO IR model under {path}", path, "Run: arc-runner pull qwen-2.5-1.5b")
    return CheckResult("models", OK, f"{len(found)} model(s) under {path}", found)


def run_checks(checks: Optional[List[Any]] = None) -> DoctorReport:
    """Run the pre-flight checks in display order.

    Args:
        checks: Callables returning CheckResult; the standard set is used when omitted.

    Returns:
        DoctorReport: The collected report.
    """
    from arc_runner import __version__

    selected = checks if checks is not None else [
        check_python,
        check_openvino_versions,
        check_genai_import,
        check_dll_search_path,
        check_level_zero,
        check_devices,
        check_model_directory,
    ]
    report = DoctorReport(platform=platform.platform(), python=sys.version.split()[0], arc_runner=__version__)
    for check in selected:
        result = check()
        report.results.append(result)
    return report
