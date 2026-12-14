"""Unit tests for the arc-runner doctor pre-flight checks."""

import sys

import pytest

from arc_runner.cli import doctor


def test_check_python_reports_the_running_interpreter() -> None:
    """The interpreter check names the version it actually runs on."""
    result = doctor.check_python()
    assert result.status == doctor.OK
    assert f"{sys.version_info.major}.{sys.version_info.minor}" in result.detail


def test_check_openvino_versions_matching_series_passes() -> None:
    """One release series for runtime and GenAI wheels is the supported state."""
    result = doctor.check_openvino_versions("2026.4.1", "2026.4.1.0", "2026.4.1.0")
    assert result.status == doctor.OK


def test_check_openvino_versions_skewed_series_fails_with_the_pin_command() -> None:
    """A newer runtime installed by pip breaks the GenAI DLL and must be reported as a failure."""
    result = doctor.check_openvino_versions("2026.5.0", "2026.4.1.0", "2026.4.1.0", "2026.4.1.0")
    assert result.status == doctor.FAIL
    assert "openvino==2026.4.1.0" in result.fix


def test_check_openvino_versions_missing_distribution_fails() -> None:
    """An absent wheel is a failure with an install command, not an exception."""
    result = doctor.check_openvino_versions("2026.4.1", None, "2026.4.1.0")
    assert result.status == doctor.FAIL
    assert "openvino-genai" in result.detail


def test_check_openvino_versions_patched_runtime_series_warns() -> None:
    """A patched wheel whose runtime matches openvino warns about stale dist-info metadata."""
    result = doctor.check_openvino_versions("2026.5.0", "2026.4.1.0", "2026.4.1.0", "2026.5.0.0-23-6f5124dc062")
    assert result.status == doctor.WARN
    assert result.value["openvino_genai_runtime"] == "2026.5.0.0-23-6f5124dc062"


def test_check_openvino_versions_unreadable_runtime_fails() -> None:
    """Without a readable runtime version a skewed distribution series still fails."""
    result = doctor.check_openvino_versions("2026.5.0", "2026.4.1.0", "2026.4.1.0", None)
    assert result.status == doctor.FAIL
    assert "openvino==2026.4.1.0" in result.fix


def test_check_openvino_versions_unparseable_version_is_unknown() -> None:
    """Version text that is not numeric is unknown rather than a false pass."""
    result = doctor.check_openvino_versions("nightly", "nightly", "nightly")
    assert result.status == doctor.UNKNOWN


def test_check_genai_import_loader_error_becomes_a_reinstall_hint() -> None:
    """The Windows DLL error is translated into the command that fixes it."""
    def failing_importer() -> object:
        raise ImportError("DLL load failed while importing py_openvino_genai: The specified procedure could not be found.")

    result = doctor.check_genai_import(failing_importer)
    assert result.status == doctor.FAIL
    assert "DLL load failed" in result.detail
    assert "pip install" in result.fix


def test_check_genai_import_success_is_ok() -> None:
    """A successful import passes and reports the module version."""
    class Module:
        __version__ = "2026.4.1.0"

    result = doctor.check_genai_import(lambda: Module())
    assert result.status == doctor.OK
    assert result.value == "2026.4.1.0"


def test_check_level_zero_without_devices_warns_instead_of_failing() -> None:
    """A loaded loader with no GPU is a warning: CPU and NPU inference still work."""
    class Sysman:
        is_available = True
        _devices: list = []
        _unavailable_reasons: dict = {"devices": "no GPU device found"}

    result = doctor.check_level_zero(lambda: Sysman())
    assert result.status == doctor.WARN
    assert "no GPU device" in result.detail or result.value == {"devices": 0}


def test_check_level_zero_reports_device_count() -> None:
    """Each visible GPU device is counted."""
    class Sysman:
        is_available = True
        _devices = [1, 2]

    result = doctor.check_level_zero(lambda: Sysman())
    assert result.status == doctor.OK
    assert result.value == {"devices": 2}


def test_check_level_zero_probe_exception_is_a_failure_with_a_command() -> None:
    """A probe that raises is reported with the command that gathers the same facts."""
    def failing_probe() -> object:
        raise OSError("ze_loader.dll missing")

    result = doctor.check_level_zero(failing_probe)
    assert result.status == doctor.FAIL
    assert "probe_hardware.py" in result.fix


def test_check_devices_marks_cpu_only_as_a_warning() -> None:
    """A CPU-only machine passes inference but is a warning for this project."""
    class Device:
        device_id = "CPU"
        full_name = "Intel Core Ultra"

    class Topology:
        devices = [Device()]

    result = doctor.check_devices(lambda: Topology())
    assert result.status == doctor.WARN
    assert "CPU" in result.detail


def test_check_devices_with_gpu_is_ok() -> None:
    """A GPU next to the CPU satisfies the accelerator check."""
    class Device:
        def __init__(self, device_id: str, full_name: str) -> None:
            self.device_id = device_id
            self.full_name = full_name

    class Topology:
        devices = [Device("CPU", "Core Ultra"), Device("GPU.0", "Arc Graphics")]

    result = doctor.check_devices(lambda: Topology())
    assert result.status == doctor.OK
    assert result.value == ["CPU Core Ultra", "GPU.0 Arc Graphics"]


def test_check_model_directory_missing_directory_warns(tmp_path) -> None:
    """An absent model directory points at the pull command."""
    result = doctor.check_model_directory(str(tmp_path / "absent"))
    assert result.status == doctor.WARN
    assert "arc-runner pull" in result.fix


def test_check_model_directory_lists_ir_models(tmp_path) -> None:
    """Only directories holding an OpenVINO IR file count as models."""
    model = tmp_path / "qwen-2.5-1.5b"
    model.mkdir()
    (model / "openvino_model.xml").write_text("<xml/>", encoding="utf-8")
    (tmp_path / "not-a-model").mkdir()
    result = doctor.check_model_directory(str(tmp_path))
    assert result.status == doctor.OK
    assert result.value == ["qwen-2.5-1.5b"]


def test_run_checks_reports_counts_and_exit_code() -> None:
    """Failures drive a non-zero exit code and are counted per status."""
    report = doctor.run_checks(
        [
            lambda: doctor.CheckResult("a", doctor.OK, "fine"),
            lambda: doctor.CheckResult("b", doctor.WARN, "watch"),
            lambda: doctor.CheckResult("c", doctor.FAIL, "broken", None, "fix it"),
        ]
    )
    assert report.counts[doctor.OK] == 1
    assert report.counts[doctor.WARN] == 1
    assert report.counts[doctor.FAIL] == 1
    assert report.exit_code == 1


def test_run_checks_without_failures_exits_zero() -> None:
    """Warnings alone are not a failure."""
    report = doctor.run_checks([lambda: doctor.CheckResult("b", doctor.WARN, "watch")])
    assert report.exit_code == 0


def test_report_as_dict_is_json_serialisable_and_ordered() -> None:
    """The JSON form keeps the check order so logs diff cleanly."""
    report = doctor.run_checks(
        [
            lambda: doctor.CheckResult("first", doctor.OK, "one"),
            lambda: doctor.CheckResult("second", doctor.FAIL, "two", None, "three"),
        ]
    )
    payload = report.as_dict()
    assert [item["name"] for item in payload["checks"]] == ["first", "second"]
    assert payload["schema"] == "doctor.v1"
    assert payload["counts"]["fail"] == 1


@pytest.mark.parametrize("status", [doctor.OK, doctor.WARN, doctor.FAIL, doctor.UNKNOWN])
def test_counts_always_contains_every_status(status: str) -> None:
    """A status with no checks still appears in the counts with zero."""
    report = doctor.run_checks([lambda: doctor.CheckResult("only", status, "detail")])
    assert report.counts[status] == 1
    assert all(name in report.counts for name in (doctor.OK, doctor.WARN, doctor.FAIL, doctor.UNKNOWN))
