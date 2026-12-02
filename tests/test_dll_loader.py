"""Unit tests for Windows DLL pre-flight loader.

Validates driver discovery, runtime path extraction, and safe os.add_dll_directory
registration in accordance with Rule 41 testing standards.
"""

import os
import platform
import unittest.mock as mock
from typing import List

import pytest

from arc_runner.utils.dll_loader import (
    discover_intel_driver_store_paths,
    discover_openvino_runtime_paths,
    initialize_windows_dll_environment,
)


def test_discover_openvino_runtime_paths_returns_existing_directories() -> None:
    """Verify that OpenVINO runtime discovery identifies existing directories on disk."""
    paths: List[str] = discover_openvino_runtime_paths()
    assert isinstance(paths, list)
    for path in paths:
        assert os.path.isdir(path)


def test_discover_intel_driver_store_paths_on_windows() -> None:
    """Verify that DriverStore scanner returns a list of strings without raising errors."""
    paths: List[str] = discover_intel_driver_store_paths()
    assert isinstance(paths, list)
    if platform.system() == "Windows":
        for path in paths:
            assert isinstance(path, str)


def test_discover_intel_driver_store_paths_on_non_windows() -> None:
    """Verify that DriverStore scanner returns empty list on non-Windows platforms."""
    with mock.patch("platform.system", return_value="Linux"):
        paths: List[str] = discover_intel_driver_store_paths()
        assert paths == []


def test_initialize_windows_dll_environment_execution() -> None:
    """Verify that initialize_windows_dll_environment runs without unhandled exceptions."""
    registered: List[str] = initialize_windows_dll_environment()
    assert isinstance(registered, list)


def test_initialize_windows_dll_environment_on_linux() -> None:
    """Verify that environment initialization safely no-ops on Linux."""
    with mock.patch("platform.system", return_value="Linux"):
        registered: List[str] = initialize_windows_dll_environment()
        assert registered == []


def test_initialize_windows_dll_environment_handles_os_error() -> None:
    """Verify that os.add_dll_directory exceptions are caught and suppressed."""
    if not hasattr(os, "add_dll_directory"):
        pytest.skip("os.add_dll_directory not supported on this platform")

    with mock.patch("os.add_dll_directory", side_effect=OSError("Invalid path")):
        registered: List[str] = initialize_windows_dll_environment()
        assert registered == []


def test_initialize_windows_dll_environment_skips_driver_store_dirs_shadowing_the_system_loader(tmp_path) -> None:
    """A DriverStore copy of ze_loader.dll must not shadow the System32 loader.

    Windows keeps every installed driver package under DriverStore, so several ze_loader.dll
    copies exist side by side. Registering one of those directories as a DLL directory made
    ctypes resolve a stale loader whose zeInit threw a C++ exception (Windows 0xe06d7363) or
    blocked, which is how scripts/probe_hardware.py came to time out after 60 s.
    """
    if platform.system() != "Windows":
        pytest.skip("DriverStore shadowing is a Windows-only concern")
    from arc_runner.utils import dll_loader

    stale = tmp_path / "iigd_dch.inf_amd64_deadbeef"
    stale.mkdir()
    (stale / "ze_loader.dll").write_bytes(b"stale")
    clean = tmp_path / "npu.inf_amd64_feedface"
    clean.mkdir()
    (clean / "npu_driver.dll").write_bytes(b"driver")
    registered: List[str] = []
    with mock.patch.object(dll_loader, "discover_intel_driver_store_paths", return_value=[str(stale), str(clean)]):
        with mock.patch.object(dll_loader, "discover_openvino_runtime_paths", return_value=[]):
            with mock.patch.object(dll_loader, "_system_level_zero_loader_present", return_value=True):
                with mock.patch("os.add_dll_directory", side_effect=lambda value: registered.append(value)):
                    initialize_windows_dll_environment()
    assert str(stale) not in registered
    assert str(clean) in registered


def test_initialize_windows_dll_environment_keeps_driver_store_loader_when_system_one_is_absent(tmp_path) -> None:
    """Without a system-level loader the DriverStore copy is the only one left, so it is registered."""
    if platform.system() != "Windows":
        pytest.skip("DriverStore fallback is a Windows-only concern")
    from arc_runner.utils import dll_loader

    store = tmp_path / "iigd_dch.inf_amd64_deadbeef"
    store.mkdir()
    (store / "ze_loader.dll").write_bytes(b"only copy")
    registered: List[str] = []
    with mock.patch.object(dll_loader, "discover_intel_driver_store_paths", return_value=[str(store)]):
        with mock.patch.object(dll_loader, "discover_openvino_runtime_paths", return_value=[]):
            with mock.patch.object(dll_loader, "_system_level_zero_loader_present", return_value=False):
                with mock.patch("os.add_dll_directory", side_effect=lambda value: registered.append(value)):
                    initialize_windows_dll_environment()
    assert str(store) in registered
