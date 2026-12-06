"""Red-first tests verifying install.ps1 wires custom techdeveloper-org OpenVINO release wheels."""

from __future__ import annotations

from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent.parent
INSTALL_PS1 = REPO_ROOT / "install.ps1"

EXPECTED_URLS = (
    "https://github.com/techdeveloper-org/openvino/releases/download/v2026.5.0-arc.2/openvino-2026.5.0-21-cp313-cp313-win_amd64.whl",
    "https://github.com/techdeveloper-org/openvino.genai/releases/download/v2026.5.0.0-arc.1/openvino_genai-2026.5.0.0-cp313-cp313-win_amd64.whl",
    "https://github.com/techdeveloper-org/openvino.genai/releases/download/v2026.5.0.0-arc.1/openvino_tokenizers-2026.5.0.0-py3-none-win_amd64.whl",
)


def test_install_ps1_is_utf8_without_bom() -> None:
    """Verify install.ps1 is UTF-8 encoded without a BOM."""
    raw = INSTALL_PS1.read_bytes()
    assert not raw.startswith(b"\xef\xbb\xbf")
    raw.decode("utf-8")


def test_install_ps1_installs_custom_release_wheels_on_py313() -> None:
    """Verify install.ps1 wires all three techdeveloper-org release wheels with PyPI opt-out."""
    text = INSTALL_PS1.read_text(encoding="utf-8")
    for url in EXPECTED_URLS:
        assert url in text, f"Missing custom wheel URL in install.ps1: {url}"
    assert "ARC_USE_PYPI_OPENVINO" in text
    assert "--force-reinstall" in text
    assert "--no-deps" in text
