"""No-fake-data guards for the studio.

The rule the owner set: every figure shown is either measured or an explicit
"no data". These tests pin the three places that used to lie:

1. the top-bar Server / Model chips were static text ("OK", "Ready") that no
   request ever updated;
2. the batch cockpit defaulted a missing utilisation field to 0.0 and rendered
   a confident 0%;
3. the Model Hub listed catalogue models with no indication of which ones are
   actually installed on this machine.
"""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STATIC = ROOT / "src" / "arc_runner" / "server" / "static"
TEMPLATE = ROOT / "src" / "arc_runner" / "server" / "templates" / "index.html"


def _app_js() -> str:
    return (STATIC / "js" / "app.js").read_text(encoding="utf-8")


def test_header_chips_are_driven_by_real_endpoints() -> None:
    """Server and model chips must be written from /health and /api/tags."""
    js = _app_js()
    assert "initHeaderStatus" in js, "no header status poller"
    block = js.split("function initHeaderStatus", 1)[1].split("function formatMetric", 1)[0]
    assert "/health" in block, "server chip is not backed by /health"
    assert "/api/tags" in block, "model chip is not backed by the model inventory"
    assert "header-server-status" in block
    assert "header-model-chip" in block


def test_header_chip_markup_does_not_promise_a_state_before_measuring() -> None:
    """The shipped markup may not assert 'OK' or 'Ready' before any request."""
    html = TEMPLATE.read_text(encoding="utf-8")
    assert re.search(r'id="header-server-status">[^<]*(checking|unknown|--)[^<]*<', html)
    assert re.search(r'id="header-model-chip">[^<]*(unknown|no model|--)[^<]*<', html)


def test_batch_cockpit_reports_missing_telemetry_instead_of_zero() -> None:
    """A payload without a utilisation number must not render as 0%."""
    js = _app_js()
    block = js.split("function updateBatchUI", 1)[1].split("function ", 1)[0]
    assert "0.0" not in block.split("utilPct", 1)[1].split(";", 1)[0], "utilisation still defaults to zero"
    assert "no data" in block.lower() or "unavailable" in block.lower()


def test_batch_poll_failure_is_surfaced() -> None:
    """A failed poll marks the batch card unavailable rather than staying silent."""
    js = _app_js()
    block = js.split("async function fetchBatchTelemetry", 1)[1].split("function updateBatchUI", 1)[0]
    assert "catch" in block
    assert "unavailable" in block.lower() or "no data" in block.lower()


def test_model_hub_rows_state_real_installation_availability() -> None:
    """Hub rows carry an availability marker sourced from /api/tags."""
    js = _app_js()
    assert "hub-row-availability" in js
    assert "not installed" in js
    assert "unknown" in js
    block = js.split("async function initModelHub", 1)[1].split("window.pullModel", 1)[0]
    assert "/api/tags" in block, "hub availability is not sourced from the model inventory"


def test_output_panels_state_no_data_instead_of_promising_content() -> None:
    """Every output panel must say "No ... yet" before a run produces data."""
    html = TEMPLATE.read_text(encoding="utf-8")
    for marker in (
        "No transcription yet",
        "No image yet",
        "No video yet",
        "No run yet",
        "No result yet",
        "No telemetry yet",
    ):
        assert marker in html, f"missing explicit empty state: {marker}"
    # no panel may keep the old vague promise wording
    for banned in ("will appear here", "will render directly", "will display after pipeline run"):
        assert banned not in html, f"vague placeholder still shipped: {banned}"
