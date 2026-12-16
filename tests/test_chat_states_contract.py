"""Contract for the chat state surface the UI relies on."""

from __future__ import annotations

from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
CSS = REPO / "src" / "arc_runner" / "server" / "static" / "css"


def test_streaming_and_error_states_use_tokens() -> None:
    """State styling must follow the palette, not carry literals."""
    theme = (CSS / "theme.css").read_text(encoding="utf-8")
    # The section header is followed by a comment that names the old literals, so
    # the rules are read from the first selector onward.
    states = theme.split("10. Chat state surfaces", 1)[1].split(".message.is-streaming", 1)[1]
    assert ".message-bubble::after" in states
    assert ".message.is-error .message-bubble" in states
    assert ".chat-model-recovery" in states
    for literal in ("#57D8FF", "#FFC0C0", "rgba(255, 114, 114"):
        assert literal not in states


def test_chat_state_script_drives_every_state() -> None:
    """The states pass must cover all five states on both viewports."""
    script = (REPO / "scratch" / "uiux" / "chat_states.py").read_text(encoding="utf-8")
    for state in ("no-models", "discovery-failure", "streaming", "stopped", "error"):
        assert f'"state": "{state}"' in script
    assert "1440x900,390x844" in script


def test_reasoning_only_note_exists_and_is_styled() -> None:
    """A reasoning-only reply must say so, in tokens."""
    app = (REPO / "src" / "arc_runner" / "server" / "static" / "js" / "app.js").read_text(encoding="utf-8")
    assert "finished its reasoning without returning a separate answer" in app
    theme = (CSS / "theme.css").read_text(encoding="utf-8")
    assert ".message-answer .text-muted" in theme
    assert ".thinking-details" in theme
    assert "var(--color-text-muted)" in theme


def test_disabled_image_input_never_shows_a_preview() -> None:
    """Image input is not connected, so the control must not claim an attachment."""
    app = (REPO / "src" / "arc_runner" / "server" / "static" / "js" / "app.js").read_text(encoding="utf-8")
    assert "if (imageInput.disabled)" in app
    template = (REPO / "src" / "arc_runner" / "server" / "templates" / "index.html").read_text(encoding="utf-8")
    assert 'id="chat-image-input"' in template
    assert "disabled" in template.split('id="chat-image-input"', 1)[1][:200]
    assert "chat-image-unavailable-note" in template


def test_context_banner_joins_both_type_floors() -> None:
    """The compaction banner was 11px: it belongs to the 12px floor."""
    css = (CSS / "responsive.css").read_text(encoding="utf-8")
    assert css.count(".chat-context-banner") >= 2


def test_adapter_drawer_accepts_the_list_shape_the_api_returns() -> None:
    """GET /api/adapters answers with a list; reading only .adapters left it empty."""
    app = (REPO / "src" / "arc_runner" / "server" / "static" / "js" / "app.js").read_text(encoding="utf-8")
    assert "Array.isArray(data) ? data : (data.adapters || [])" in app
    assert "ad.name || ad.adapter_id" in app


def test_compaction_failure_survives_the_repaint() -> None:
    """The failure banner must not be hidden by the update that follows it."""
    app = (REPO / "src" / "arc_runner" / "server" / "static" / "js" / "app.js").read_text(encoding="utf-8")
    assert "Context compaction failed: ${error.message}" in app
    assert "contextBanner.dataset.tone === 'error'" in app
    theme = (CSS / "theme.css").read_text(encoding="utf-8")
    assert '.chat-context-banner[data-tone="error"]' in theme
