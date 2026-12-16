"""Regression guards for the Arc Runner application shell (chrome + tokens).

Covers four defects found while rebuilding the studio chrome:

1. ``style.css`` consumed ``--font-family-sans``/``--font-family-mono`` which
   no stylesheet ever defined, so every screen rendered in the browser's
   default serif face and the loaded webfont never applied.
2. ``/audio`` and ``/vision`` were served by the SPA but missing from the
   route table, so the server rendered neither nav item nor tab as active.
3. The shell assets (``shell.css``, ``shell.js``, palette, toast stack) must
   ship with the template or the chrome silently degrades.
4. The shell stylesheet must stay token-only: no hex/rgb/hsl colour literals.
"""

from __future__ import annotations

import re
from pathlib import Path

from fastapi.testclient import TestClient
import pytest

from arc_runner.server.app import create_app
from arc_runner.server.model_manager import ModelManager

STATIC_DIR = Path(__file__).resolve().parents[1] / "src" / "arc_runner" / "server" / "static"
TEMPLATE_DIR = Path(__file__).resolve().parents[1] / "src" / "arc_runner" / "server" / "templates"
REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture()
def client(tmp_path: Path) -> TestClient:
    """Create a TestClient with an isolated, empty model directory."""
    return TestClient(create_app(model_manager=ModelManager(model_dirs=[tmp_path]), debug=True))


def test_design_tokens_define_font_family_aliases_style_css_consumes() -> None:
    """style.css resolves its font stacks through tokens, never to serif fallback."""
    style_css = (STATIC_DIR / "css" / "style.css").read_text(encoding="utf-8")
    tokens_css = (STATIC_DIR / "css" / "tokens.css").read_text(encoding="utf-8")

    consumed = set(re.findall(r"var\((--font-family-[a-z-]+)\)", style_css))
    assert consumed, "style.css no longer references the font family aliases"

    for name in consumed:
        assert re.search(rf"^\s*{re.escape(name)}\s*:", tokens_css, re.MULTILINE), (
            f"{name} is consumed by style.css but never defined in tokens.css"
        )


def test_ui_route_audio_and_vision_mark_own_nav_active(client: TestClient) -> None:
    """Direct navigation to /audio and /vision highlights its own nav item and tab."""
    for path, tab in (("/audio", "tab-audio"), ("/vision", "tab-vision")):
        resp = client.get(path)
        assert resp.status_code == 200
        assert re.search(rf'class="nav-item active" href="{path}"', resp.text), (
            f"{path} did not render its nav item as active"
        )
        assert re.search(rf'<section id="{tab}" class="tab-pane active">', resp.text)


def test_ui_dashboard_serves_shell_chrome_assets(client: TestClient) -> None:
    """The template ships the rail, palette, toast stack and their assets."""
    resp = client.get("/cockpit")
    assert resp.status_code == 200
    for marker in (
        'href="/static/css/shell.css',
        'src="/static/js/shell.js',
        'id="command-palette"',
        'id="btn-command-palette-top"',
        'id="palette-input"',
        'id="toast-stack"',
        'id="breadcrumb-current"',
        'class="cmd-trigger"',
    ):
        assert marker in resp.text, f"shell marker missing from template: {marker}"


def test_shell_stylesheet_is_token_only() -> None:
    """shell.css must not introduce colour literals or off-stack styling."""
    shell_css = (STATIC_DIR / "css" / "shell.css").read_text(encoding="utf-8")
    body = re.sub(r"/\*.*?\*/", "", shell_css, flags=re.DOTALL)
    assert not re.search(r"#[0-9a-fA-F]{3,8}\b", body), "hex colour literal in shell.css"
    assert "rgb(" not in body and "hsl(" not in body, "rgb()/hsl() literal in shell.css"


def test_ui_dashboard_serves_chrome_design_layer(client: TestClient) -> None:
    """The chrome design layer and its eyebrow ship with the template."""
    resp = client.get("/chat")
    assert resp.status_code == 200
    assert 'href="/static/css/chrome.css' in resp.text
    assert 'class="page-eyebrow" id="page-eyebrow"' in resp.text
    # The eyebrow is filled by shell.js from the active nav group, so the
    # server only has to ship the element and the script that syncs it.
    shell_js = (STATIC_DIR / "js" / "shell.js").read_text(encoding="utf-8")
    assert "page-eyebrow" in shell_js and "nav-group-label" in shell_js


def test_design_tokens_expose_unambiguous_spacing_scale() -> None:
    """--sp-N must always mean N px.

    style.css remaps --space-1..6 (--space-4 becomes 24px, --space-2 becomes
    8px). The design layers must therefore read --sp-N, and the token file must
    define that scale, or the chrome silently drifts off the 8-pt grid.
    """
    tokens_css = (STATIC_DIR / "css" / "tokens.css").read_text(encoding="utf-8")
    for px in (2, 4, 8, 12, 16, 24, 32, 48, 96):
        assert re.search(rf"^\s*--sp-{px}:\s*{px}px;", tokens_css, re.MULTILINE), (
            f"--sp-{px} missing or not {px}px in tokens.css"
        )
    for name in ("shell.css", "chrome.css"):
        css = (STATIC_DIR / "css" / name).read_text(encoding="utf-8")
        assert "--space-" not in css, f"{name} reads the remapped --space-* aliases"


def test_chrome_layer_uses_display_and_data_faces() -> None:
    """Chrome typography is the display face for titles and mono for data."""
    tokens_css = (STATIC_DIR / "css" / "tokens.css").read_text(encoding="utf-8")
    chrome_css = (STATIC_DIR / "css" / "chrome.css").read_text(encoding="utf-8")
    assert "--font-family-display:" in tokens_css
    assert "Space Grotesk" in tokens_css
    assert "#page-title" in chrome_css and "var(--font-family-display)" in chrome_css
    assert ".page-eyebrow" in chrome_css and "var(--font-family-mono)" in chrome_css


def test_chrome_typography_matches_derived_modular_scale() -> None:
    """Chrome sizes must equal the derivations in scripts/ui_math.py.

    The values are not eyeballed: base 16px, Major Third ratio 1.25. If a future
    edit changes a size without re-running the derivation, this fails.
    """
    import importlib.util

    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("ui_math", root / "scripts" / "ui_math.py")
    assert spec and spec.loader
    ui_math = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ui_math)

    scale = ui_math.modular_scale()
    expected = {
        "--text-chrome-eyebrow": scale[-2],
        "--text-chrome-nav": scale[-1],
        "--text-chrome-body": scale[0],
        "--text-chrome-title": scale[3],
    }
    tokens_css = (STATIC_DIR / "css" / "tokens.css").read_text(encoding="utf-8")
    for name, px in expected.items():
        match = re.search(rf"^\s*{re.escape(name)}:\s*([0-9.]+)px;", tokens_css, re.MULTILINE)
        assert match, f"{name} missing from tokens.css"
        assert float(match.group(1)) == px, f"{name} is {match.group(1)}px, derivation says {px}px"

    assert re.search(r"^\s*--nav-item-height:\s*40px;", tokens_css, re.MULTILINE)
    assert re.search(r"^\s*--tracking-chrome-title:\s*-0\.035em;", tokens_css, re.MULTILINE)


def test_card_anatomy_matches_derived_spec() -> None:
    """The card's padding, radius, gap and elevation come from the derivation.

    Gestalt proximity needs inner padding above the outer grid gap; the
    elevation ladder is design-tokens-core M3 (umbra + penumbra + ambient), so a
    single-blur shadow or an arbitrary radius is a regression.
    """
    import importlib.util

    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("ui_math", root / "scripts" / "ui_math.py")
    assert spec and spec.loader
    ui_math = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ui_math)
    card = ui_math.card_spec()

    tokens_css = (STATIC_DIR / "css" / "tokens.css").read_text(encoding="utf-8")
    assert re.search(rf"^\s*--card-padding:\s*{int(card['padding_px'])}px;", tokens_css, re.MULTILINE)
    assert re.search(rf"^\s*--card-radius:\s*{card['radius_px']}px;", tokens_css, re.MULTILINE)
    assert re.search(rf"^\s*--card-header-gap:\s*{int(card['header_gap_px'])}px;", tokens_css, re.MULTILINE)
    assert re.search(rf"^\s*--text-card-title:\s*{card['title_size']:g}px;", tokens_css, re.MULTILINE)
    assert re.search(r"^\s*--card-padding-compact:\s*12px;", tokens_css, re.MULTILINE)
    assert card["padding_px"] > card["grid_gap_px"], "inner padding must exceed the outer gap (Gestalt proximity)"

    shell_css = (STATIC_DIR / "css" / "shell.css").read_text(encoding="utf-8")
    card_block = shell_css.split(".glass-card {", 1)[1].split("}", 1)[0]
    assert "padding: var(--card-padding)" in card_block
    assert "border-radius: var(--card-radius)" in card_block
    assert "box-shadow: var(--elevation-1)" in card_block
    hover_block = shell_css.split(".glass-card:hover {", 1)[1].split("}", 1)[0]
    assert "box-shadow: var(--elevation-2)" in hover_block
    assert "--card-header-gap" in shell_css


def test_chat_component_uses_measure_and_touch_tokens() -> None:
    """Chat body measure, composer targets and telemetry figures are token-bound.

    - Reading measure: 66 characters (Bringhurst's ideal line length).
    - Composer controls: 44 px touch target (Fitts: minimum comfortable width).
    - Telemetry ribbon: tabular figures so the numbers stop jittering.
    """
    tokens_css = (STATIC_DIR / "css" / "tokens.css").read_text(encoding="utf-8")
    assert re.search(r"^\s*--measure:\s*66ch;", tokens_css, re.MULTILINE)
    assert re.search(r"^\s*--touch-target:\s*44px;", tokens_css, re.MULTILINE)

    components = STATIC_DIR / "css" / "components.css"
    assert components.exists(), "components.css (chat anatomy) is missing"
    css = components.read_text(encoding="utf-8")

    bubble = css.split(".message-bubble {", 1)[1].split("}", 1)[0]
    assert "max-width: var(--measure)" in bubble

    composer = css.split(".chat-input-row {", 1)[1].split("}", 1)[0]
    assert "border-top: 1px solid" in composer

    assert "min-height: var(--touch-target)" in css.split("#chat-submit", 1)[1].split("}", 1)[0]
    assert "font-variant-numeric: tabular-nums" in css.split(".chat-telemetry-ribbon {", 1)[1].split("}", 1)[0]

    template = (TEMPLATE_DIR / "index.html").read_text(encoding="utf-8")
    assert 'href="/static/css/components.css' in template

    # the desktop header must not expose a second "New chat"; the history panel owns it
    shell_css = (STATIC_DIR / "css" / "shell.css").read_text(encoding="utf-8")
    assert "#btn-chat-new-top" in shell_css and "display: none" in shell_css


def test_data_table_and_hub_rows_share_one_row_anatomy() -> None:
    """Ollama's table and the Hub's list rows use the same measured row grid.

    Row height 44 px (touch/Fitts minimum), header 36 px, 16 px inline padding
    and tabular figures for numeric cells. A row that drifts off this grid reads
    as a different product from the rest of the studio.
    """
    tokens_css = (STATIC_DIR / "css" / "tokens.css").read_text(encoding="utf-8")
    assert re.search(r"^\s*--row-height:\s*44px;", tokens_css, re.MULTILINE)
    assert re.search(r"^\s*--table-head-height:\s*36px;", tokens_css, re.MULTILINE)
    assert re.search(r"^\s*--row-pad-inline:\s*16px;", tokens_css, re.MULTILINE)

    css = (STATIC_DIR / "css" / "components.css").read_text(encoding="utf-8")

    table = css.split(".data-table {", 1)[1].split("}", 1)[0]
    assert "--row-pad-inline" in table or "var(--row-height)" in table or "border-collapse" in table

    head = css.split(".data-table thead th {", 1)[1].split("}", 1)[0]
    assert "height: var(--table-head-height)" in head
    assert "text-transform: uppercase" in head

    body = css.split(".data-table tbody tr {", 1)[1].split("}", 1)[0]
    assert "height: var(--row-height)" in body

    cells = css.split(".data-table tbody td {", 1)[1].split("}", 1)[0]
    assert "padding: 0 var(--row-pad-inline)" in cells

    numeric = css.split(".data-table td.is-numeric,", 1)[1].split("}", 1)[0]
    assert "text-align: right" in numeric
    assert "tabular-nums" in numeric

    hub = css.split(".hub-card {", 1)[1].split("}", 1)[0]
    assert "min-height: var(--row-height)" in hub


def test_studio_wizard_uses_step_tokens_and_pinned_actions() -> None:
    """The three-step wizard reads as a process: numbered steps, one accent, pinned actions."""
    tokens_css = (STATIC_DIR / "css" / "tokens.css").read_text(encoding="utf-8")
    assert re.search(r"^\s*--step-height:\s*32px;", tokens_css, re.MULTILINE)

    css = (STATIC_DIR / "css" / "components.css").read_text(encoding="utf-8")
    pill = css.split(".wizard-pill {", 1)[1].split("}", 1)[0]
    assert "height: var(--step-height)" in pill
    assert "border-radius: var(--radius-pill)" in pill

    active = css.split(".wizard-pill[aria-current=\"step\"] {", 1)[1].split("}", 1)[0]
    assert "var(--color-accent-arc-soft)" in active

    done = css.split(".wizard-pill[data-complete=\"true\"] {", 1)[1].split("}", 1)[0]
    assert "var(--color-accent-emerald)" in done

    shell_css = (STATIC_DIR / "css" / "shell.css").read_text(encoding="utf-8")
    assert "body[data-workspace=\"studio\"] .studio-stage-actions" in shell_css
    assert "position: sticky" in shell_css.split('body[data-workspace="studio"] .studio-stage-actions', 1)[1].split("}", 1)[0]


def test_responsive_layer_declares_four_device_tiers() -> None:
    """The studio must ship one responsive layer with exactly four tiers.

    compact <=639, medium 640-1023, wide 1024-1439, ultra >=1440. A stray
    breakpoint added elsewhere does not replace this contract; it only means the
    page needs a rule in the right tier here.
    """
    css = (STATIC_DIR / "css" / "responsive.css").read_text(encoding="utf-8")
    assert "max-width: 639px" in css
    assert "min-width: 640px) and (max-width: 1023px" in css
    assert "min-width: 1024px) and (max-width: 1439px" in css
    assert "min-width: 1440px" in css
    assert "@media (pointer: coarse)" in css

    template = (TEMPLATE_DIR / "index.html").read_text(encoding="utf-8")
    assert 'href="/static/css/responsive.css' in template
    # responsive.css must load after the component sheets so its tiers win
    assert template.index("responsive.css") > template.index("components.css")


def test_theme_system_offers_four_selectable_palettes() -> None:
    """Four complete palettes, a picker, and a pre-paint restore.

    Every theme must set the canvas, the surface ladder, the text ramp and the
    accent, so switching never leaves a half-themed screen.
    """
    css = (STATIC_DIR / "css" / "theme.css").read_text(encoding="utf-8")

    for theme in ("arc", "iris", "ember", "mint"):
        block = css.split(f'[data-theme="{theme}"]', 1)
        assert len(block) == 2, f"theme {theme} missing"
        body = block[1].split("}", 1)[0]
        for token in (
            "--color-canvas-base",
            "--color-surface-card",
            "--color-text-primary",
            "--color-text-muted",
            "--color-accent-arc",
        ):
            assert token in body, f"{theme} does not set {token}"

    template = (TEMPLATE_DIR / "index.html").read_text(encoding="utf-8")
    assert 'id="theme-picker"' in template
    assert "data-theme-choice" in template
    # theme is restored before first paint, so no flash of the wrong palette
    assert "arc-runner-theme" in template
    assert template.index("arc-runner-theme") < template.index("/static/css/tokens.css")

    js = (STATIC_DIR / "js" / "shell.js").read_text(encoding="utf-8")
    assert "initThemePicker" in js
    assert "arc-runner-theme" in js


def test_template_has_no_inline_style_attributes() -> None:
    """No inline styles in the document, so every screen follows the theme.

    Inline styles cannot be restyled by a palette. The template used 53 of them
    (some carrying #0071C5 / #00C7FD literals), which is why a theme switch left
    patches of the old look behind.
    """
    template = (TEMPLATE_DIR / "index.html").read_text(encoding="utf-8")
    assert 'style="' not in template, "inline style attribute found in index.html"

    css = (STATIC_DIR / "css" / "utilities.css").read_text(encoding="utf-8")
    for literal in ("#0071C5", "#00C7FD", "#00c7fd", "rgba(0,"):
        assert literal not in css
    assert "--color-accent-arc" in css


def test_stylesheets_load_in_cascade_order() -> None:
    """Base, then components, then theme, then the responsive layer last.

    chrome.css used to load after responsive.css, so every mobile rule in the
    responsive layer lost to a desktop-specific rule: the chat suggestions stayed
    32px and the drawer rows 36px on a phone.
    """
    template = (TEMPLATE_DIR / "index.html").read_text(encoding="utf-8")
    order = [
        "tokens.css",
        "style.css",
        "shell.css",
        "components.css",
        "utilities.css",
        "chrome.css",
        "theme.css",
        "responsive.css",
    ]
    positions = [template.index(name) for name in order]
    assert positions == sorted(positions), f"stylesheet order wrong: {order}"


def test_mobile_layer_holds_the_phone_contract() -> None:
    """The compact tier must enforce the four rules the phone audit measures.

    Each rule below was a real defect found by scripts/mobile_audit.py:
    44px targets (Fitts), a 12px type floor, no clipped nested scrollports, and
    a document-level scroll model so the primary action can be reached.
    """
    css = (STATIC_DIR / "css" / "responsive.css").read_text(encoding="utf-8")

    # 44px touch targets, stated as a token and applied to interactive controls.
    assert "--touch-target: 44px" in (STATIC_DIR / "css" / "tokens.css").read_text(encoding="utf-8")
    assert "min-height: var(--touch-target) !important" in css

    # 12px legibility floor for captions, badges and small controls.
    assert "--text-mobile-floor: 12px" in css

    # Phone scroll model: the document scrolls, panes do not clip content.
    assert "min-height: 100dvh !important" in css
    assert "overflow: visible !important" in css

    # Stacked table records must grow with their content.
    assert ".data-table tbody tr {" in css
    assert "height: auto !important" in css

    # Touch tiers: legibility and targets cover tablets too, the phone keeps the
    # stacked layout. Splitting these is what turned 150 tablet defects into 0.
    touch_block = css.split("@media (max-width: 1023px)", 1)[1].split("@media (max-width: 639px)", 1)[0]
    assert "--text-mobile-floor: 12px" in touch_block
    assert "min-height: var(--touch-target) !important" in touch_block
    phone_block = css.split("@media (max-width: 639px)", 1)[1]
    assert ".data-table tbody tr {" in phone_block
    # SVG text belongs to a graphic, not to the body type scale.
    assert "    text {" not in css

    # Studio action bar stays reachable.
    assert ".studio-stage-actions" in css


def test_desktop_tier_uses_mouse_targets_not_touch_targets() -> None:
    """Fitts minimum is 32px for a mouse and 44px for a finger.

    The audit takes the minimum from the viewport width; the desktop stylesheet
    must therefore state 32px rather than inherit the 44px touch rule.
    """
    audit = (REPO_ROOT / "scripts" / "mobile_audit.py").read_text(encoding="utf-8")
    assert "TOUCH_MIN = 44" in audit
    assert "MOUSE_MIN = 32" in audit
    assert '"desktop": [(1024, 768)' in audit
    assert '"ultra": [(1920, 1080)' in audit
    assert "TOUCH_MIN if touch_device else MOUSE_MIN" in audit

    css = (STATIC_DIR / "css" / "responsive.css").read_text(encoding="utf-8")
    desktop = css.split("9. Desktop and ultra", 1)[1]
    assert "min-height: 32px" in desktop
    assert "--text-mobile-floor" not in desktop  # the mouse tier states 12px itself
    ultra = css.split("@media (min-width: 1920px)", 1)[1]
    assert "repeat(3, minmax(0, 1fr))" in ultra


def test_audit_ignores_scrolled_content_and_pane_scrolling() -> None:
    """Two false positives that made the desktop pass noisy.

    Content inside a scroll container has off-screen coordinates, and a pane that
    scrolls is not a trap: only a field the user types into is.
    """
    audit = (REPO_ROOT / "scripts" / "mobile_audit.py").read_text(encoding="utf-8")
    assert "const inScroller = (el) =>" in audit
    assert "!inScroller(el)" in audit
    assert "const field = el.matches('textarea, input, select')" in audit
    assert ".page-eyebrow, .card-eyebrow, .section-eyebrow, .eyebrow" in audit


def test_accessibility_fixes_are_kept() -> None:
    """Muted tone clears Lc 60 on the card surface and controls carry labels."""
    theme = (STATIC_DIR / "css" / "theme.css").read_text(encoding="utf-8")
    assert "--color-text-muted: oklch(0.74 0.018 258)" in theme
    assert "--color-text-muted: oklch(0.745 0.022 288)" in theme
    # Text on an accent fill is the canvas colour, stated as a contrast guarantee.
    assert "color: var(--color-canvas-base) !important;" in theme
    template = (TEMPLATE_DIR / "index.html").read_text(encoding="utf-8")
    for label in ('aria-label="LoRA adapter"', 'aria-label="Benchmark model"',
                  'aria-label="Benchmark device"', 'aria-label="Benchmark runs"'):
        assert label in template
    audit = (REPO_ROOT / "scripts" / "a11y_audit.py").read_text(encoding="utf-8")
    assert "oklch_to_srgb" in audit
    assert "shows no focus indicator" in audit
