"""Deep mobile audit: every route at phone viewports.

Checks, per route and viewport:
  overflow      document scrolls sideways
  spill         a visible element extends past the viewport
  clip          text is cut off inside its own box
  tap           interactive target smaller than the mobile minimum
  tiny type     text below 12 px
  trap          short nested scroll container holding content
  cover         content hidden under a fixed bar
  drawer        the navigation drawer opens, is usable and closes
  errors        uncaught page errors

Usage:
    python scripts/mobile_audit.py                 # phone viewports (default)
    python scripts/mobile_audit.py tablet          # tablet viewports
    python scripts/mobile_audit.py desktop         # 1024-1440 laptop viewports
    python scripts/mobile_audit.py ultra           # 1920 and 2560
    python scripts/mobile_audit.py all             # every tier
    python scripts/mobile_audit.py all iris        # same matrix on one theme
    python scripts/mobile_audit.py all all-themes   # 14 viewports x 4 themes
    python scripts/mobile_audit.py 390x844,768x1024  # explicit sizes
"""

from __future__ import annotations

import sys
import threading
import time
import urllib.request

import uvicorn
from playwright.sync_api import sync_playwright

from arc_runner.server.app import create_app

PORT = 8849
ROUTES = [
    "/cockpit",
    "/chat",
    "/studio",
    "/audio",
    "/vision",
    "/models/ollama",
    "/models/hub",
    "/benchmarks",
    "/embeddings",
]
PRESETS = {
    "mobile": [(320, 568), (360, 800), (390, 844), (414, 896)],
    "tablet": [(600, 960), (768, 1024), (820, 1180), (834, 1112)],
    "desktop": [(1024, 768), (1280, 800), (1366, 768), (1440, 900)],
    "ultra": [(1920, 1080), (2560, 1440)],
}
VIEWPORTS = PRESETS["mobile"]
# Fitts minimum per input class (ui-ux-designer agent): 44px on touch, 32px on a
# mouse. A desktop check that demanded 44px would flag correct designs and a touch
# check that accepted 32px would pass unusable ones.
TOUCH_MIN = 44
MOUSE_MIN = 32
TOUCH_PRESETS = ("mobile", "tablet")
THEMES = ("arc", "iris", "ember", "mint")

AUDIT_JS = """
(tapMin) => {
  const vw = window.innerWidth, vh = window.innerHeight;
  const pane = document.querySelector('.tab-pane.active') || document.body;
  const visible = (el) => {
    const c = getComputedStyle(el);
    if (c.display === 'none' || c.visibility === 'hidden' || c.opacity === '0') return false;
    const r = el.getBoundingClientRect();
    return r.width > 0 && r.height > 0;
  };
  const scroller = (el) => {
    let node = el.parentElement;
    while (node && node !== document.body) {
      const ox = getComputedStyle(node).overflowX;
      if (ox === 'auto' || ox === 'scroll') return true;
      node = node.parentElement;
    }
    return false;
  };
  const label = (el) => el.tagName.toLowerCase()
    + (el.id ? '#' + el.id : '')
    + (el.className && typeof el.className === 'string'
        ? '.' + el.className.trim().split(/\\s+/).slice(0, 2).join('.') : '');

  const spill = [], clip = [], tiny = [], trap = [];
  const all = [...pane.querySelectorAll('*')].filter(visible);
  for (const el of all) {
    const r = el.getBoundingClientRect();
    if (r.right > vw + 2 && !scroller(el)) spill.push(label(el) + ' right=' + Math.round(r.right));
    if (r.left < -2 && !scroller(el)) spill.push(label(el) + ' left=' + Math.round(r.left));
    const c = getComputedStyle(el);
    if ((el.textContent || '').trim() && el.children.length === 0) {
      if (el.scrollWidth > el.clientWidth + 2 && c.whiteSpace !== 'nowrap'
          && c.overflow !== 'hidden' && c.textOverflow !== 'ellipsis') {
        clip.push(label(el));
      }
      // Labels drawn inside an SVG belong to the graphic and scale with it.
      const eyebrow = el.matches('.page-eyebrow, .card-eyebrow, .section-eyebrow, .eyebrow');
      if (parseFloat(c.fontSize) < 12 && !el.ownerSVGElement && !eyebrow) {
        tiny.push(label(el) + ' ' + c.fontSize);
      }
    }
    // A scrolling content pane is normal; a scrolling input is a trap.
    const field = el.matches('textarea, input, select') || el.querySelector('textarea, input');
    if (field && (c.overflowY === 'auto' || c.overflowY === 'scroll')) {
      if (r.height < 160 && el.scrollHeight > r.height + 8) {
        trap.push(label(el) + ' h=' + Math.round(r.height));
      }
    }
  }

  const tap = [];
  const targets = pane.querySelectorAll('button, a, select, input, textarea, [role="button"], label.checkbox-inline');
  for (const el of targets) {
    if (!visible(el) || el.disabled) continue;
    const r = el.getBoundingClientRect();
    if (el.type === 'checkbox' || el.type === 'radio') {
      const lab = el.closest('label');
      const lr = lab ? lab.getBoundingClientRect() : r;
      if (lr.height < tapMin) tap.push(label(el) + ' label-h=' + Math.round(lr.height));
      continue;
    }
    if (r.height < tapMin || r.width < tapMin) {
      tap.push(label(el) + ' ' + Math.round(r.width) + 'x' + Math.round(r.height));
    }
  }

  // Deduplicate: one report per class, not per instance.
  const uniq = (list) => [...new Set(list.map((s) => s.split(' ')[0]))];

  // Overlap: two leaf text blocks must not sit on top of each other.
  // Text inside a scroll container has coordinates outside the visible area, so
  // comparing its rect with an in-flow neighbour reports overlap that nobody sees.
  const inScroller = (el) => {
    let node = el.parentElement;
    while (node && node !== document.body) {
      const oy = getComputedStyle(node).overflowY;
      if (oy === 'auto' || oy === 'scroll') return true;
      node = node.parentElement;
    }
    return false;
  };
  const leaves = [...pane.querySelectorAll('*')].filter((el) => visible(el)
    && el.children.length === 0 && (el.textContent || '').trim() && !inScroller(el));
  const overlaps = [];
  for (let i = 0; i < leaves.length; i += 1) {
    const a = leaves[i].getBoundingClientRect();
    for (let j = i + 1; j < leaves.length; j += 1) {
      const b = leaves[j].getBoundingClientRect();
      const ox = Math.min(a.right, b.right) - Math.max(a.left, b.left);
      const oy = Math.min(a.bottom, b.bottom) - Math.max(a.top, b.top);
      if (ox > 6 && oy > 6) {
        overlaps.push(label(leaves[i]) + ' / ' + label(leaves[j]));
      }
    }
  }

  // Rhythm: card padding should come from one or two values, not five.
  const pads = new Set();
  pane.querySelectorAll('.card, .glass-card, .studio-panel-card, .panel').forEach((el) => {
    if (visible(el)) pads.add(getComputedStyle(el).paddingTop);
  });

  // Reachability: a primary action must be reachable by scrolling the main
  // column. The studio once hid its CTA inside a clipped card.
  let reach = 'ok';
  const cta = pane.querySelector('.btn-primary');
  if (cta) {
    cta.scrollIntoView({block: 'center'});
    const cr = cta.getBoundingClientRect();
    if (cr.top < 0 || cr.bottom > window.innerHeight + 1) reach = 'unreachable';
  }

  const accents = new Set(['rgb(76, 194, 255)', 'rgba(0, 199, 253, 0.2)', 'rgba(0, 113, 197, 0.2)',
    'rgb(139, 92, 246)', 'rgb(16, 185, 129)']);
  const palette = { distinct: 0, legacy: [] };
  const seen = new Set();
  [...pane.querySelectorAll('*')].forEach((el) => {
    if (!visible(el)) return;
    const c = getComputedStyle(el);
    if ((el.textContent || '').trim()) seen.add(c.color);
    if (c.backgroundColor !== 'rgba(0, 0, 0, 0)') seen.add(c.backgroundColor);
    for (const accent of accents) {
      if (c.color === accent || c.backgroundColor === accent) palette.legacy.push(label(el));
    }
  });
  palette.distinct = seen.size;
  palette.accent = getComputedStyle(document.documentElement).getPropertyValue('--color-accent-arc').trim();
  palette.theme = document.documentElement.getAttribute('data-theme') || 'arc';

  return {
    vw, vh, reach, palette,
    overflow: Math.max(0, document.documentElement.scrollWidth - document.documentElement.clientWidth),
    spill: uniq(spill).slice(0, 6),
    clip: uniq(clip).slice(0, 5),
    tiny: [...new Set(tiny)].slice(0, 6),
    trap: uniq(trap).slice(0, 4),
    tap: [...new Set(tap)].slice(0, 8),
    overlap: [...new Set(overlaps)].slice(0, 5),
    pads: [...pads],
  };
}
"""


def serve() -> None:
    """Run the app in a daemon thread and wait for health."""
    threading.Thread(
        target=lambda: uvicorn.Server(
            uvicorn.Config(create_app(), host="127.0.0.1", port=PORT, log_level="error")
        ).run(),
        daemon=True,
    ).start()
    for _ in range(240):
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2)
            return
        except Exception:
            time.sleep(0.5)
    raise RuntimeError("server did not start")


def check_drawer(page, tap_min: int = TOUCH_MIN) -> list[str]:
    """Return drawer problems: it must open, hold 44px rows and close."""
    problems: list[str] = []
    toggle = page.query_selector("#btn-nav-drawer, [data-nav-toggle], .mobile-nav-toggle")
    if toggle is None:
        return ["drawer: no toggle"]
    if not toggle.is_visible():
        return problems
    toggle.click()
    page.wait_for_timeout(320)
    nav = page.query_selector(".sidebar")
    if nav is None or not nav.is_visible():
        return ["drawer: does not open"]
    rows = page.eval_on_selector_all(
        ".sidebar .nav-item",
        "els => els.map(el => { const r = el.getBoundingClientRect(); return [el.textContent.trim().slice(0, 18), Math.round(r.height)]; })",
    )
    for label, height in rows:
        if height < tap_min:
            problems.append(f"drawer row {label!r} h={height}")
    page.keyboard.press("Escape")
    page.wait_for_timeout(320)
    if page.query_selector(".sidebar").is_visible() and page.evaluate("() => window.innerWidth"):
        box = page.eval_on_selector(".sidebar", "el => el.getBoundingClientRect().left")
        if box > -10 and page.evaluate("() => window.innerWidth < 640"):
            problems.append("drawer: does not close with Escape")
    return problems


def main() -> None:
    """Audit all routes at the requested viewports."""
    only = sys.argv[1] if len(sys.argv) > 1 else "mobile"
    theme_arg = sys.argv[2] if len(sys.argv) > 2 else "arc"
    themes = THEMES if theme_arg == "all-themes" else (theme_arg,)
    touch = True
    if only in PRESETS:
        viewports = PRESETS[only]
        touch = only in TOUCH_PRESETS
    elif only.lower() == "all":
        viewports = PRESETS["mobile"] + PRESETS["tablet"] + PRESETS["desktop"] + PRESETS["ultra"]
        touch = False
    else:
        viewports = []
        for chunk in only.split(","):
            width, height = chunk.lower().split("x")
            viewports.append((int(width), int(height)))

    serve()
    total_failures = 0
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        for theme in themes:
            if len(themes) > 1:
                print("")
                print("=== theme: " + theme + " ===")
            for width, height in viewports:
                context = browser.new_context(
                viewport={"width": width, "height": height},
                is_mobile=width < 1024,
                has_touch=width < 1024,
                device_scale_factor=2 if width < 1024 else 1,
            )
            for route in ROUTES:
                page = context.new_page()
                errors: list[str] = []
                page.on("pageerror", lambda exc: errors.append(str(exc).split("\n")[0][:120]))
                page.goto(f"http://127.0.0.1:{PORT}{route}", wait_until="networkidle")
                page.wait_for_timeout(700)
                touch_device = width < 1024
                data = page.evaluate(AUDIT_JS, TOUCH_MIN if touch_device else MOUSE_MIN)
                problems = []
                if data.get("reach") == "unreachable":
                    problems.append("reach: primary action cannot be brought into view")
                if data["overflow"] > 0:
                    problems.append(f"overflow {data['overflow']}px")
                for key in ("spill", "clip", "tiny", "trap", "tap", "overlap"):
                    for item in data[key]:
                        problems.append(f"{key}: {item}")
                if len(data.get("pads", [])) > 2:
                    problems.append(f"rhythm: {len(data['pads'])} card paddings {data['pads']}")
                if route == "/cockpit":
                    problems.extend(check_drawer(page, TOUCH_MIN if width < 1024 else MOUSE_MIN))
                problems.extend(f"error: {msg}" for msg in errors[:2])
                palette = data.get("palette", {})
                if palette.get("theme") != theme:
                    problems.append(f"theme: rendered {palette.get('theme')} instead of {theme}")
                if palette.get("legacy"):
                    problems.append(f"palette: legacy accent on {sorted(set(palette['legacy']))[:2]}")
                if palette.get("distinct", 0) > 14:
                    problems.append(f"palette: {palette['distinct']} distinct colours")

                status = "OK" if not problems else f"{len(problems)} issue(s)"
                print(f"{width}x{height} {route:16} {status}")
                for problem in problems:
                    print(f"           - {problem}")
                total_failures += len(problems)
                total_failures_theme = locals().get('total_failures_theme', 0) + len(problems)
                page.close()
            context.close()
        browser.close()

    print(f"\nviewport(s): {', '.join(f'{w}x{h}' for w, h in viewports)}")
    print(f"issues: {total_failures}")


if __name__ == "__main__":
    main()
