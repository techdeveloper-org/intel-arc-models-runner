"""Cross-tier regression matrix: every viewport, every palette.

Runs the same invariants the tier audits check, once per theme, so a palette that
breaks a layout cannot hide behind a palette that does not.

Checks per route:
    overflow   document scrolls sideways
    spill      visible element past the viewport
    tap        target under the Fitts minimum for that input class
    tiny       text under 12px (eyebrows and SVG labels excluded)
    overlap    two leaf text blocks on top of each other, outside scroll containers
    palette    the requested theme is the one rendered, no legacy accent survives,
               and a screen stays inside a small colour vocabulary
    errors     uncaught page errors

Usage:
    python scripts/tier_matrix.py                 # every viewport x every theme
    python scripts/tier_matrix.py --themes arc    # one palette
    python scripts/tier_matrix.py --tiers desktop,ultra
"""

from __future__ import annotations

import argparse
import json
import threading
import time
import urllib.request
from pathlib import Path

import uvicorn
from playwright.sync_api import sync_playwright

from arc_runner.server.app import create_app

PORT = 8830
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
TIERS = {
    "mobile": [(320, 568), (360, 800), (390, 844), (414, 896)],
    "tablet": [(600, 960), (768, 1024), (820, 1180), (834, 1112)],
    "desktop": [(1024, 768), (1280, 800), (1366, 768), (1440, 900)],
    "ultra": [(1920, 1080), (2560, 1440)],
}
THEMES = ("arc", "iris", "ember", "mint")
TOUCH_MIN = 44
MOUSE_MIN = 32
COLOUR_BUDGET = 14

CHECK_JS = """
(tapMin) => {
  const vw = window.innerWidth;
  const pane = document.querySelector('.tab-pane.active') || document.body;
  const visible = (el) => {
    const c = getComputedStyle(el);
    if (c.display === 'none' || c.visibility === 'hidden') return false;
    const r = el.getBoundingClientRect();
    return r.width > 0 && r.height > 0;
  };
  const name = (el) => el.tagName.toLowerCase()
    + (el.id ? '#' + el.id : '')
    + (el.className && typeof el.className === 'string'
        ? '.' + el.className.trim().split(/\\s+/).slice(0, 2).join('.') : '');
  const scroller = (el) => {
    let node = el.parentElement;
    while (node && node !== document.body) {
      const ox = getComputedStyle(node).overflowX;
      if (ox === 'auto' || ox === 'scroll') return true;
      node = node.parentElement;
    }
    return false;
  };
  const inScroller = (el) => {
    let node = el.parentElement;
    while (node && node !== document.body) {
      const oy = getComputedStyle(node).overflowY;
      if (oy === 'auto' || oy === 'scroll') return true;
      node = node.parentElement;
    }
    return false;
  };

  const all = [...pane.querySelectorAll('*')].filter(visible);
  const spill = [], tiny = [];
  for (const el of all) {
    const r = el.getBoundingClientRect();
    if ((r.right > vw + 2 || r.left < -2) && !scroller(el)) spill.push(name(el));
    if ((el.textContent || '').trim() && el.children.length === 0) {
      const c = getComputedStyle(el);
      const eyebrow = el.matches('.page-eyebrow, .card-eyebrow, .section-eyebrow, .eyebrow');
      if (parseFloat(c.fontSize) < 12 && !el.ownerSVGElement && !eyebrow) tiny.push(name(el));
    }
  }

  const tap = [];
  for (const el of pane.querySelectorAll('button, a, select, input, textarea, [role="button"], label.checkbox-inline')) {
    if (!visible(el) || el.disabled) continue;
    const r = el.getBoundingClientRect();
    if (el.type === 'checkbox' || el.type === 'radio') {
      const lab = el.closest('label');
      const lr = lab ? lab.getBoundingClientRect() : r;
      if (lr.height < tapMin) tap.push(name(el));
      continue;
    }
    if (r.height < tapMin || r.width < tapMin) tap.push(name(el));
  }

  const leaves = [...pane.querySelectorAll('*')].filter((el) => visible(el)
    && el.children.length === 0 && (el.textContent || '').trim() && !inScroller(el));
  const overlap = [];
  for (let i = 0; i < leaves.length; i += 1) {
    const a = leaves[i].getBoundingClientRect();
    for (let j = i + 1; j < leaves.length; j += 1) {
      const b = leaves[j].getBoundingClientRect();
      const ox = Math.min(a.right, b.right) - Math.max(a.left, b.left);
      const oy = Math.min(a.bottom, b.bottom) - Math.max(a.top, b.top);
      if (ox > 6 && oy > 6) overlap.push(name(leaves[i]) + ' / ' + name(leaves[j]));
    }
  }

  const legacy = ['rgba(0, 199, 253, 0.2)', 'rgba(0, 113, 197, 0.2)', 'rgb(139, 92, 246)',
    'rgb(16, 185, 129)', 'rgb(0, 199, 253)'];
  const seen = new Set();
  const legacyHits = [];
  for (const el of all) {
    const c = getComputedStyle(el);
    if ((el.textContent || '').trim()) seen.add(c.color);
    if (c.backgroundColor !== 'rgba(0, 0, 0, 0)') seen.add(c.backgroundColor);
    if (legacy.includes(c.color) || legacy.includes(c.backgroundColor)) legacyHits.push(name(el));
  }

  const uniq = (list) => [...new Set(list)].slice(0, 4);
  return {
    overflow: Math.max(0, document.documentElement.scrollWidth - document.documentElement.clientWidth),
    spill: uniq(spill), tiny: uniq(tiny), tap: uniq(tap), overlap: uniq(overlap),
    legacy: uniq(legacyHits), distinct: seen.size,
    theme: document.documentElement.getAttribute('data-theme') || 'arc',
    accent: getComputedStyle(document.documentElement).getPropertyValue('--color-accent-arc').trim(),
  };
}
"""


def serve() -> None:
    """Run the studio in a daemon thread and wait for health."""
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


def main() -> None:
    """Run the matrix and print a per-tier, per-theme summary plus any failure."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--themes", default=",".join(THEMES))
    parser.add_argument("--tiers", default=",".join(TIERS))
    parser.add_argument("--json", default="scratch/uiux/tier_matrix.json")
    args = parser.parse_args()

    themes = [t.strip() for t in args.themes.split(",") if t.strip()]
    viewports = [v for tier in args.tiers.split(",") if tier.strip() for v in TIERS[tier.strip()]]

    serve()
    results: list[dict] = []
    failures = 0

    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        for theme in themes:
            accents = set()
            for width, height in viewports:
                touch = width < 1024
                tap_min = TOUCH_MIN if touch else MOUSE_MIN
                context = browser.new_context(
                    viewport={"width": width, "height": height},
                    is_mobile=touch,
                    has_touch=touch,
                    device_scale_factor=2 if touch else 1,
                )
                context.add_init_script(
                    "try { window.localStorage.setItem('arc-runner-theme', '"
                    + theme
                    + "'); } catch (e) {}"
                )
                for route in ROUTES:
                    page = context.new_page()
                    errors: list[str] = []
                    page.on("pageerror", lambda exc: errors.append(str(exc).split("\n")[0][:100]))
                    page.goto(f"http://127.0.0.1:{PORT}{route}", wait_until="networkidle")
                    page.wait_for_timeout(600)
                    data = page.evaluate(CHECK_JS, tap_min)
                    page.close()

                    problems: list[str] = []
                    if data["overflow"] > 0:
                        problems.append(f"overflow {data['overflow']}px")
                    for key in ("spill", "tiny", "tap", "overlap", "legacy"):
                        for item in data[key]:
                            problems.append(f"{key}: {item}")
                    if data["theme"] != theme:
                        problems.append(f"theme: rendered {data['theme']}")
                    if data["distinct"] > COLOUR_BUDGET:
                        problems.append(f"palette: {data['distinct']} distinct colours")
                    problems.extend(f"error: {msg}" for msg in errors[:1])

                    accents.add(data["accent"])
                    results.append(
                        {
                            "theme": theme,
                            "viewport": f"{width}x{height}",
                            "route": route,
                            "problems": problems,
                        }
                    )
                    if problems:
                        failures += len(problems)
                        print(f"{width}x{height} {theme:5} {route:16} {len(problems)} issue(s)")
                        for problem in problems:
                            print(f"           - {problem}")
                context.close()
            print(f"theme {theme:5} accents rendered: {sorted(accents)}")
        browser.close()

    out = Path(args.json)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\ncombinations: {len(viewports)} viewports x {len(themes)} themes x {len(ROUTES)} routes")
    print(f"checks: {len(results)}")
    print(f"issues: {failures}")
    print(f"report: {out}")


if __name__ == "__main__":
    main()
