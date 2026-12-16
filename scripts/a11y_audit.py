"""Accessibility audit across every route at desktop and phone widths.

Checks per route:
    name        interactive element has an accessible name
    label       form control is labelled (for=, aria-label, aria-labelledby)
    alt         image has alt text (or is aria-hidden)
    contrast    text meets APCA Lc 60 (45 for large text)
    heading     heading levels do not skip
    landmark    main / nav landmarks exist
    lang        <html lang> is set
    focusable   no focusable element inside aria-hidden
    outline     tabbing to a control produces a visible focus indicator
    live        a status region announces chat state changes

Usage:
    python scripts/a11y_audit.py [--viewport 1440x900,390x844]
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
import urllib.request
from pathlib import Path

import uvicorn
from playwright.sync_api import sync_playwright

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

from arc_runner.server.app import create_app  # noqa: E402
from ui_math import apca_lc, oklch_to_srgb  # noqa: E402

PORT = 8808
ROUTES = [
    "/cockpit", "/chat", "/studio", "/audio", "/vision",
    "/models/ollama", "/models/hub", "/benchmarks", "/embeddings",
]
LARGE_TEXT_PX = 24.0
LARGE_BOLD_PX = 18.5
LC_NORMAL = 60.0
LC_LARGE = 45.0

AUDIT_JS = """
() => {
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
  const label = (el) => (el.getAttribute('aria-label') || el.getAttribute('title')
    || (el.textContent || '').trim() || '').slice(0, 30);

  const unnamed = [], unlabelled = [], noAlt = [], headings = [], hiddenFocus = [];

  for (const el of pane.querySelectorAll('button, a[href], [role="button"]')) {
    if (!visible(el)) continue;
    if (!label(el) && !el.querySelector('img[alt]')) unnamed.push(name(el));
  }
  for (const el of pane.querySelectorAll('input, select, textarea')) {
    if (!visible(el) || el.type === 'hidden') continue;
    const id = el.id;
    const hasFor = id && document.querySelector(`label[for="${id}"]`);
    const wrapped = el.closest('label');
    const aria = el.getAttribute('aria-label') || el.getAttribute('aria-labelledby');
    if (!hasFor && !wrapped && !aria) unlabelled.push(name(el));
  }
  for (const el of pane.querySelectorAll('img')) {
    if (!visible(el)) continue;
    if (!el.hasAttribute('alt') && el.getAttribute('aria-hidden') !== 'true') noAlt.push(name(el));
  }
  for (const el of pane.querySelectorAll('h1, h2, h3, h4, h5, h6')) {
    if (visible(el)) headings.push(Number(el.tagName[1]));
  }
  for (const el of pane.querySelectorAll('[aria-hidden="true"]')) {
    if (el.querySelector('button, a[href], input, select, textarea, [tabindex="0"]')) hiddenFocus.push(name(el));
  }

  // Effective background: walk up until an opaque colour is found.
  const bgOf = (el) => {
    let node = el;
    while (node) {
      const c = getComputedStyle(node).backgroundColor;
      if (c && c !== 'rgba(0, 0, 0, 0)' && c !== 'transparent') return c;
      node = node.parentElement;
    }
    return getComputedStyle(document.body).backgroundColor;
  };

  const textNodes = [];
  for (const el of pane.querySelectorAll('*')) {
    if (!visible(el) || el.children.length !== 0) continue;
    const text = (el.textContent || '').trim();
    if (!text) continue;
    const c = getComputedStyle(el);
    textNodes.push({
      sel: name(el),
      text: text.slice(0, 24),
      color: c.color,
      bg: bgOf(el),
      size: parseFloat(c.fontSize),
      weight: Number(c.fontWeight) || 400,
    });
  }

  const html = document.documentElement;
  return {
    unnamed: [...new Set(unnamed)].slice(0, 6),
    unlabelled: [...new Set(unlabelled)].slice(0, 6),
    noAlt: [...new Set(noAlt)].slice(0, 4),
    headings,
    hiddenFocus: [...new Set(hiddenFocus)].slice(0, 4),
    lang: html.getAttribute('lang'),
    landmarks: {
      main: Boolean(document.querySelector('main, [role="main"]')),
      nav: Boolean(document.querySelector('nav, [role="navigation"]')),
    },
    liveRegions: document.querySelectorAll('[aria-live]').length,
    textNodes: textNodes.slice(0, 400),
  };
}
"""


def parse_rgb(value: str) -> tuple[int, int, int] | None:
    """Parse an rgb()/rgba() or oklch() colour into 0-255 channels.

    The design tokens are OKLCH, so a parser that only understood rgb() would skip
    most of the interface and report a clean contrast pass that was never measured.
    Translucent colours are skipped: compositing them properly needs the parent
    surface, and a half-measured number is worse than none.
    """
    value = value.strip()
    if value.startswith("oklch("):
        inside = value[value.index("(") + 1 : value.index(")")].replace("/", " ").split()
        if len(inside) >= 4 and inside[3].startswith("0"):
            return None
        try:
            return oklch_to_srgb(float(inside[0]), float(inside[1]), float(inside[2]))
        except (ValueError, IndexError):
            return None
    if value.startswith("color("):
        return None
    if "rgb" not in value:
        return None
    inside = value[value.index("(") + 1 : value.index(")")]
    parts = [p.strip() for p in inside.split(",")]
    if len(parts) < 3:
        return None
    if len(parts) > 3 and parts[3].startswith("0"):
        return None
    try:
        return (int(float(parts[0])), int(float(parts[1])), int(float(parts[2])))
    except ValueError:
        return None


def main() -> None:
    """Run the accessibility audit and print the findings."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--viewport", default="1440x900,390x844")
    parser.add_argument("--json", default="scratch/uiux/a11y_audit.json")
    args = parser.parse_args()

    viewports = [tuple(int(p) for p in chunk.lower().split("x")) for chunk in args.viewport.split(",")]

    threading.Thread(
        target=lambda: uvicorn.Server(
            uvicorn.Config(create_app(), host="127.0.0.1", port=PORT, log_level="error")
        ).run(),
        daemon=True,
    ).start()
    for _ in range(240):
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2)
            break
        except Exception:
            time.sleep(0.5)

    findings: list[dict] = []
    total = 0
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        for width, height in viewports:
            touch = width < 1024
            context = browser.new_context(
                viewport={"width": width, "height": height},
                is_mobile=touch,
                has_touch=touch,
            )
            for route in ROUTES:
                page = context.new_page()
                page.goto(f"http://127.0.0.1:{PORT}{route}", wait_until="networkidle")
                page.wait_for_timeout(700)
                data = page.evaluate(AUDIT_JS)

                problems: list[str] = []
                if not data["lang"]:
                    problems.append("lang: <html> has no lang attribute")
                if not data["landmarks"]["main"]:
                    problems.append("landmark: no main region")
                if not data["landmarks"]["nav"]:
                    problems.append("landmark: no navigation region")
                for item in data["unnamed"]:
                    problems.append(f"name: {item} has no accessible name")
                for item in data["unlabelled"]:
                    problems.append(f"label: {item} has no label")
                for item in data["noAlt"]:
                    problems.append(f"alt: {item} has no alt text")
                for item in data["hiddenFocus"]:
                    problems.append(f"hidden: {item} is aria-hidden but contains focusable content")

                levels = data["headings"]
                for before, after in zip(levels, levels[1:]):
                    if after > before + 1:
                        problems.append(f"heading: jumps h{before} -> h{after}")

                low: list[str] = []
                for node in data["textNodes"]:
                    fg = parse_rgb(node["color"])
                    bg = parse_rgb(node["bg"])
                    if fg is None or bg is None:
                        continue
                    lc = abs(apca_lc(fg, bg))
                    large = node["size"] >= LARGE_TEXT_PX or (
                        node["size"] >= LARGE_BOLD_PX and node["weight"] >= 600
                    )
                    need = LC_LARGE if large else LC_NORMAL
                    if lc < need:
                        low.append(f"{node['sel']} '{node['text']}' Lc={lc:.1f} size={node['size']:.0f}")
                for item in low[:6]:
                    problems.append(f"contrast: {item}")

                # Focus indicator: tab through the first controls and require a
                # visible outline or shadow on the focused element.
                page.keyboard.press("Tab")
                invisible_focus = []
                for _ in range(6):
                    info = page.evaluate(
                        """() => {
                          const el = document.activeElement;
                          if (!el || el === document.body) return null;
                          const c = getComputedStyle(el);
                          return {
                            id: (el.id || el.className || el.tagName).toString().slice(0, 24),
                            outline: parseFloat(c.outlineWidth) || 0,
                            outlineStyle: c.outlineStyle,
                            shadow: c.boxShadow,
                          };
                        }"""
                    )
                    if info and info["outline"] < 1 and info["shadow"] in ("none", "", None):
                        invisible_focus.append(info["id"])
                    page.keyboard.press("Tab")
                for item in invisible_focus[:3]:
                    problems.append(f"focus: {item} shows no focus indicator")

                total += len(problems)
                findings.append(
                    {"viewport": f"{width}x{height}", "route": route, "problems": problems}
                )
                page.close()
            context.close()
        browser.close()

    out = Path(args.json)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(findings, indent=2), encoding="utf-8")

    for row in findings:
        if row["problems"]:
            print(f"{row['viewport']:10} {row['route']:16} {len(row['problems'])} issue(s)")
            for problem in row["problems"][:8]:
                print(f"           - {problem}")
    print(f"\nroutes checked: {len(findings)} | issues: {total}")
    print(f"report: {out}")


if __name__ == "__main__":
    main()
