"""End-to-end device audit across every route and every device tier.

Tiers (documented in docs/uiux/RESPONSIVE.md):
  compact  360x800, 390x844   phone
  medium   768x1024, 834x1112 tablet
  wide     1280x800, 1366x768 laptop
  ultra    1920x1080          desktop

For each (tier, route) it reports the HTTP status, horizontal overflow, elements
wider than the viewport, tap targets under the 32 px height / 24 px width floor,
whether a primary action is reachable, page scroll, and console errors. A row is
a failure when the route does not answer 200, the page scrolls sideways, a tap
target is too small, a primary action is out of view, or the page raised.

The harness starts its own server, so nothing has to be running first. It exits
1 when any row failed, which makes it usable as a gate. Requires Playwright and
its Chromium build: ``pip install playwright && playwright install chromium``.
Run ``python scripts/device_audit.py`` for every tier, or pass one tier name
(compact, medium, wide, ultra) to audit only that one.
"""

from __future__ import annotations

import sys
import threading
import time
import urllib.request

import uvicorn

from arc_runner.server.app import create_app

PORT = 8856
ROUTES = ["/cockpit", "/chat", "/studio", "/audio", "/vision", "/models/ollama", "/models/hub", "/benchmarks", "/embeddings"]
TIERS = {
    "compact": [(360, 800), (390, 844)],
    "medium": [(768, 1024), (834, 1112)],
    "wide": [(1280, 800), (1366, 768)],
    "ultra": [(1920, 1080)],
}

JS = r"""
() => {
  const vw = window.innerWidth;
  const vh = window.innerHeight;
  const offenders = [...document.querySelectorAll('body *')]
    .filter((el) => {
      const r = el.getBoundingClientRect();
      if (r.width === 0 || r.height === 0) return false;
      const c = getComputedStyle(el);
      if (c.position === 'fixed') return false;
      return r.width > vw + 1;
    })
    .slice(0, 4)
    .map((el) => `${el.tagName.toLowerCase()}.${String(el.className).split(' ')[0]}:${Math.round(el.getBoundingClientRect().width)}`);

  // Range/checkbox/radio native boxes are not standalone targets: the row or
  // its label is. Measure those instead of the 4px track or 16px box.
  const compound = new Set(['checkbox', 'radio', 'range']);
  const small = [...document.querySelectorAll('.tab-pane.active button, .tab-pane.active a, .tab-pane.active select, .tab-pane.active input')]
    .filter((el) => {
      const r = el.getBoundingClientRect();
      if (r.width === 0 || r.height === 0) return false;
      if (el.tagName === 'INPUT' && compound.has(el.type)) {
        const label = el.closest('label');
        const lr = label ? label.getBoundingClientRect() : r;
        return lr.height < 32;
      }
      return r.height < 32 || r.width < 24;
    }).length;

  const primaries = [...document.querySelectorAll('.tab-pane.active .btn-primary')].map((el) => {
    const r = el.getBoundingClientRect();
    return r.top >= 0 && r.bottom <= vh;
  });

  const main = document.querySelector('.main-content');
  return {
    hOverflow: document.documentElement.scrollWidth - vw,
    offenders,
    smallTargets: small,
    primaryInView: primaries.some(Boolean),
    primaryCount: primaries.length,
    pageScroll: main ? Math.max(0, main.scrollHeight - main.clientHeight) : 0,
  };
}
"""


def _serve() -> None:
    """Run the application on PORT in a daemon thread until the process exits."""
    threading.Thread(
        target=lambda: uvicorn.Server(
            uvicorn.Config(create_app(), host="127.0.0.1", port=PORT, log_level="error")
        ).run(),
        daemon=True,
    ).start()
    for _ in range(220):
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2)
            return
        except Exception:  # noqa: BLE001 - the server is still binding
            time.sleep(0.5)
    raise RuntimeError(f"server did not answer /health on port {PORT} within 110 s")


def _audit(pw: object, only: str | None) -> list[tuple]:
    """Visit every (tier, route) pair and collect one observation per visit.

    Args:
        pw: A started playwright.sync_api.sync_playwright() context manager value.
        only: Audit just this tier name, or None for every tier.

    Returns:
        list[tuple]: (tier, size, route, http_status, observation, page_error).
    """
    rows: list[tuple] = []
    browser = pw.chromium.launch()
    for tier, sizes in TIERS.items():
        if only and tier != only:
            continue
        for width, height in sizes:
            page = browser.new_page(viewport={"width": width, "height": height})
            errors: list[str] = []
            page.on("pageerror", lambda exc: errors.append(str(exc)))
            for route in ROUTES:
                errors.clear()
                response = page.goto(f"http://127.0.0.1:{PORT}{route}", wait_until="domcontentloaded")
                page.wait_for_timeout(700)
                status = response.status if response else 0
                rows.append((tier, f"{width}x{height}", route, status, page.evaluate(JS), errors[:1]))
            page.close()
    browser.close()
    return rows


def _failure(tier: str, size: str, route: str, status: int, data: dict, err: list[str]) -> str:
    """Describe what is wrong with one observation, or return an empty string.

    Args:
        tier: Tier name such as "compact".
        size: Viewport as "WIDTHxHEIGHT".
        route: Route path that was visited.
        status: HTTP status the route answered with.
        data: Observation returned by the in-page probe.
        err: Page errors raised during the visit.

    Returns:
        str: The flags to print, empty when the row passed.
    """
    flags = []
    if status != 200:
        flags.append(f"http {status}")
    if data["hOverflow"] > 1:
        flags.append(f"overflow {data['hOverflow']}px {data['offenders']}")
    if data["smallTargets"]:
        flags.append(f"{data['smallTargets']} small targets")
    if data["primaryCount"] and not data["primaryInView"]:
        flags.append("primary not in view")
    if err:
        flags.append(f"error: {err[0][:60]}")
    return " ".join(flags)


def main(argv: list[str] | None = None) -> int:
    """Audit every route at every tier and print one row per observation.

    Args:
        argv: Command-line arguments; the first may name one tier.

    Returns:
        int: 0 when every row passed, 1 when at least one failed.
    """
    args = sys.argv[1:] if argv is None else argv
    only = args[0] if args else None
    if only and only not in TIERS:
        print(f"unknown tier '{only}'; choose one of: {', '.join(TIERS)}")
        return 2
    try:
        from playwright.sync_api import sync_playwright
    except ModuleNotFoundError:
        print("playwright is not installed: pip install playwright && playwright install chromium")
        return 2

    _serve()
    with sync_playwright() as pw:
        rows = _audit(pw, only)

    failures = 0
    for tier, size, route, status, data, err in rows:
        flags = _failure(tier, size, route, status, data, err)
        failures += 1 if flags else 0
        print(f"{tier:8} {size:10} {route:16} http={status} scroll={data['pageScroll']:5} {flags if flags else 'OK'}")
    print(f"\n{len(rows)} visit(s), failures: {failures}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
