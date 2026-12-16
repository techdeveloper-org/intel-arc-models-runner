"""Colour census: how many distinct rendered colours each screen actually uses.

A scattered UI shows up as a long tail of one-off colours. The target is a
small, intentional set: surfaces, text ramp, one accent, one data hue, plus the
two semantic states (warn, danger).

The script starts its own server and exits 1 when a route does not answer 200,
so a census over a broken page cannot be mistaken for a tidy one.

Requires Playwright and its Chromium build:
``pip install playwright && playwright install chromium``.
"""

from __future__ import annotations

import collections
import sys
import threading
import time
import urllib.request

import uvicorn

from arc_runner.server.app import create_app

PORT = 8854
ROUTES = ["/cockpit", "/chat", "/studio", "/audio", "/vision", "/models/ollama", "/models/hub", "/benchmarks", "/embeddings"]

JS = r"""
() => {
  const out = { text: new Set(), bg: new Set(), border: new Set() };
  const walk = (el) => {
    const c = getComputedStyle(el);
    if (c.display === 'none' || c.visibility === 'hidden') return;
    if ((el.textContent || '').trim()) out.text.add(c.color);
    if (c.backgroundColor !== 'rgba(0, 0, 0, 0)') out.bg.add(c.backgroundColor);
    if (c.borderTopWidth !== '0px') out.border.add(c.borderTopColor);
  };
  document.querySelectorAll('.tab-pane.active *').forEach(walk);
  return { text: [...out.text], bg: [...out.bg], border: [...out.border] };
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


def main() -> int:
    """Census the rendered colours of every screen and print the long tail.

    Returns:
        int: 0 when every route answered 200, 1 when any route did not, 2 when
            Playwright or its browser is missing.
    """
    try:
        from playwright.sync_api import sync_playwright
    except ModuleNotFoundError:
        print("playwright is not installed: pip install playwright && playwright install chromium")
        return 2

    _serve()
    totals: collections.Counter[str] = collections.Counter()
    bad_routes = 0
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        page = browser.new_page(viewport={"width": 1440, "height": 900})
        for route in ROUTES:
            response = page.goto(f"http://127.0.0.1:{PORT}{route}", wait_until="domcontentloaded")
            page.wait_for_timeout(700)
            status = response.status if response else 0
            if status != 200:
                bad_routes += 1
                print(f"{route:16} http={status} skipped")
                continue
            data = page.evaluate(JS)
            print(f"{route:16} text={len(data['text']):3} bg={len(data['bg']):3} border={len(data['border']):3}")
            for kind in ("text", "bg", "border"):
                totals.update(data[kind])
        browser.close()

    print("\nmost common colours across all screens (count):")
    for value, count in totals.most_common(28):
        print(f"  {count:3}x  {value}")
    print(f"\ndistinct colours: {len(totals)}, routes not served: {bad_routes}")
    return 1 if bad_routes else 0


if __name__ == "__main__":
    raise SystemExit(main())
