# Responsive layer: one sheet, four device tiers

The studio used to rely on breakpoints scattered through the legacy sheet
(960, 900, 768, 720, 600, 1240). `responsive.css` loads last and owns the device
contract; the older queries remain for legacy panels but no longer decide layout.

## Tiers

| Tier | Width | Navigation | Grid | Targets | Tables |
|---|---|---|---|---|---|
| compact | <= 639px | drawer, 44px rows | 1 column | 44 px | stacked records (label above value) |
| medium | 640-1023px | drawer | 2 columns, full-width cards span both | 44 px | horizontal scroll, min 44rem |
| wide | 1024-1439px | rail + panel | 2 columns | 32 px | horizontal scroll when needed |
| ultra | >= 1440px | rail + panel, 32px gutters | 2 columns, 3-col cockpit metrics | 32 px | full width |

Plus `@media (pointer: coarse)` for any tier driven by a finger: every control
gets the 44 px touch target regardless of width.

## Per-tier decisions that are not just column counts

- **compact** turns the Ollama table into stacked records using `data-label`
  attributes emitted by the renderer, so no column is crushed to 40 px.
- **compact** gives the Studio back a normal page scroll, which lets the step
  actions pin to the viewport bottom (inside a nested scroll container sticky is
  inert, which is why the mobile CTA sat 900 px down before).
- **medium** keeps 44 px targets even though the screen is large, because tablets
  are held, not clicked.
- **wide/ultra** only relax target size to 32 px and widen gutters; the row and
  card rhythm stays identical across tiers.

## End-to-end device audit

`python scripts/device_audit.py [tier]` walks all 9 routes at 7 viewports
(360x800, 390x844, 768x1024, 834x1112, 1280x800, 1366x768, 1920x1080) and checks
per route: horizontal overflow, elements wider than the viewport, targets under
32 px (compound controls measured by their label), primary action in view, page
scroll, console errors.

Result after this layer: **63 route/viewport checks, 0 failures** (baseline before
the layer: 42 failures, almost all small targets and one off-screen CTA).

`test_responsive_layer_declares_four_device_tiers` keeps the tier contract and the
load order honest.
