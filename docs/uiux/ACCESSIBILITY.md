# Accessibility pass

```
python scripts/a11y_audit.py                    # 1440x900 and 390x844
python scripts/a11y_audit.py --viewport 390x844
```

Nine routes, two viewports, checks per route: accessible name, label, alt text,
APCA contrast (60 normal, 45 large), heading order, landmarks, `<html lang>`,
focusable content inside `aria-hidden`, focus indicator on the first six tab stops,
and live regions for state changes.

## Result

| Run | Routes | Issues |
|---|---|---|
| first pass | 9 (desktop) | 31 |
| after fixes | 18 (desktop + phone) | **0** |

## What was wrong

| Defect | Detail | Fix |
|---|---|---|
| Muted text just below the floor | `--color-text-muted` measured **Lc 59.2** on the card surface, 0.8 under 60 | lightness raised in all four themes by the amount the APCA math asked for (arc 0.720 -> 0.740 = Lc 62.2; iris 0.725 -> 0.745; ember and mint 0.730 -> 0.740) |
| Primary button text | `.btn-primary` had white text on the light accent: **Lc 29**; the inner `span` also carried a light token, measuring **Lc 2.3** | the canvas colour on the accent measures **Lc 74.8**; the fill and its children now state it, as a contrast guarantee |
| Step badge | `.step-num` white on accent, Lc 29 | dark canvas text on the accent; inactive wizard steps keep light text because their pill is dark |
| Unlabelled controls | `#lora-select`, `#bench-model-select`, `#bench-device-select`, `#bench-runs` had no label | `aria-label` on each |

## A mistake caught by the audit itself

The first contrast fix set **every** `.wizard-num` to dark text. The inactive steps
sit on a dark pill, so the audit immediately reported them at Lc 1.1 (dark on dark).
Only the active step is on the accent fill; the rule now distinguishes them.

## Colour budget side effect

Raising the muted tone pushed the cockpit screen at 1024x768 to 15 distinct colours,
one over the budget of 14 in the palette matrix. Two near-duplicate fill alphas
(`rgba(255,255,255,.03)` on the progress track and emerald soft at 0.12 vs 0.14)
were collapsed onto existing tokens, back to 14.

## What the audit does not measure

- Translucent colours are skipped, because compositing them needs the parent surface.
  No current text uses a translucent colour, but the check would not catch one.
- Screen-reader output, reduced-motion preferences, and voice control were not
  exercised; this is a static DOM and contrast audit, not a screen-reader session.
- Focus visibility is checked on the first six tab stops per route, not every control.
