# Tablet: the touch tier at 600-1023px

Tablets are held, so they share the phone's legibility and touch rules while keeping
their own layout (two columns, tables that scroll sideways instead of stacking).
Nothing here changes 1024px and wider.

## The audit

```
python scripts/mobile_audit.py tablet      # 600x960, 768x1024, 820x1180, 834x1112
python scripts/mobile_audit.py mobile      # phones, to confirm no regression
python scripts/mobile_audit.py all         # both tiers
```

Same eleven checks as the phone tier: overflow, spill, clipped text, type under 12px,
targets under 44px, scroll traps, text overlap, padding rhythm, primary-action
reachability, drawer, console errors.

Result: **tablet 36 checks, 0 issues. Phone 36 checks, 0 issues** (re-run after the
CSS was split, because restructuring a cascade is exactly when a tier breaks).

Baseline before this pass: 150 issues on the four tablet viewports.

## What was wrong, and what changed

| Defect | Cause | Fix |
|---|---|---|
| Captions 9.5-11.9px on tablet | the 12px floor was written for phones only | legibility, targets, traps, spill and scroll rules now cover every touch width (<= 1023px); phone-only layout stays at <= 639px |
| Navigation rows 40px | desktop rail height kept on a touch screen | 44px target on every interactive control |
| Speculative pairing flow collided with the batching card | its absolutely placed arrows pushed step notes down onto the card below | the flow stacks vertically at touch widths, arrow rotated |
| `strong` inside a step note clipped | a `min-width: 0` container with default nowrap text | step notes wrap with `overflow-wrap: anywhere` |
| Table headers 10.24px | headers stay visible on a tablet (they only vanish on a phone) | `th` joins the 12px floor |
| SVG gauge labels blown out of the donut | the body type floor was applied to SVG `<text>` | SVG labels are part of the graphic and are excluded from the floor and from the audit's tiny-type rule |

## Visual pass

`python scratch/uiux/visual_pass.py --width 768 --height 1024 --out scratch/uiux/visual_pass_tablet`

| Reader | Result |
|---|---|
| OCR | 509 text boxes across 9 routes, 0 clipped, 0 overlapping |
| InternVL2-4B | "no visual problems" on all 9 routes |

Screenshots: `scratch/uiux/visual_pass_tablet/`.

## Structure that came out of this

`responsive.css` is now three explicit layers:

1. **<= 1023px - touch tier.** 12px type floor, 44px targets, no nested scroll traps,
   no spill, document scroll model, sticky studio action bar.
2. **<= 639px - phone layout.** One column, stacked table records, scrolling chip
   rows, full-width actions.
3. **`pointer: coarse`** - finger-driven at any width.

Guarded by `test_mobile_layer_holds_the_phone_contract`, which now checks that the
touch tier carries the 44px and 12px rules and that the phone tier keeps the stacked
records.

## Not verified, honestly

- Real iPad Safari (including its URL bar resizing the viewport) was not exercised;
  this is Chromium with touch, `is_mobile`, DPR 2.
- Landscape tablet widths above 1023px fall into the desktop tier and were not part
  of this pass.
