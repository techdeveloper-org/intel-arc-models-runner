# Desktop and ultra: the mouse tiers

With phone and tablet at zero defects, this pass covered 1024px and wider, where the
input is a mouse and the pointer is precise.

## The reading that differs by tier

| Tier | Viewports | Fitts minimum | Why |
|---|---|---|---|
| phone / tablet | 320-834 | **44px** | a finger covers ~9mm |
| desktop | 1024-1440 | **32px** | a mouse lands within 2-3px |
| ultra | 1920-2560 | **32px** | same pointer, more room |

The audit now takes the minimum from the viewport width instead of assuming 44px
everywhere, so a correct desktop design is not flagged and an unusable touch control
is not excused.

## Results

| Pass | Viewports | Route checks | Issues |
|---|---|---|---|
| desktop | 1024x768, 1280x800, 1366x768, 1440x900 | 36 | **0** |
| ultra | 1920x1080, 2560x1440 | 18 | **0** |
| phones + tablets (regression) | 320-834 | 72 | **0** |
| **all** | 14 viewports | **126** | **0** |

Baseline for the four desktop viewports: **173 issues**.

## What was actually wrong

| Defect | Cause | Fix |
|---|---|---|
| Badges, status pills, history rows 10-11.9px | the legacy sheet reaches them through two-class selectors, so a plain `.badge { font-size }` lost | desktop floor stated as final, 12px, eyebrows excluded |
| History action buttons 30x34 | a 30px icon button predates the Fitts rule | 32px minimum on both axes at mouse widths |
| Chat header pushed a button off-screen at 1280 | selectors plus four actions in one row | the action row takes its own line and wraps |
| Capability chips overlapped the separator at 1024 | the chip wrap rule only existed below 1024 | chips wrap at every width |
| Image prompt textarea scrolled inside 120px on every width | the grow rule was touch-only | fields grow at every width |
| Ultra widths left cards at laptop density | no ultra block existed | 32px gutters, 24px card padding, three-column metric strip |

## Two audit false positives, fixed by measurement

1. **Scroll containers are not traps.** A chat pane that scrolls is normal; the check
   now only flags a *field the user types into* that scrolls inside 160px.
2. **Content inside a scroll container has off-screen coordinates.** Comparing its
   rect with an in-flow neighbour reported overlaps nobody can see, so those pairs are
   skipped now.

The eyebrow scale (10.24px, documented in `CHROME_SPEC.md`) stays as designed: it is a
label style, not body text, and the audit exempts it explicitly rather than the whole
page being loosened.

## Visual pass

| Tier | OCR | VLM (InternVL2-4B) |
|---|---|---|
| desktop 1440x900 | 694 text boxes, **0 clipped, 0 overlapping** | "no visual problems" on all 9 routes |
| ultra 1920x1080 | 676 text boxes, **0 clipped, 0 overlapping** | not run (OCR is the measurement) |

Screenshots: `scratch/uiux/visual_pass_desktop/`, `scratch/uiux/visual_pass_ultra/`.

## The layer structure that came out of this

`responsive.css` is now four explicit layers:

1. **global** - fields grow, capability chips wrap (no tier condition)
2. **<= 1023px** - touch tier: 12px floor, 44px targets, no traps, no spill, document
   scroll model, sticky studio action bar
3. **<= 639px** - phone layout: one column, stacked records, scrolling chip rows
4. **>= 1024px** - mouse tier: 12px text floor, 32px targets, wrapping header rows;
   **>= 1920px** adds 32px gutters and a three-column metric strip

Guarded by `test_desktop_tier_uses_mouse_targets_not_touch_targets`.

## Not verified, honestly

- Real hardware widths beyond the four emulated laptop sizes and two ultra sizes.
- Zoom levels (125%, 150%) were not exercised; a zoomed desktop can land in the touch
  tier's range and would then get 44px targets, which is the intended behaviour.
- Ultra visual judgement is OCR only; the VLM pass was run for the desktop tier.
