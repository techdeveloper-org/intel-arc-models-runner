# Cross-tier matrix: 14 viewports x 4 palettes

Every tier passed on its own. This pass checks the combinations, because a palette
that breaks one layout is exactly the thing a tier-only audit cannot see.

```
python scripts/tier_matrix.py                      # everything
python scripts/tier_matrix.py --themes arc         # one palette
python scripts/tier_matrix.py --tiers desktop,ultra
```

## What it proves

| Invariant | Rule |
|---|---|
| overflow | the document never scrolls sideways |
| spill | no visible element extends past the viewport |
| tap | targets meet the Fitts minimum for that input class (44px touch, 32px mouse) |
| tiny | no text under 12px, except eyebrows and SVG labels |
| overlap | no two leaf text blocks sit on top of each other, outside scroll containers |
| palette | the requested theme is the one rendered, no legacy accent survives, and a screen stays inside a small colour vocabulary |
| errors | no uncaught page errors |

## Result

| Run | Combinations | Issues |
|---|---|---|
| first matrix | 504 | 56 |
| after the chat consolidation | 504 | **0** |

Accent read back per theme, across all 14 viewports:

| Theme | Accent rendered |
|---|---|
| arc | `oklch(0.795 0.125 235)` |
| iris | `oklch(0.755 0.145 292)` |
| ember | `oklch(0.79 0.14 70)` |
| mint | `oklch(0.80 0.13 168)` |

## The one real finding

All 56 issues were the same defect on the same route, in every theme and every
viewport: **`/chat` used 30 distinct colours** while every other screen stayed at 14
or fewer. The palette was not broken; the chat pane had kept its own greys from the
old design.

| Literal | Owner | Now |
|---|---|---|
| `rgb(228,235,244)` | message bubble text | `--color-text-primary` |
| `rgb(154,170,189)`, `rgb(140,155,175)`, `rgb(127,142,162)`, `rgb(120,135,154)`, `rgb(145,160,178)`, `rgb(221,230,240)` | message meta, history rows, lora hints | `--color-text-secondary` / `--color-text-muted` |
| `rgb(17,27,42)` | chat selects | `--color-surface-inset` |
| `rgba(0,199,253,.055)`, `rgba(0,199,253,.075)` | suggestion chips, active history row | accent tokens |
| `rgb(182,240,255)` | assistant avatar | accent-soft fill, accent glyph |
| `rgb(239,68,68)`, `rgba(239,68,68,.2)` | remove-image button | `--color-accent-coral` with its own soft fill |
| `rgba(13,17,23,.6)`, `rgba(24,35,51,.78)` | lora drawer, message bubble | canvas / surface tokens |
| `rgb(69,85,106)`, `rgba(255,255,255,.15)` | border and slider tones | border tokens |

After the mapping the chat pane measures **14 distinct colours in all four themes**,
inside the budget of 14 that every other screen already met.

## Why a budget instead of "no literals"

A rendered colour count is what the eye actually sees. A stylesheet can contain a
hundred literals and still render five tones, and it can contain tokens that compute
to twelve subtly different greys. The budget catches the second case, which is the one
that makes a screen look scattered.

## Not verified

- Contrast per palette at every tier was checked once, in `THEME_AUDIT.md` (APCA Lc
  >= 60 for accent and muted text). The matrix does not re-measure contrast.
- Real hardware, browser zoom and OS-level dark-mode overrides are out of scope.
