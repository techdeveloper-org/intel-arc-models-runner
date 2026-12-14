# Component spec 3 - Content cards

Derived with `ui-ux-mathematics-engineer` (Gestalt proximity, modular scale,
elevation ladder). Every value below comes from `scripts/ui_math.py card_spec()`.

## Anatomy

| Property | Value | Derivation |
|---|---|---|
| Padding | 16 px (`--card-padding`) | 8-pt grid, membership of the 16px rhythm |
| Compact padding (list rows) | 12 px (`--card-padding-compact`) | dense-list variant, still on the grid |
| Radius | 12 px (`--card-radius`) | design-tokens-core radius ladder |
| Grid gap | 12 px (`--card-grid-gap`) | proximity ratio 16/12 = **1.33** (inner > outer) |
| Header gap | 16 px (`--card-header-gap`) | separates identity from content |
| Title | 20 px Space Grotesk 600, -0.02em | modular scale n=+1 |
| Supporting line | 12.8 px, muted | n=-1 |
| Eyebrow | 10.24 px mono, +0.12em, uppercase | n=-2, all-caps tracking rule |
| Elevation rest | `--elevation-1` (3 layers) | M3 umbra + penumbra + ambient |
| Elevation hover | `--elevation-2` | one step on the ladder, 180 ms |

Title-over-body size ratio is 1.56; the effective weight ratio reaches the 3-5
target only when colour is counted (`weight = size^2 x contrast`):
1.56 x (18.3 / 8.2) = **3.5**.

## Audit (live DOM, 1440x900)

| Screen | cards | radii | paddings | title |
|---|---|---|---|---|
| /cockpit | 4 | 12 px | 16 px | Space Grotesk 20 px 600 |
| /audio | 5 | 12 px | 16 px | same |
| /vision | 5 | 12 px | 16 px | same |
| /benchmarks | 1 | 12 px | 16 px | same |
| /models/hub | 5 | 12 px | 12 px (list rows) | row title 13 px |
| /embeddings | 1 | 12 px | 16 px | same |

Hover raises the shadow from elevation-1 to elevation-2 (verified by reading
`boxShadow` before and after `page.hover`).

## Rules the card now follows

1. Hairline border + layered shadow, never a single-blur shadow.
2. Padding, radius and gap resolve to tokens, so every screen matches.
3. Accent never fills a card surface - only the card's own CTA, and only if the
   card owns the screen's primary action.
4. Static facts (architecture, USM, DPAS) sit in a capability caption; measured
   values sit in metric rows; the two never mix.
5. `card-footer` carries card-level actions; the page-level primary action lives
   in the page head or the run dock.

## Residual

Cockpit page scroll is 58 px at 1440x900 (was 47 before the card system, 0
before real telemetry existed). The trade is deliberate: five measured metrics
plus a 40-sample trace in place of three static rows.
