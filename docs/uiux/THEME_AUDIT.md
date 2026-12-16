# Theme audit: what is left after consolidation

Method: `scripts/colour_census.py` plus a per-theme sweep that walks every visible
node inside the active pane on all 9 routes and records computed `color` and
`background-color`. A theme is healthy when the set of distinct rendered colours is
small and no off-palette accent survives.

## Result

| Theme | Distinct rendered colours | Off-palette accents | Remaining rgb() values |
|---|---|---|---|
| arc | 9 | 0 | neutral overlays only |
| iris | 9 | 0 | neutral overlays only |
| ember | 9 | 0 | neutral overlays only |
| mint | 9 | 0 | neutral overlays only |

Before consolidation the same sweep found `rgba(0,113,197,.2)`, `rgba(0,199,253,.2)`,
`rgba(16,185,129,.2)` and `rgb(139,92,246)` rendering next to the token palette on
most screens.

## APCA contrast, per theme (ui_math.apca_lc)

| Theme | Accent on canvas | Muted text on canvas | Primary text on canvas |
|---|---|---|---|
| arc | 75.5 | 62.5 | 104.3 |
| iris | 66.1 | 63.2 | 104.6 |
| ember | 72.2 | 63.6 | 104.2 |
| mint | 77.6 | 64.1 | 104.6 |

All four clear the thresholds the chrome layer already uses (accent and muted text
>= 60 Lc for small labels, primary text >= 75). No palette was shipped on taste
alone.

## Follow-up from the accessibility pass

`--color-text-muted` measured Lc 59.2 on the *card* surface (the earlier reading was
against the canvas), just under the floor. Lightness was raised to 0.74 (arc),
0.745 (iris) and 0.740 (ember, mint) using `ui_math.apca_lc`, which puts the card
reading at Lc >= 62. Details in `ACCESSIBILITY.md`.

## Fixed in this pass

| Was | Now |
|---|---|
| `.metric-value-text` `#F0F6FC` | `--color-text-primary` |
| `.metric-value-num` `#00C7FD` | `--color-accent-arc` |
| `.metric-value-badge` `#10B981` | `--color-accent-emerald` |
| `.pill-count` cyan fill `#7EE7FF` | `--color-accent-arc-soft` + accent text |
| `.wizard-pill.active` cyan gradient + glow | accent-soft fill, hairline border, no glow |
| `.wizard-pill.completed .wizard-num` `#10B981` | `--color-accent-emerald` on canvas text |
| `.btn-anchor-preset:hover` `#7EE7FF` | `--color-accent-arc` |
| form controls left to browser default | inset surface, hairline border, medium radius |
| 53 inline `style=` attributes in the template | `utilities.css` classes, tokens only (0 inline left) |
| progress fill `#0071C5` -> `#00C7FD` gradient | `accent-arc-soft` -> `accent-arc`, follows the theme |
| terminal box `#070a0e` / `#a0aec0` / cyan border | canvas base, muted text, hairline border |
| success banner `rgba(0,200,83,.15)` / `#b9f6ca` | emerald-soft fill, accent-emerald text |

## Accepted, with reasons

- **Neutral black/white overlays** (`rgba(0,0,0,.25/.3/.35)`, `rgba(255,255,255,.03)`):
  shadows and inset washes. They carry no hue, so they do not compete with the
  accent and they behave identically in all four themes.
- **`rgb(59,59,59)`**: Chromium's own rendering of an unstyled native `<option>`
  popup. The popup is drawn by the OS and cannot be themed; the closed `select`
  itself is token-styled.
- **`--theme-swatch` values**: the picker swatches deliberately keep fixed hues so
  the four choices are recognisable regardless of the active theme.

## Inline styles

The template no longer carries a single `style=` attribute. The 41 distinct inline
strings became classes in `utilities.css` (layout, spacing, type, width) plus four
real components that used to be inline: `.progress-track`, `.progress-fill`,
`.studio-terminal`, `.notice-success`. Dynamic values (progress width) are still set
by script through `element.style.width`, which is data, not design.

Verified per theme: the progress gradient resolves to
`linear-gradient(90deg, oklch(<theme accent> / .14), oklch(<theme accent>))`, the
terminal background resolves to the theme canvas, and the mono font stack is intact.
`--sp-6`, `--sp-10` and `--sp-14` were added to the scale so no utility falls back to
zero.

## Guard

`test_template_has_no_inline_style_attributes` fails if an inline style returns to the
template or a legacy accent literal returns to the utilities sheet.
`test_theme_system_offers_four_selectable_palettes` fails if a theme stops declaring
its canvas, surface, text ramp or accent, if the picker disappears, or if the
pre-paint restore script stops running before the stylesheets.
