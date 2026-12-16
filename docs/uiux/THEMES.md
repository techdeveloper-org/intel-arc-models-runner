# Themes: four palettes, one vocabulary

Whoever uses the studio picks the palette. Four complete themes ship; the choice
is stored per browser and restored before first paint, so a reload never flashes
the wrong colours.

## The four palettes

| Theme | Canvas (OKLCH) | Accent (OKLCH) | Character |
|---|---|---|---|
| `arc` (default) | 0.122 0.006 265 | 0.795 0.125 235 | graphite + cyan, the silicon instrument look |
| `iris` | 0.118 0.012 292 | 0.755 0.145 292 | deep indigo + violet, product/editorial feel |
| `ember` | 0.125 0.010 55 | 0.79 0.14 70 | warm graphite + amber, low-eye-strain at night |
| `mint` | 0.126 0.012 175 | 0.80 0.13 168 | cool teal + green, terminal feel |

Every theme sets the same token names (canvas, surface ladder, text ramp, accent,
accent glow, secondary data hue), so a switch can never produce a half-themed
screen. Accent lightness stays in the 0.755-0.80 band, which keeps dark text on
an accent fill readable and keeps the accent legible on the canvas (APCA Lc >= 60
for the small labels it is used on).

## How it works

- `theme.css` declares `:root,[data-theme="arc"]` plus the three alternates.
- An inline script in `<head>` reads `localStorage['arc-runner-theme']` and sets
  `data-theme` on `<html>` before any stylesheet paints.
- The picker lives in the top bar (`#theme-picker` -> `#theme-menu`), is keyboard
  operable (Escape closes, focus returns to the button) and marks the active
  choice with `aria-checked`.
- `shell.js` writes both the shell preference record and the localStorage key.

## Verified

| Check | Result |
|---|---|
| Accent token differs per theme | arc 0.795/235, iris 0.755/292, ember 0.79/70, mint 0.80/168 |
| Canvas token differs per theme | 265 / 292 / 55 / 175 hue |
| `.btn-primary` follows the accent | yes, all four |
| Choice survives a reload | yes (`mint` after reload) |
| Console errors while switching | 0 |

Guard: `test_theme_system_offers_four_selectable_palettes` checks that each theme
sets canvas, surface, text ramp and accent, that the picker exists, and that the
restore script runs before the stylesheets.

## Why a consolidation layer exists as well

`theme.css` also maps the legacy accent variables (`--intel-blue`,
`--intel-cyan`, `--npu-emerald`, `--accent-purple`) and the classes that
hard-coded them onto the token palette. Without that, the old sheet kept emitting
`rgba(0,113,197,.2)` and `rgba(16,185,129,.2)` next to the new colours, which is
exactly what made screens read as scattered. The census tool
(`scripts/colour_census.py`) is how that stays measurable.
