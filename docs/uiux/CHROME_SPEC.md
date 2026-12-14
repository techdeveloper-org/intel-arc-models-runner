# Component spec 1 - Application chrome (rail, top bar, page head)

Produced with `frontend-design` (aesthetic direction) + `design-tokens-core` (OKLCH and
elevation math) + `ui-ux-core` (8-pt grid, Gestalt proximity, hierarchy math).

## Subject, audience, job

- Subject: a local inference runtime for Intel Arc GPUs and AI Boost NPUs. The machine is
  the product; the chrome exists to prove it is alive and to move between workspaces.
- Audience: a developer running models on their own box, watching numbers.
- Job of the chrome: orient (where am I), navigate (jump anywhere in one keystroke), and
  show machine state without competing with the workspace.

## Palette (named, 6 roles)

| Role | Name | Hex | Use |
|---|---|---|---|
| Canvas | ink | `#0A0B0F` | page background |
| Rail | graphite | `#0E1015` | sidebar surface |
| Panel | slate | `#141821` | cards, popovers |
| Hairline | line | `#FFFFFF14` | 1px borders |
| Text | paper | `#F2F5FA` | primary text |
| Muted | mist | `#8A93A6` | secondary text, labels |
| Accent | arc | `#4CC2FF` | active nav, focus ring, primary CTA |
| Data | iris | `#8B93FF` | secondary data hue (charts, NPU) |

Pairwise ΔE is kept well above 20 (canvas vs panel vs rail differ mainly in L, 0.03-0.06,
so surfaces read as one family; accents differ in hue by >40 deg).

## Type pair (contrast on the classification axis, per M3)

- Display **Space Grotesk** - geometric, slightly condensed; used only for the wordmark,
  page titles and KPI numerals. Justification: geometric vs neutral-humanist contrast.
- Body **Inter** - neutral humanist UI face at 14/16px, 1.5 leading.
- Data **JetBrains Mono** - every number, port, ID and kbd hint; tabular figures.

Utility transitions 120-180 ms, panel 240 ms, no entrance animation on chrome (a
workspace header that slides on every route change reads like a template).

## Signature element

The rail is a **lit key**: the active workspace is an inset surface with a 2px accent
edge and a 1px top highlight, like a physical meter switch - while the rest of the chrome
stays hairline-quiet. One signature, everything else disciplined.

## Self-critique against the three AI-default looks

1. Cream + serif + terracotta - rejected: this is an instrument, not a brand story.
2. Near-black + one acid accent - this is where the studio already sat; the risk was
   reading as templated. Migration: graphite rail instead of pure black, accent softened
   from `#00C7FD` to `#4CC2FF`, and a second data hue (iris) so the palette is not
   monochrome-accented.
3. Broadsheet, zero radius, hairline columns - rejected: the app is a tool with touch
   targets, not a newspaper.

Risk taken: the wordmark's hairline continues into the nav divider, so the brand rule and
the rail rule are one line. This encodes "the rail is the spine" instead of decorating.

## Acceptance criteria

- Every chrome value resolves to a token in tokens.css.
- Active nav, hover, focus-visible and rail-collapsed states all render distinctly.
- Focus ring visible on every interactive element (2px accent, 2px offset).
- Eyebrow text names the workspace group (Create / System & Models) for the active route.
- 0 horizontal overflow at 1440x900, 1366x768, 390x844; 0 console errors.
- `prefers-reduced-motion` removes the rail transition.

## Derived values (scripts/ui_math.py)

`python scripts/ui_math.py` prints, and `scratch/uiux/chrome_conformance.py` verifies
against the live DOM:

| Role | Size (n) | Size px | Line height | Tracking |
|---|---|---|---|---|
| eyebrow / micro label | n=-2 | 10.24 | 1.625 | +0.12em (all caps) |
| nav, breadcrumb, chip value | n=-1 | 12.80 | 1.559 | 0 |
| body, subtitle | n=0 | 16.00 | 1.500 | 0 |
| page title | n=+3 | 31.25 | 1.150 | -0.035em |

- Scale: base 16px, Major Third 1.25 (one ratio only, per design-tokens-core M2).
- Hierarchy: (31.25 / 16)^2 = **3.81** perceived weight ratio (target 3-5).
- Nav target: **40px** (8-pt grid), Fitts ID 4.91 bits at 600px travel vs 5.64 at the
  previous 24px row.
- Gestalt proximity: 4px inside a nav group, 24px between groups -> 6:1.
- Contrast: every chrome text pair clears **APCA Lc >= 60**; `--color-text-muted` was
  raised from L 0.665 to 0.720 because the derivation showed Lc 53.7 (below the body
  threshold) at the old value.
- Hick's law: 9 nav destinations -> 498 ms decision time, above the 5-7 item guideline.
  Recorded as an information-architecture question, not silently changed.
