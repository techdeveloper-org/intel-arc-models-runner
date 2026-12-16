# Mobile: the phone tier, judged on a phone

Scope: phones only. Nothing in this pass changed tablet, laptop or desktop
behaviour, by request.

## The audit

`python scripts/mobile_audit.py` (all viewports) or `... 390x844` (one) walks
every route at 320x568, 360x800, 390x844 and 414x896 with a real touch context
(`is_mobile`, `has_touch`) and checks, per route:

| Check | What it means |
|---|---|
| overflow | the document scrolls sideways |
| spill | a visible element extends past the viewport |
| clip | text is cut off inside its own box |
| tiny type | text below 12px |
| tap | interactive target under 44px (compound controls measured by their label) |
| trap | a short nested scroll container holding content |
| overlap | two leaf text blocks sit on top of each other |
| rhythm | more than two different card paddings on one screen |
| reach | the primary action cannot be brought into view |
| drawer | navigation opens, rows are 44px, Escape closes it |
| errors | uncaught page errors |

Result: **36 route/viewport checks, 0 issues** (baseline before this pass: 74
issues at 390x844 alone).

## Defects found and fixed

| Defect | Cause | Fix |
|---|---|---|
| Mobile rules silently ignored | `chrome.css` loaded after `responsive.css` | cascade order is now tokens, style, shell, components, utilities, chrome, theme, responsive; guarded by a test |
| Chat suggestions 32px, header buttons 36px | legacy ID and two-class selectors outranked plain classes | the compact tier is the final override layer and uses `!important` deliberately |
| Captions 9.5-11.75px | desktop eyebrow scale used on phones | 12px floor via `--text-mobile-floor` |
| Studio CTA at y=1168, unreachable | desktop fixed-height card clipped the stage panel; `scrollIntoView` moved nothing in the nested scrollport | phone scrolls the document (`body`, `.app-main` and panes become auto height); the action bar sticks to the viewport |
| Ollama rows overlapped | desktop 44px row height kept while cells stacked to 243px | stacked records are `height: auto` with a hairline between records |
| Capability chips overlapped the separator | middle dot had no margin and the row did not wrap | chips wrap with a 6px gap, separator muted |
| Textareas trapped at 120px | nested `overflow-y: auto` | fields grow to 96px minimum, no inner scroll on phones |
| Memory labels spilled 22px | `justify-content: space-between` with two long labels | labels wrap, `min-width: 0` on their container |

## Recorded readings on this phone tier (390x844)

| Reading | Value |
|---|---|
| document width | 390px, no horizontal scroll |
| drawer rows | 44 / 44 / 44 / 44 px |
| smallest text | 12px |
| smallest target | 44px |
| studio primary action | reachable, 44px tall |
| console errors | 0 |

## Visual confirmation

The cloud vision helper is gated for this account (`image_input_not_allowed`), so a
local OpenVINO VLM reads the screenshots instead (see `docs/VISION_LOCAL.md`). Asked
whether the studio primary button is visible on the phone screenshot it answered:
*"Yes, there is a large primary button visible near the bottom ... Its text is
'Generate Script & Storyboard' and it is fully visible."* That matches the geometry
measurement.

## Visual pass over all nine routes

`python scratch/uiux/visual_pass.py` captures every route as a full-page phone
screenshot and reads each one twice: OCR for exact text and measured defects, then
InternVL2-4B for a judgement.

| Reader | Result |
|---|---|
| OCR | 444 text boxes across 9 routes, **0 clipped or overlapping** |
| InternVL2-4B | "no visual problems" on all 9 routes |

Two OCR false positives were found and eliminated while doing this: a two-line
heading counted as an overlap, and a loose OCR polygon that made a padded heading
look clipped (first glyph is at x=14, the box said x=1). See
`docs/VISION_OPTIONS.md`.

## Not verified, honestly

- Real-device behaviour (iOS Safari, Android Chrome with a hardware keyboard) was
  not exercised; only Chromium emulation with touch and DPR 2.
- The local VLM is a 1B model: it confirms headings, buttons and gross layout, and
  its reading of small tabular numbers should not be trusted.
