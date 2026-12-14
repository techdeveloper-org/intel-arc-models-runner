# Component spec 4 - Chat workspace

## Values and their source

| Element | Value | Source |
|---|---|---|
| Body measure | `66ch` (`--measure`) | Bringhurst's ideal line length, ui-ux-core M4 |
| Composer / submit / attach | `44px` min (`--touch-target`) | Fitts's law minimum comfortable target |
| Bubble radius / padding | 12 px / 12-16 px | card anatomy tokens |
| Message rhythm | 16 px gap (12 px compact) | 8-pt grid |
| Telemetry figures | JetBrains Mono, `tabular-nums` | digits stop jittering as they update |
| Header strip | 88 px desktop, 123 px phone | measured after compaction |
| Studio/editor | Space Grotesk not used here | chat is content, not chrome |

## What changed

1. **Header compaction.** The strip went from 160 px to 88 px on desktop and from
   263 px to 123 px on a phone: model and silicon selects share a row from 720 px
   down, the redundant "local inference" note is hidden (the page subtitle already
   says it), and the action cluster keeps a single row.
2. **One reading measure.** Every bubble is capped at `66ch`, so long answers stop
   running the full width of a 1440 px screen.
3. **Composer as a real control.** The textarea, send, stop and attach controls are
   all `--touch-target` tall, share one border radius, and the row is separated by a
   hairline instead of floating in the card.
4. **Telemetry ribbon.** Grid on desktop, one scrollable row on a phone, tabular
   figures, labels in mono caps.
5. **Duplicate control removed.** On desktop the history panel owns "New chat"; the
   header copy is gone (it still appears on narrow screens where the panel is hidden).

## Measured after the change

| Viewport | Header | Conversation | Composer bottom | Page scroll |
|---|---|---|---|---|
| 1440x900 | 88 px | 201 px | 846 (viewport 900) | 0 |
| 1366x768 | 88 px | 69 px | 714 (viewport 768) | 0 |
| 768x1024 | 127 px | 325 px | 1006 (viewport 1024) | 0 |
| 390x844 | 123 px | 88 px | 827 (viewport 844) | 0 |

No horizontal overflow at any width, no console errors.

## Not covered here

Streaming, error and empty-model states are owned by `app.js`
(`chat-model-recovery`, `chat-live-status`, `is-error` bubbles) and were left
functional but unstyled beyond the shared tokens: they need a live model to verify,
which this machine does not have loaded in the session.
