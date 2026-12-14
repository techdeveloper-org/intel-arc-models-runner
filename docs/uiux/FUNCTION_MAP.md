# Function map and UX decisions - Arc Runner studio

Every screen, what it is for, what it contains, where the data comes from, and what the
rebuilt UX does about it. This is the breakdown the implementation follows, one phase at
a time. Measured evidence comes from `scratch/uiux/layout_audit.py` (Playwright, 1440x900,
1366x768, 390x844).

## 1. Screen-by-screen breakdown

| # | Screen | The one job | Panels | Controls | Data (endpoints) | States |
|---|---|---|---|---|---|---|
| 1 | Cockpit `/cockpit` | Prove the silicon is alive | GPU card, NPU card, speculative decode card, batching card | 0 (read-only) | `/api/devices`, `/api/batch/status` | idle, loaded, degraded |
| 2 | Chat `/chat` | Talk to the local model | history panel, chat header, message log, telemetry ribbon, composer, LoRA drawer | 23 (model/device select, new chat, history, compact, archive, LoRA blend, suggestions, image attach, send/stop) | `/api/chat` (SSE), `/api/tags`, `/api/adapters` | no model, empty, streaming, error, archived |
| 3 | MultiModal Studio `/studio` | Brief to finished video | 3-step wizard (brief, storyboard, render), telemetry inspector | 16 (presets, anchors, generate storyboard, co-benchmark, add scene, render, back) | `/api/studio/*`, `/api/batch/status` | step 1/2/3, rendering, done |
| 4 | Audio `/audio` | Speech in and out | STT card, TTS card, transcript + telemetry, audio preview | 5 + 2 subnav | `/api/audio/transcribe`, `/api/audio/tts` | idle, uploading, transcribing, playing |
| 5 | Vision `/vision` | Image and video generation | image params, video params, image output, video player | 4 + 2 subnav | `/api/vision/generate-image`, `/api/vision/generate-video` | idle, generating, result, error |
| 6 | Ollama & GGUF `/models/ollama` | Inspect local models, convert GGUF | model list/inspector, GGUF architecture modal | 3 (refresh, convert, close) | `/api/ollama/local`, `/api/ollama/inspect`, `/api/gguf/convert`, `/api/aot/compile` | empty, list, inspecting, converting |
| 7 | Model Hub `/models/hub` | Get a model onto this machine | 5 curated model cards | 5 download buttons | `/api/pull` | idle, pulling |
| 8 | Benchmarks `/benchmarks` | Measure this machine | run card, results table | 1 | benchmark runner | idle, running, results |
| 9 | Embeddings `/embeddings` | Compare vectors on the NPU | input card, similarity result | 1 + inputs | `/api/embeddings/test` | idle, computing, result |

Totals: 9 destinations, ~90 controls, 14 API endpoints. That is a desktop application,
not a marketing page, so the shell must behave like one: fixed chrome, one primary action
per screen, no page scrolling on monitoring surfaces.

## 2. Measured problems (before)

| Id | Problem | Evidence |
|---|---|---|
| P1 | Chat composer falls below the viewport on common laptop height | 1366x768: Send button at y=729, not visible, 11px page scroll |
| P2 | Cockpit is a monitoring screen that needs scrolling | 1440x900: 211px scroll; 1366x768: 382px scroll |
| P3 | Studio primary action is far below the fold | 1440x900: "Generate Script & Storyboard" at y=766; 1366x768: y=765 not visible; 390x844: y=1325 |
| P4 | Five identical primary "Download" buttons in Model Hub, 723px of scroll | 1440x900: 5 `.btn-primary`, page scroll 723px |
| P5 | Touch/click targets under 28px | preset and anchor chips at 22-24px tall |
| P6 | Duplicate "New chat" control on desktop | `#btn-chat-new` (history panel) and `#btn-chat-new-top` both visible at 1440 |
| P7 | Status facts repeated three times | top-bar chips, sidebar hardware pill, cockpit cards |

## 3. Decisions

### Cluster A - Workspace fit (P1, P2, P3)

- **A (minimal):** raise the chat `height` calc, shrink cockpit padding. Fixes the numbers
  where they were measured, breaks again as soon as the chrome changes.
- **B (restructure):** the shell owns the height. A workspace that must fill the viewport
  (chat) declares itself fixed: `main` stops scrolling and the pane becomes a flex column
  that fills `100dvh - chrome`. Density for monitoring surfaces comes from tokens, not
  from per-screen pixel edits.
- **C (convention):** what desktop ML consoles do - full-height chat with a pinned
  composer, dense monitoring grid, primary action pinned in a sticky dock.

**Chosen: B + C.** `body[data-workspace]` switches the scroll model; cockpit density comes
from a token-driven block; the run actions of Studio, Audio and Vision pin to the bottom
of the viewport while their card is on screen.

### Cluster B - Accent discipline (P4)

- **A:** leave five primaries. No.
- **B (restructure):** Hub becomes a dense list - one row per model, secondary action.
- **C (convention):** model libraries are lists or tables with a single accent.

**Chosen: B.** CSS-only row layout for the existing card markup plus `btn-secondary` on the
row action, so the accent stays a signal instead of wallpaper.

### Cluster C - Target size and duplication (P5, P6, P7)

- **A:** bump chip heights, hide the duplicate new-chat button at desktop widths.
- **Chosen: A.** Cheap, measurable, no structural risk. Status duplication stays as is on
  purpose: the top-bar chips are the single always-visible source, the cockpit repeats them
  with more detail (drill-down, not duplication), and the sidebar pill is the only
  device indicator when the top bar is collapsed on narrow screens.

## 4. Implementation phases and acceptance criteria

| Phase | Change | Acceptance (measured) |
|---|---|---|
| 1 | chat fills the viewport | Send button fully visible at 1440x900, 1366x768, 390x844; 0 page scroll |
| 2 | cockpit density | 0 page scroll at 1440x900 and 1366x768 |
| 3 | sticky primary dock | Generate/Render/Transcribe/Synthesize visible at 1366x768 without scrolling past their card |
| 4 | hub list | 5 rows fit without page scroll at 1440x900; one primary per screen max |
| 5 | chip targets | every visible control >= 28x28 CSS px |
| 6 | feedback | no `alert()` left in the studio JS; errors surface as toasts |

## 5. Results (measured after the rebuild)

| Metric | 1440x900 before | 1440x900 after | 1366x768 before | 1366x768 after |
|---|---|---|---|---|
| Cockpit page scroll | 211 px | **3 px** | 382 px | **21 px** |
| Chat page scroll | 12 px | **0 px** | 11 px | **0 px** |
| Model Hub page scroll | 723 px | **0 px** | 853 px | **0 px** |
| Studio page scroll | 0 px | **0 px** | 117 px | **0 px** |
| Studio primary action visible | yes (y 766) | yes (pinned in card) | no (y 765) | **yes (y 660)** |
| Model Hub primary buttons | 5 | **0** (row actions are secondary) | 5 | **0** |
| Visible controls under 28 px | 4-6 per screen | **0** | 4-6 | **0** |

Also verified: 0 console/page errors at 1440x900, 1366x768 and 390x844; the rail
collapse persists across reload (64 px); the command palette filters and navigates by
keyboard; the mobile drawer opens to x=0; chat composer fully inside the viewport at all
three sizes; 187 UI tests pass; `scripts/check_docs_sync.py` reports 0 problems.

### Accepted residual (stated, not hidden)

- Cockpit keeps 21 px of scroll at 1366x768: the monitoring wall cannot shed another row
  without deleting a metric. The GPU/NPU row is fully visible above the fold.
- On phones the studio step body scrolls inside its panel and the step action sits at the
  end of that scroll (sticky inside a nested scrollport is inert in Chromium). Page scroll
  is 0, so the app chrome never moves.
- Studio, Ollama and Hub still carry inline `style=` attributes from the earlier design;
  they were left in place because they are rendered by `app.js`, not by the shell.
