# Components 5 - data rows, and the no-fake-data pass

## Row anatomy (derived, then measured)

| Property | Value | Source |
|---|---|---|
| Row height | 44 px (`--row-height`) | Fitts touch minimum, 8-pt grid |
| Header row | 36 px (`--table-head-height`) | 8-pt grid |
| Inline padding | 16 px (`--row-pad-inline`) | card padding rhythm |
| Header type | JetBrains Mono 10.24 px, +0.12em, uppercase | chrome eyebrow scale |
| Numeric cells | right aligned, `tabular-nums` | digits must not jitter |
| Separators | 1 px hairline, hover row tint | no zebra striping |

Measured: Ollama table header 36 px, rows 46 px (content + border), header font
JetBrains Mono 10.24 px uppercase, `td.font-mono` right-aligned with tabular figures.
Hub rows share `min-height: var(--row-height)` and render at 92 px with their meta block.

## No-fake-data fixes (owner rule: real data or an explicit "no data")

| Where | Before | Now |
|---|---|---|
| Top bar "Server" chip | static `:11434 OK`, never updated | polled from `/health`; `checking` before first response, `unreachable` on failure, tooltip carries the HTTP status |
| Top bar "Model" chip | static `Ready` | polled from `/api/tags`: `N available`, `no model`, or `unknown` when the inventory cannot be read |
| Batch cockpit | missing utilisation silently became `0.0` and rendered a confident 0% | payload without a number, a failed poll or a non-200 response all render `NO DATA` / `--` with the reason in the badge tooltip |
| Model Hub rows | catalogue only, nothing said whether the model is on this machine | per-row availability from `/api/tags`: `installed`, `not installed`, or `availability unknown` |

Live check on this machine: server `:8859 OK`, model `7 available`, batch badge
`IDLE - 0 / 16 SLOTS` from a real payload (`used_kv_blocks: 0`, `free_kv_blocks: 1024`,
`vram_block_utilization_pct: 0.0`), hub rows all `not installed`.

Guards: `tests/test_ui_no_fake_data.py` (5 tests) fails if a chip goes static again,
if a missing utilisation becomes a number, or if hub rows lose their availability state.

## Output panels (components 6-7): explicit absence

Six panels used to promise future content ("will appear here", "will display after
pipeline run"). They now open with an explicit no-data line plus the action that
fills them:

| Panel | Copy |
|---|---|
| Speech-to-text output | "No transcription yet - choose an audio file and press Start Transcription." |
| Vision image canvas | "No image yet - set a prompt and press Synthesize Image." |
| Vision video stage | "No video yet - set a motion prompt and press Render Video." |
| Benchmark results | "No run yet - press Run Benchmark to measure TTFT, TPOT and decode throughput on this silicon." |
| Embeddings result | "No result yet - press Compute Cosine Similarity to measure embedding similarity on the target device." |
| Studio telemetry table | "No telemetry yet - a pipeline run fills this table." |

Run actions stay in view at every desktop size (1440x900, 1366x768) on /audio,
/vision, /benchmarks and /embeddings; no horizontal overflow at 390x844.
Guard: `test_output_panels_state_no_data_instead_of_promising_content` fails if a
vague "will appear here" placeholder returns.
