# Chat states, driven with a real model

Screens were verified; the states behind them were not. This pass runs the chat
through every state with a real engine and a real model
(`qwen3-0.6b-int4-ov`, int4, GPU), not mocked tokens.

```
python scratch/uiux/chat_states.py                      # 1440x900 and 390x844
python scratch/uiux/chat_states.py --viewport 390x844
```

## States and what the UI did

| State | Trigger | Visible result | Layout |
|---|---|---|---|
| no models | `/api/tags` returns `{"models": []}` | "No local chat models found. Add one from Model Hub, then retry." | clean |
| discovery failure | `/api/tags` returns 503 | "Could not reach the local model service (HTTP 503). Check that Arc Runner is running, then retry." | clean |
| streaming | a real generation | status `Generating` -> `Answering`, `.is-streaming` present, caret shown | clean |
| stop | the stop button pressed mid-stream | status `Stopped`, partial text kept, "Generation stopped." appended | clean |
| error | a model name the server does not have | status `Request failed`, `is-error`, "Inference error: HTTP 404 - Model 'no-such-model-xyz' was not found" | clean |
| reasoning only | `num_predict` lowered to 10 so the budget ends inside reasoning | status `Ready`, thinking block present, note: "The model finished its reasoning without returning a separate answer." | clean |

Measured on two viewports per tier (all six states clean at 1440x900, 390x844,
768x1024 and 600x960):

| Reading | Desktop 1440x900 | Phone 390x844 |
|---|---|---|
| first token (cold, includes model load) | 4.7 s | 0.4 s (warm) |
| streaming status label | `Generating` -> `Answering` | same |
| raw reasoning marker in the bubble | **false** | **false** |
| collapsible thinking block | present | present |
| layout problems in any state | none | none |
| OCR text boxes / defects | - | 36 / **0** (streaming), 46 / **0** (error) |
| tablet streaming first token | 8.1 s (cold, 768x1024) | 0.5 s (warm, 600x960) |

## The real bug this found

The answer bubble showed the raw reasoning block (`<\u200bthink>Okay, ...`) for
Qwen3. Two causes, both fixed in `_ChatOutputParser`:

1. Reasoning was only split for models whose name contains `deepseek`. Qwen3 emits
   the same markers, so its whole reasoning text was labelled "answer".
2. The marker test compared a literal string. The model emits a **different
   zero-width character** than the template writes, so the prefix never matched.
   Zero-width joiners are now normalised before matching.

Plus one case that cannot be fixed after the fact: the chat template opens the
thinking block itself, so the first token is already reasoning. The server now
checks the rendered prompt and starts the parser in reasoning mode
(`pre_opened`), because tokens already sent cannot be recalled.

Guarded by `tests/test_chat_thinking_split.py` (5 tests) and
`tests/test_chat_states_contract.py`.

## Fixed while in there

| Defect | Was | Now |
|---|---|---|
| mojibake separators | `Inference error: HTTP 404 ? Model ...`, `Model ? Q4_K_M` | ASCII `-` and `:`, four sites in `app.js` |
| streaming caret | `#57D8FF` | `--color-accent-arc` |
| error bubble | `rgba(255,114,114,.35)` / `#FFC0C0` | coral token with a soft fill |
| recovery banner | unstyled browser text | amber-soft card with a hairline |
| status dot states | mixed literals | accent for busy, coral for error |

## Reasoning without an answer

`num_predict` was lowered to 10 through a request rewrite so the budget ends inside
the thinking block. Both tablet widths showed the reasoning details, no answer text,
and the note *"The model finished its reasoning without returning a separate
answer."* Status returned to `Ready`, OCR read the note with 60 boxes and 0 defects.

## Not verified

- LoRA adapters, image attachments and context compaction during a stream were not
  driven in this pass.
- Ultra widths (1920, 2560) were not put through the six states; the layout audit
  covers them, the state pass does not.
- The stop button was clicked on the first stream of each viewport only; a stop
  during the final flush was not timed.
