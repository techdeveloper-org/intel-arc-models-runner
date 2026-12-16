# Chat: LoRA blending, image attachment, context compaction

The remaining three chat surfaces, driven end to end with a real model
(`qwen3-0.6b-int4-ov`) on the real engine.

```
python scratch/uiux/chat_advanced.py                       # 1440x900 and 390x844
python scratch/uiux/chat_advanced.py --viewport 390x844
```

## A. LoRA adapters

| Reading | Result |
|---|---|
| `/api/adapters` on this machine | 0 adapters installed |
| drawer options | 1 (the placeholder only) - parity with the server |
| "+ Blend" pressed with nothing chosen | no chip added; the empty-state hint stays |
| layout | clean, both viewports |

The drawer does not invent adapters when none exist. A blend/unblend cycle could
not be exercised because no adapter is installed on this machine.

## B. Image attachment

Image input is deliberately not connected to chat. The check is that the UI says so
in every place it could be checked:

| Signal | Value |
|---|---|
| input `disabled` | true |
| `aria-describedby` | points at `chat-image-unavailable-note` |
| note text | "Image input is not connected yet" |
| label tooltip | "Image input is not connected to chat yet" |
| preview after a forced file attach | **hidden** |

### Defect found

Playwright set a file on the disabled input and the preview appeared: the page
showed an attached image for a feature that is not connected. The change handler
now clears the value and returns when the input is disabled, so the preview can
never claim a capability the page does not have.

## C. Context compaction

A 10-message conversation was seeded into the chat IndexedDB (the app's own store)
and compacted through the real button.

| Reading | Desktop 1440x900 | Phone 390x844 |
|---|---|---|
| compact button enabled | yes | yes |
| status | `Context optimized` | `Context optimized` |
| wall time (real model call) | 7.1 s | 4.9 s |
| banner | "Context compacted - 4 earlier messages summarized - full transcript kept in this chat" | same |
| layout | clean | clean |
| OCR | - | 40 boxes, **0 defects**, banner read |

### Defect found

The compaction banner rendered below the 12px floor on every tier. It now joins the
type floor in both the touch and mouse layers.

## Fixed in this pass

| Defect | Owner | Fix |
|---|---|---|
| preview shown for a disabled image input | `app.js` change handler | early return when disabled, value cleared |
| compaction banner under 12px | `responsive.css` | added to both type floors |
| "Compacting?" mojibake | `app.js` | "Compacting..." |

Guarded by `tests/test_chat_states_contract.py`
(`test_disabled_image_input_never_shows_a_preview`,
`test_context_banner_joins_both_type_floors`).

## Not verified

- A real LoRA blend/unblend, because no adapter file is present on this machine.
- Compaction across a summary chain (compact, then compact again) and compaction
  failure paths such as an empty model summary.
- Image attachment, which is disabled by design until a vision path is wired into chat.

## Live LoRA blend (second pass)

No adapter was installed on this machine, so one was created: `qwen3-zero-r4`, a
genuine PEFT adapter (112 tensors, 1.85 MB) whose **B matrices are zero**. LoRA
computes `delta_W = B @ A`, so a blended generation must equal the base model's
output: a real plumbing test with no quality claim.

```
python scratch/uiux/make_zero_lora.py
python scratch/uiux/chat_lora_live.py
```

| Step | Result (1440 and 390) |
|---|---|
| `/api/adapters/load` | accepted, `is_cached: true` |
| drawer options | `['', 'qwen3-zero-r4']` |
| "+ Blend" | chip appears: `qwen3-zero-r4  lambda=1.00` |
| chat request | `adapters: [{"name": "qwen3-zero-r4", "scale": 1}]` |
| stream | `Ready`, no layout problems |
| chip remove | back to 0 chips |

### Defects found

| Defect | Cause | Fix |
|---|---|---|
| drawer never listed any adapter | `/api/adapters` returns a **list**, the UI read `data.adapters` | accept both shapes and fall back to `adapter_id` |
| chip scale label 11.2px | below the 12px floor | added to both type floors |
| chip remove button 13x16 | below the Fitts minimum | 32px mouse / 44px touch hit area |

## Compaction: chain and failure paths

```
python scratch/uiux/chat_compaction_paths.py
```

| Path | Result |
|---|---|
| chain (12 messages) | `Context optimized`, banner "6 earlier messages summarized", `summaryThrough = 6`, stored summary 27-87 chars |
| second click on the same chat | `Recent context is already compact` - no second model call |
| model returns an empty summary | `Context was not changed`, banner "Context compaction failed: The model returned an empty summary", stored summary stays `null`, cutoff stays 0 |
| summarise call fails with 500 | `Context was not changed`, banner "Context compaction failed: HTTP 500", stored summary stays `null` |

### Defects found

| Defect | Why it mattered | Fix |
|---|---|---|
| failure message only went to `.history-local-note` | that panel is a drawer on a phone, so the error was invisible | the failure is also written to the chat context banner with a coral tone |
| `updateChatActions()` hid the banner right after | the error text vanished within the same frame | an `error` tone survives the repaint until the user acts |
| OCR flagged ink at the right edge | the telemetry ribbon is a horizontal scroller by design | `read_screen_text.py --ignore-edge` for screens that have one; documented, not silently dropped |

OCR of the phone screenshots: 41 boxes with the failure banner read verbatim
("Context compaction failed: HTTP 500"), 0 defects with the edge check scoped to
the scroller.
