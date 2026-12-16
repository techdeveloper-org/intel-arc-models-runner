# Local vision: reading screenshots on the Arc GPU

The cloud vision helper refuses this account. The exact server answer, taken from
the tool's own endpoint, is:

```
POST https://api.freepi.ai/tools/vision -> 403
{"code":"image_input_not_allowed",
 "message":"image input is not available for this account"}
```

That is an account-level gate, not a bug in the request: an 89-byte 24x24 PNG and
a 60 KB phone screenshot both fail the same way, the daily allowance is untouched
(4000/4000 credits), and the failed call is rejected before any model runs. No
change on this machine can lift it; it needs the account to be granted image
input.

## What replaced it

A local VLM now reads screenshots, on the same Arc iGPU the runner already uses:

| Item | Value |
|---|---|
| Model | `OpenVINO/InternVL2-4B-int4-ov` (default), `InternVL2-1B-int4-ov` (fast draft) |
| Size | 2.3 GB / 0.79 GB |
| Location | `D:\ai-models\arc-runner\internvl2-1b-int4-ov` (via the `models/` junction) |
| Runtime | `openvino_genai.VLMPipeline`, device GPU |
| Cold start | 20-70 s including model load; answers in one pass |

## Usage

```
python scripts/describe_image.py <image> "<question>" [--model 4b|1b] [--tokens 128]
```

## Verified answers

| Image | Question | Answer |
|---|---|---|
| 24x24 red PNG | what colour | "Red" |
| cockpit phone screenshot | describe top to bottom, any cut-off text | read the page title, "Level Zero Runtime", "3 Silicon Engine(s) Detected", "GPU ACCELERATOR"; flagged overlap |
| studio phone screenshot, scrolled to the CTA | is the primary button visible | "Generate Script & Storyboard" ... fully visible |

The third answer is the useful one: it is the first visual confirmation that the
studio primary action is reachable and readable on a phone, which until now was
only a geometry measurement.

## Limits, stated plainly

- A 1B model reads headings, buttons and coarse layout. It misreads small tabular
  numbers and can invent a label; treat its output as a hint, not proof.
- It is a separate process, so each question pays the load time unless it is
  batched.
- It is not the same model as the cloud helper and cannot be described as one.
