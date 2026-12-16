# Reading screenshots without the cloud: the open-source options

The hosted helper is gated (`image_input_not_allowed`). These are the open routes,
with sizes measured from the repositories rather than quoted from memory.

## Already wired on this machine

| Route | Size | Device | What it is good at |
|---|---|---|---|
| `scripts/read_screen_text.py` (easyocr) | ~100 MB of models | CPU | exact text, positions and a defect check |
| `scripts/describe_image.py --model 4b` (InternVL2-4B int4) | 2.3 GB | Arc GPU via OpenVINO | describing a screen, reading headings and groups |
| `scripts/describe_image.py --model 1b` (InternVL2-1B int4) | 0.79 GB | Arc GPU via OpenVINO | fast draft descriptions |

Two tools, because they fail differently. OCR cannot invent a word; a VLM cannot
tell you the pixel where a label ends.

## Same screenshot, three readers

Image: the phone cockpit screenshot (`scratch/uiux/mobile_shots/cockpit-1x.png`).

| Reader | Output |
|---|---|
| OCR | 14 boxes: `Studio`, `SYSTEM`, `MODELS`, `Heterogeneous Silicon Cockpit`, `Level Zero Runtime`, `3 Silicon Engine(s) Detected`, `USM: Ready`, `Commands`, `Free memory`, `GPU ACCELERATOR`, `Intel Arc Graphics`. **No defects.** |
| InternVL2-1B | Correct page title and section names, flagged "overlap and cut-off" without saying where |
| InternVL2-4B | Read the full status line and the memory group, **and invented `Dedicated Memory: 7 GB` / `Free Memory: 8 GB`**, which are not in the screenshot, then called a cut-off that OCR does not find |

The 4B model is clearly better at structure and clearly willing to make numbers up.
That is the rule this project already lives by:

> A vision-language model may describe a screen. Only the DOM, the OCR boxes or a
> result file may supply a number.

`Dedicated Memory: 7 GB` is exactly why: the real reading on this machine is 8015 MB
total with free memory `n/a`, taken from Level Zero, and no screenshot contains the
invented text.

## OpenVINO vision models available for this GPU (measured)

| Model | Download | Comment |
|---|---|---|
| `OpenVINO/InternVL2-1B-int4-ov` | 0.79 GB | installed, fast, weakest reasoning |
| `OpenVINO/InternVL2-2B-int4-ov` | 1.54 GB | step up in reading accuracy |
| `OpenVINO/Phi-3.5-vision-instruct-int4-ov` | 2.41 GB | strong on dense text, needs `trust_remote_code` |
| `OpenVINO/InternVL2-4B-int4-ov` | 2.42 GB | best value for detailed descriptions |
| `OpenVINO/gemma-3-4b-it-int4-ov` | 3.50 GB | strong general VLM, heavier |
| `OpenVINO/Qwen2-VL-7B-Instruct-int4-ov` | 5.19 GB | do not install here: the iGPU shares ~8 GB of system RAM |

`OpenVINO/Qwen2.5-VL-3B-Instruct-int4-ov` and `MiniCPM-V-2_6-int4-ov` are **not**
published under the OpenVINO organisation (404), so they are not options on the
OpenVINO path.

## Ollama route

Ollama is installed and its store now points at `D:\ai-models\ollama`, so a vision
model can be pulled with `ollama pull <model>` (`moondream` ~1.7 GB, `llava:7b`
~4.7 GB, `qwen2.5vl:3b` ~3 GB). It adds a service and a second runtime; useful if
images are ever sent from another app, unnecessary for screenshot checks here.

## Hosted open-model APIs

OpenRouter, Groq and Together expose open-weight vision models with free tiers.
They would work from any language, but they need an API key and they leave the
machine, which contradicts the local-first setup this project is built on.

## What the OCR tool reports

```
python scripts/read_screen_text.py <image> [--json]
```

| Check | Rule |
|---|---|
| clipped text | bright ink actually reaches column 0-1 or the last column (pixel test, not the OCR polygon) |
| overlapping text | two boxes sharing > 60% of the narrower width and > 40% of the shorter height |
| low confidence | boxes below `--min-conf` (default 0.4) are dropped, not guessed |

### Two false positives, both fixed with a measurement

1. **Stacked heading lines.** The first overlap rule flagged the two-line page
   title. Fixed by requiring both an x and a y overlap ratio.
2. **Loose OCR polygon.** On the dark cockpit card, easyocr placed the box for
   "Heterogeneous Silicon" at x=1 while the first glyph pixel is at x=14 (measured
   from the image, and the DOM puts the heading at x=12). The edge rule now scans
   pixel columns for bright ink, so a padded heading cannot be called clipped.

### Full pass over the phone app

`python scratch/uiux/visual_pass.py` captures all nine routes at 390x844 as
full-page screenshots and runs both readers:

| Route | Text boxes | OCR defects |
|---|---|---|
| /cockpit | 74 | 0 |
| /chat | 45 | 0 |
| /studio | 66 | 0 |
| /audio | 36 | 0 |
| /vision | 43 | 0 |
| /models/ollama | 43 | 0 |
| /models/hub | 70 | 0 |
| /benchmarks | 30 | 0 |
| /embeddings | 37 | 0 |

444 text boxes read, 0 defects. Asked the same nine screenshots for visual problems,
InternVL2-4B answered "no visual problems" for every route (it replies with a
sentence rather than the literal `NONE`, so the pass prints those as "review" and a
human reads them; all nine were negative).

Known OCR slips on these screenshots: `SYSTEM` read as `SYSTEH`, `Engine(s)` as
`Enginels)`, `Intel Arc` as `Intelo Arc"`. Read the numbers from the DOM or the
result files, never from OCR.

## Buttons and small text: 4B wins outright

Same question to both models on the studio phone screenshot
(`scratch/uiux/mobile_shots/studio-cta.png`): *is a large primary button visible
near the bottom, quote its text, is it fully visible?*

| Model | Answer | Wall time (incl. load) |
|---|---|---|
| InternVL2-1B | "labeled **Co-Benchmark**" | 77 s |
| InternVL2-4B | "**Generate Script & Storyboard** ... fully visible and clickable" | 172 s |

The real label is `Generate Script & Storyboard`; the 1B model invented a different
button name. So for reading a specific control, 4B is the one to use.

## Recommendation

- `read_screen_text.py` for anything that has to be exact: text present, text
  clipped, boxes overlapping, and numbers.
- `describe_image.py --model 4b` (default) for reading a control, a heading or the
  shape of a screen.
- `describe_image.py --model 1b` only for fast drafts, and never for a label.
- No model output is ever used as a number in a report.
