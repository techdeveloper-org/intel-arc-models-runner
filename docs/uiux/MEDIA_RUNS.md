# Media panels: real runs on real models

```
python scratch/uiux/media_runs.py            # 1440x900, real engine
```

Nothing here is mocked. Kokoro synthesises speech, Whisper transcribes the same
audio back, and LCM DreamShaper draws the image, all on the Arc GPU.

## Measured

| Panel | Model | Wall time | Result |
|---|---|---|---|
| TTS | kokoro-82m | 16.0 s | audio element plays, 3.25 s of speech, download link present |
| STT | whisper-base | 9.5 s | transcript "The quick brown fox jumps over the lazy dog." - **exact match** |
| STT telemetry | - | - | duration 3.25 s, latency 9168 ms, RTF 0.148 (6.7x real-time) |
| Image | lcm-dreamshaper-v7 | 122.3 s | 512x512 PNG shown in the panel |

The TTS -> STT round trip came through the UI: the wav the speech panel produced was
uploaded to the transcription panel, so both sides are the same audio.

## Defect found

The vision pane posted no `model_id`, so the server fell back to `sd-1.5`, which is
not installed on this machine: the panel showed **"image generation failed"** with a
`ModelLoadError` while `lcm-dreamshaper-v7` sat on disk.

Fix: `GET /api/vision/models` lists directories that contain `model_index.json` and
picks a default; the pane gained an Image Model select populated from it, and the
request sends `model_id`. Verified by the 512x512 run above.

## A capture mistake worth recording

The first capture reported `matches_sentence: false` and a transcript of
"Transcribing speech with OpenVINO Whisper on Intel Arc silicon..." - that is the
placeholder the panel shows while the job runs. The script now waits until the
duration pill leaves its dash before it reads the box. The panel was always right;
the measurement was early.

## Not verified

- Audio input from a microphone (only a synthesised wav was uploaded).
- Semantic quality of generated output (no vision-language check was available:
  the frame is described by pixel statistics only).
- Studio's script/storyboard text from the LLM: the local model's answer failed
  JSON parsing on both runs, so the two scene cards came from the deterministic
  fallback segmentation in `orchestrator/director.py`, not from the LLM.

## Studio storyboard (real run)

`python scratch/uiux/studio_video_runs.py --skip-video`

| Reading | Value |
|---|---|
| wall time | 61.4 s |
| scene cards rendered | 2, count pill reads "2" |
| first scene title | "Segment 1: Create a 20-second tech e..." |
| first narration | "Welcome to part 1. Today we explore..." |
| page errors | none |

The request went through `/v1/studio/plan` with the local model loaded for
planning; the model's answer did not parse as JSON (`JSON parsing/repair failed ...
engaging deterministic fallback segmentation`), so the two cards are the
deterministic fallback's output. The cards, the count pill and the editable
title/narration fields all filled in.

Repeat run 2026-12-17: 117.1 s, 2 cards, same fallback path, no page errors.

## Video generation (measured 2026-12-17)

Model on disk: `D:\ai-models\arc-runner\ltx-video-int8` (LTX-Video 2B, OpenVINO
INT8, 6.7 GB: text encoder 4.5 GB, transformer 1.9 GB, VAE decoder 230 MB, VAE
encoder 174 MB, tokenizer 5.5 MB). The default model id `ltx-video` pointed at an
empty folder; the route now falls back to an installed candidate that has
`model_index.json`.

### Where each component can run (Arc iGPU, 15.4 GB shared memory)

`openvino.Core().compile_model(part, "GPU")` on each part alone:

| Part | GPU compile |
|---|---|
| transformer | ok, 66.76 s |
| vae_decoder | ok, 40.33 s |
| vae_encoder | ok, 15.64 s |
| text_encoder (T5, 4.5 GB) | process abort (`Abort was called at 844 line in file:`); the whole-pipeline GPU compile fails with `ProgramBuilder build failed` / `Can not allocate 16777216 bytes for USM Device, error: -5` |

So the text encoder runs on the CPU and the transformer and VAE run on the GPU
(`text_encode_device=CPU`, `transformer_device=GPU`, `vae_device=GPU`).

### Engine runs (text encoder CPU, transformer + VAE GPU)

| Reading | Value |
|---|---|
| load, first compile (no cache) | 436.63 s |
| load, device-keyed compile cache warm | 196.90 s |
| first clip in a cold process (17 frames, 512x512, 8 steps, guidance 3.0, seed 1234, 24 fps) | 310.65 s |
| same clip in a warm process, run 1 | 88.58 s |
| same clip in the same process, run 2 | 95.54 s |
| output | 23,696 / 23,751 / 23,835 byte mp4 files, 17 frames, 24 fps, 512x512 (OpenCV decode) |
| middle frame | 43,967 unique colours, mean 119.75, std 50.98, mean abs diff first-last 0.936 |
| reported stages | denoise 3.57 s (446 ms/step), VAE decoder 30.1 s, text encoder 0.0 s - the stage sum is smaller than the wall time; the CPU text encode is not reported |

The clip's content was not checked semantically (pixel statistics only).

### HTTP route and the studio pane

| Reading | Value |
|---|---|
| `POST /api/vision/generate-video`, default `model_id`, CPU fallback path (before the per-component fields) | 200, `video/mp4`, 23,539 bytes, `X-Latency-Sec` 384.897 |
| studio video pane, same defaults (16 frames, 16 fps, 25 steps, guidance 7.5), CPU fallback path | playable `<video>` element shown after 852.4 s, no page errors |
| studio flow with the per-component GPU path (storyboard LLM still loaded) | not completed on this 16 GB machine: 0.5 GB free RAM, no result after 12 min, run stopped |

Fixes in this pass:

1. `VideoEngineConfig.text_encode_device / transformer_device / vae_device` were
   accepted and never used. `load_model` now compiles each component on its device
   (`Text2VideoPipeline.compile(text, denoise, vae)`), reports the real device mix,
   and passes a device-keyed `CACHE_DIR`.
2. `POST /api/vision/generate-video` accepts the three component device fields and
   resolves the default model to an installed LTX folder that has `model_index.json`;
   the studio pane sends `text_encode_device: "CPU"`.
3. The compile cache root is `ARC_CACHE_DIR`. A shell without it wrote 7.4 GB into
   `C:\Users\techd\.arc-runner\cache\ov_cache` during these runs; that folder was
   removed and the runs use `D:\ai-models\arc-runner-cache`.

Two capture notes: the video sub-pane is hidden until its subnav button is pressed
(`#btn-subnav-vid`), and a second run on the same port fails with WinError 10048
until the first server exits. The capture now waits for `videoWidth > 0` and a
finite `duration`, because the first blob frame arrives before metadata is loaded.

## Video quality: the first clips were mush (2026-12-17)

The first clips from the engine and the route had a middle-frame Laplacian variance of 1.5 to
6 (a 512x512 frame with real detail measures 80 to 250) and almost no motion. They were judged
with `python scripts/video_see.py <clip>`, which extracts frames, measures sharpness, colour
and frame-to-frame change, and asks the local InternVL VLM (internvl2-1b-int4-ov on the GPU)
what each frame shows. That is how the problem was found without a person watching the clip.

All runs: LTX-Video int8, 512x512, hybrid (text encoder CPU, transformer and VAE GPU).

| Prompt | Frames | Steps | Guidance | Laplacian var | VLM caption |
|---|---|---|---|---|---|
| a red apple on a wooden table, studio light (seed 1234) | 17 | 8 | 3.0 | 2.8 | red spherical object with a small hole, wooden surface |
| apple, camera slowly orbits (card negative prompt) | 17 | 25 | 3.0 | 2.8 | - |
| same, 40 steps | 17 | 40 | 3.0 | 1.5 | - |
| same, no negative prompt | 17 | 25 | 3.0 | 6.0 | - |
| same, 25 frames | 25 | 20 | 3.0 | 16.6 | red bell pepper with a stem, wooden surface |
| same, guidance 7.5 | 25 | 20 | 7.5 | 18.8 | - |
| a small wooden sailboat glides across a calm turquoise sea toward a rocky island with a white lighthouse | 25 | 20 | 3.0 | 183.8 | turquoise ocean, small boat, rocky coast |
| the sailboat prompt, 17 frames | 17 | 20 | 3.0 | 251.7 | clear turquoise ocean, islands, boats |
| close-up product shot of a glossy red apple on a rustic wooden table, water droplets, bright studio light, crisp detail, camera slowly pushes in | 25 | 20 | 3.0 | 79.6 | - |
| same prompt through POST /api/vision/generate-video with the new defaults | 25 | 20 | 3.0 | 50.7 - 57.4 | red fruit with a stem (1b VLM calls it a bell pepper) |

What this says: the mush was not the device (CPU-only and hybrid runs measured the same), not
the step count and not the guidance. The terse still-life prompt stayed soft and almost static
at every setting, while a motion-rich prompt at the same settings came out sharp in the same
engine and the same process. The model card's recipe (descriptive prompt with camera motion,
20+ steps, guidance 3.0, its negative prompt, 8n+1 frames) is what the route and the pane use
now.

Changes that follow from the measurements:

1. `POST /api/vision/generate-video` defaults are the model card's: 25 frames, 25 fps, 20
   steps, guidance 3.0, and the card negative prompt (`worst quality, inconsistent motion,
   blurry, jittery, distorted`) when the request sends none.
2. The studio pane offers 25/17/9 frames (8n+1, the counts the LTX VAE accepts without padding)
   and 25/24/16 fps, defaulting to 25 and 25.
3. The route keeps one loaded `VideoEngine` per (model folder, device mix) on the app state, so
   a second request does not pay the 4-5 minute model load again.
4. `scripts/video_see.py` is the inspection tool for generated clips (metrics plus VLM
   captions). A sharp clip of this model measures a Laplacian variance of 50 or more, the
   mush measured under 6.

Second opinion on the same frame: `internvl2-4b-int4-ov` answered "the fruit in the picture
is a pomegranate, and the picture is sharp". So the clip is sharp and coherent, but the red
fruit reads as a pepper (1b) or a pomegranate (4b) rather than an apple. Whether that is the
2B int8 model, the prompt or the seed is not settled.
