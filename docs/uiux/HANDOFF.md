# Handoff: studio UI/UX rebuild state

Last sessions: 9 commits on issue #103 (device tiers, palettes, accessibility, chat states,
LoRA, compaction, media panels, storyboard). Everything below is measured; nothing is
claimed that a script did not produce.

## Done and verified

| Area | Evidence |
|---|---|
| Device tiers (phone, tablet, desktop, ultra) | `python scripts/mobile_audit.py all` -> 126 checks, 0 issues |
| Four palettes x 14 viewports | `python scripts/tier_matrix.py` -> 504 checks, 0 issues |
| Accessibility | `python scripts/a11y_audit.py` -> 18 route checks, 0 issues |
| Chat states with the real engine | `python scratch/uiux/chat_states.py` -> 6 states x 4 viewports |
| LoRA blend | `python scratch/uiux/chat_lora_live.py` (zero-B fixture) |
| Compaction chain and failures | `python scratch/uiux/chat_compaction_paths.py` |
| Media panels | `python scratch/uiux/media_runs.py` - TTS, STT round trip, image |
| Studio storyboard | `python scratch/uiux/studio_video_runs.py --skip-video` - 2 scenes, 61.4 s (repeat 117.1 s) |
| Video generation | see `MEDIA_RUNS.md` - engine, route and pane measurements |

## Video generation: what closed the open task

The open task was video generation with `models/ltx-video` empty. The weights were already
on disk in `D:\ai-models\arc-runner\ltx-video-int8` (OpenVINO INT8, 6.7 GB); only the
default model id pointed at the empty folder. The 237 GB `D:\ai-models\ltx-src` download
started for a re-export is not needed for this.

Measured on the Arc iGPU (15.4 GB shared memory):

- The T5 text encoder (4.5 GB) aborts the process when compiled for the GPU; the
  transformer (66.76 s), VAE decoder (40.33 s) and VAE encoder (15.64 s) compile on the GPU
  on their own. So text encoder CPU, transformer + VAE GPU.
- With those devices: load 436.63 s cold, 196.90 s with the compile cache warm; a 17-frame
  512x512 8-step clip takes 310.65 s the first time in a process and 88.58 s / 95.54 s
  afterwards; the mp4 decodes to 17 frames at 24 fps.
- `POST /api/vision/generate-video` with the default model id now resolves to the installed
  folder and returns a 23,539 byte mp4 (that run was on the CPU fallback path, 384.9 s).
- The studio pane produced a playable `<video>` element (CPU fallback path) in 852.4 s.
- Still open: the studio flow with the storyboard LLM loaded and the GPU video path
  together. On this 16 GB machine the run dropped to 0.5 GB free RAM after 12 min and was
  stopped. A machine with more memory, or evicting the chat engine before a video request,
  is the fix - not decided yet.

## Also open, in priority order

1. Real device pass (iPad Safari, Android Chrome); everything so far is Chromium
   emulation with touch and DPR 2.
2. Ultra widths (1920, 2560) through the six chat states.
3. Compaction during an active stream; LoRA with non-zero weights.
4. Light theme is intentionally absent (dark-only profile in the library).
5. Semantic quality of generated image and video frames is UNVERIFIED: no vision check ran
   (the shared vision tool answered "needs a linked account"; the local VLM exists at
   `internvl2-1b-int4-ov` but was not used for this).
6. The studio video pane sends the route defaults (25 steps, guidance 7.5) and only offers
   16/24/32 frames; the model card example is guidance 3.0 with 8n+1 frames (the measured
   runs used 17 frames, 8 steps, guidance 3.0). No steps/guidance control exists in the
   pane.
7. Disk: `D:\ai-models\ltx-src` holds 237 GB from the abandoned re-export and
   `D:\venvs\ltx` about 7 GB; both are unused now.

## Working rules that paid off this session

- Red-first: the reasoning-leak bug, the adapter-list bug, the image-preview bug, the
  vision-model bug, the ignored per-component video devices and the video model fallback
  each got a failing test before the fix.
- Every audit false positive was removed by making the measurement stricter, not by
  relaxing the threshold (OCR ink on pixels, scroller-aware overlap, trap only on
  fields).
- Numbers never come from a vision-language model; only from the DOM, OCR boxes or
  result files.
- Set `ARC_CACHE_DIR=D:\ai-models\arc-runner-cache` in every shell: without it the
  compile cache lands on `C:` (7.4 GB appeared there in one session).
