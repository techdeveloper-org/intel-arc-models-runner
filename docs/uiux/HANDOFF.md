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

## Video quality (follow-up on the same day)

The first clips were mush: a middle-frame Laplacian variance of 1.5 to 6 with almost no
motion. `scripts/video_see.py` extracts frames, measures sharpness and asks the local
InternVL VLM what each frame shows; that is how the clip was judged without a person
watching it. Measurements in `MEDIA_RUNS.md`: the terse still-life prompt stayed soft at
8, 25 and 40 steps and at guidance 3.0 and 7.5, while a motion-rich prompt at the same
settings measured 80 to 250 in the same engine. Route defaults are now the model card's
(25 frames, 25 fps, 20 steps, guidance 3.0, card negative prompt), the pane offers 25/17/9
frames, and the route keeps one loaded video engine per model folder and device mix.
Route with the new defaults: 200, 115,020 byte mp4, Laplacian variance 50.7 to 57.4, 647.3 s
cold.

## Also open, in priority order

1. Real device pass (iPad Safari, Android Chrome); everything so far is Chromium
   emulation with touch and DPR 2.
2. Ultra widths (1920, 2560) through the six chat states.
3. Compaction during an active stream; LoRA with non-zero weights.
4. Light theme is intentionally absent (dark-only profile in the library).
5. Semantic quality of generated image and video frames is UNVERIFIED: no vision check ran
   (the shared vision tool answered "needs a linked account"; the local VLM exists at
   `internvl2-1b-int4-ov` but was not used for this).
6. The studio video pane still has no steps, guidance or resolution control: it sends the
   route defaults, which now match the model card. Prompt wording matters a lot (see the
   quality table in `MEDIA_RUNS.md`): a terse still-life prompt gives a soft, static clip.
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
