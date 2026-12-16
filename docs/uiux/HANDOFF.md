# Handoff: studio UI/UX rebuild state

Last session finished with 9 commits on issue #103. Everything below is measured;
nothing is claimed that a script did not produce.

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
| Studio storyboard | `python scratch/uiux/studio_video_runs.py --skip-video` - 2 scenes, 61.4 s |

## The one open task

Video generation is unverified because `models/ltx-video` is empty. The project
already knows how to build it:

```
python scripts/live/run_live_video_benchmarks.py --model ltx-video --download
```

Source repo is `Lightricks/LTX-Video` (2B, FP16 IR, ~4.2 GB) and the download runs an
optimum-intel OpenVINO export, so it is a long job (tens of minutes).

Blocker found: the export needs `optimum-cli`, which is not installed in this Python
environment:

```
RuntimeError: optimum-cli not found. Install it with: pip install optimum[openvino]
```

So the order is: `pip install optimum[openvino]` (heavy, pulls a matching openvino
version - check it still matches 2026.5 before exporting), then the download command
above, then `python scratch/uiux/studio_video_runs.py`. Once the folder
holds `model_index.json`, rerun:

```
python scratch/uiux/studio_video_runs.py
```

and add the reading to `docs/uiux/MEDIA_RUNS.md`.

## Also open, in priority order

1. Real device pass (iPad Safari, Android Chrome); everything so far is Chromium
   emulation with touch and DPR 2.
2. Ultra widths (1920, 2560) through the six chat states.
3. Compaction during an active stream; LoRA with non-zero weights.
4. Light theme is intentionally absent (dark-only profile in the library).

## Working rules that paid off this session

- Red-first: the reasoning-leak bug, the adapter-list bug, the image-preview bug and
  the vision-model bug each got a failing test before the fix.
- Every audit false positive was removed by making the measurement stricter, not by
  relaxing the threshold (OCR ink on pixels, scroller-aware overlap, trap only on
  fields).
- Numbers never come from a vision-language model; only from the DOM, OCR boxes or
  result files.
