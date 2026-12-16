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

Status of that install: optimum 2.3.1, optimum-intel 2.4.0 and diffusers 0.43.0 are
now installed and openvino stayed at 2026.5.0 (openvino-genai 2026.5.0.0 intact).

Remaining blocker, measured: this machine has a **second site-packages tree at
`C:\Lib\site-packages` that shadows the Python 313 one** (`sys.path` order puts it
before `C:\Python313\Lib\site-packages`). `optimum-cli` there raises
`ImportError: cannot import name 'resolve_revision' from 'huggingface_hub'`, so the
LTX export dies before downloading.

Two clean ways forward:
- export inside a fresh venv (`python -m venv D:envs\ltx`), install
  `optimum[openvino] diffusers` there and run `optimum-cli export openvino --model
  Lightricks/LTX-Video --task text-to-video D:/ai-models/arc-runner/ltx-video`;
- or repair the shadowed tree (`pip install -U --target C:\Lib\site-packages
  huggingface_hub`) and confirm nothing else imports from it.

### Progress on the venv route (measured)

`D:envs\ltx` exists (~7 GB) and the repo is fully downloaded and cached at
`D:i-models\hf\huggingface\hub\models--Lightricks--LTX-Video` (27 GB, all
variants of the repo, so a retry does not re-download).

Three real failures were cleared in the venv, and one remains:

1. `huggingface-hub` had to be `<1.0` (diffusers requirement) - done, 0.36.x.
2. `option[openvino]` needed `diffusers` 0.32.2 (0.39/0.43 ship an LTX pipeline that
   cannot resolve the T5 tokenizer component) plus `sentencepiece` - done,
   `LTXPipeline` imports cleanly now.
3. **Open failure**: the export process segfaults while loading the checkpoint
   shards ("Loading checkpoint shards 0/4"), before any OpenVINO model is written.
   Nothing reached `D:i-modelsrc-runner\ltx-video` (0 B).
   Suggested next probes: run the same load with `torch_dtype=float16` outside
   optimum (to see whether it is memory pressure on the 16 GB host or a
   torch/tokenizers ABI problem), and check `D:envs\ltx` torch build
   (`pip show torch`).

After the export produces `model_index.json`, run
`python scratch/uiux/studio_video_runs.py` and add the reading to MEDIA_RUNS.md. Once the folder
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

## Video: latest probe results (all measured, in order)

1. `LTXPipeline.from_pretrained('Lightricks/LTX-Video', dtype=float16)` in
   `D:\venvs\ltx` **does** load, at ~4 minutes per shard (4 shards, ~16 min total).
   So the pipeline itself is fine; the failure is elsewhere and time/memory bound.
2. A detached `optimum-cli export openvino` (PowerShell Start-Process, hidden window,
   own logs in `scratch/logs/ltx_detached_*.log`) failed within ~4 minutes with
   `TypeError: expected str, bytes or os.PathLike object, not NoneType` inside
   `diffusers\models\model_loading_utils.py:157 load_state_dict`. That points at a
   missing/None file path while diffusers resolves the cached snapshot - most likely
   because the previous killed load left the HF snapshot in a partial state (the
   27 GB cache under `models--Lightricks--LTX-Video` was written across two attempts).

Recommended next step (not yet done): delete that one cache folder and re-fetch with
`huggingface_hub.snapshot_download('Lightricks/LTX-Video', local_dir=...)` in one
uninterrupted detached run with `hf_xet` installed (`pip install hf_xet`) so the files
land quickly and completely, then export from that local_dir with
`optimum-cli export openvino --model <local_dir> --task text-to-video <dest>`.
Run it detached (PowerShell Start-Process or a scheduled task), because a tool-call
kill is what interrupted the two earlier attempts.
