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
- Video generation (`/api/vision/generate-video`, model `ltx-video`): not run, it
  produces a multi-megabyte clip and was out of scope for this pass.
- Studio's script/storyboard generation.

## Studio storyboard (real run)

`python scratch/uiux/studio_video_runs.py --skip-video`

| Reading | Value |
|---|---|
| wall time | 61.4 s |
| scene cards rendered | 2, count pill reads "2" |
| first scene title | "Segment 1: Create a 20-second tech e..." |
| first narration | "Welcome to part 1. Today we explore..." |
| page errors | none |

The storyboard comes from the local model through `/v1/studio/plan`; the cards, the
count pill and the editable title/narration fields all filled in.

## Video generation: blocked by an incomplete model on this machine

`models/ltx-video` exists but does not contain `model_index.json`, so the engine
refuses it:

```
ModelLoadError: Failed to load video model at 'D:\ai-models\arc-runner\ltx-video'
on device 'GPU': Check 'file.is_open()' failed ... Failed to open
"D:\ai-models\arc-runner\ltx-video\model_index.json"
```

That is an honest machine state, not a UI defect: the pane sent the request, the
worker ran, and the error surfaced. To verify video the model folder needs to be
completed (or re-downloaded with `local_dir` like the other weights).

Two capture notes: the video sub-pane is hidden until its subnav button is pressed
(`#btn-subnav-vid`), and a second run on the same port fails with WinError 10048
until the first server exits.
