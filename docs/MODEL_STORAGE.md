# Model storage: D drive, with junctions

The C drive held 4.9 GB of free space before this move. Model weights now live on
D and the old paths still resolve, so no code changed.

## Where the weights are now

| Root | Old path (still valid) | Real location | Size |
|---|---|---|---|
| Project models | `<repo>\models` | `D:\ai-models\arc-runner` | 27.9 GB |
| Hugging Face cache | `C:\Users\techd\.cache\huggingface` | `D:\ai-models\hf\huggingface` | 293 MB |
| Ollama store | `C:\Users\techd\Downloads\intel-ai\models\gpu` | `D:\ai-models\ollama` | empty |
| Compile cache (`ARC_CACHE_DIR`) | `C:\Users\techd\.arc-runner\cache` | `D:\ai-models\arc-runner-cache` | 30.8 GB |
| Pip cache (`PIP_CACHE_DIR`) | `C:\Users\techd\AppData\Local\pip\cache` | `D:\ai-models\pip-cache` | 590 MB |

D free space after the move: **711 GB**. C free space: **12 GB** (was 4.9 GB).

## How the old paths keep working

Each old path is a directory junction (`New-Item -ItemType Junction`), so the
runner, Hugging Face and Ollama all keep reading the path they always read. The
files themselves are on D; nothing is duplicated.

Environment variables were set at user scope so future downloads also land on D:

- `HF_HOME = D:\ai-models\hf\huggingface`
- `OLLAMA_MODELS = D:\ai-models\ollama`
- `ARC_CACHE_DIR = D:\ai-models\arc-runner-cache` (OpenVINO compile cache; without it the engine writes to `C:\Users\techd\.arc-runner\cache`)
- `PIP_CACHE_DIR = D:\ai-models\pip-cache`

A process that was already running keeps its old environment until it restarts.

## Verify

```
python scripts/check_model_storage.py
```

It resolves every root (weights and caches) through its link, prints the real drive
and the free space, and warns when a root is still on C with less than 20 GB free.

## Undo

```
# from an elevated prompt, if a path ever has to go back to C
rmdir "D:\path\to\junction"
move "D:\ai-models\..." "C:\original\path"
```

Delete the junction, never the contents: deleting through a junction removes the
weights on D.
