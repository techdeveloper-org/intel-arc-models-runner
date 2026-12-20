# Using Claude Code with arc-runner

`arc-runner serve` answers the Anthropic Messages API (`POST /v1/messages`), so Claude Code can be pointed at it the way people point it at Ollama. The model is a local OpenVINO model, not a Claude model.

**Status of this guide.** The server side is covered by automated tests that use fake engines and by a run of the real app under uvicorn with raw sockets. Everything that depends on Claude Code's behaviour or on a real model is marked UNVERIFIED where it has not since been measured. Anthropic does not support routing Claude Code to non-Claude models; this works only as far as the wire protocol matches. The PowerShell commands in this guide were written for Windows PowerShell but were not executed on Windows (UNVERIFIED); the bash equivalents were run against the real app with a fake engine.

**Measured end to end (2026-12-17, Claude Code 2.1.336, qwen3-4b on the Arc iGPU).** Claude Code headless (`-p`, `--output-format stream-json`) created a file through the runner: the model emitted a `tool_use: Write` block, Claude Code executed it, and the file content verified. Cold first turn (full system-prompt prefill) took 140.2 s; the next turn with the same prefix took 3.6 s (GPU prefix caching), and a warm repeat run completed the whole create-file task in 9 s. Requirements observed: the server must know the Claude aliases (`ARC_MODEL_ALIASES` — set automatically when the launcher starts the server; an already-running server started without them 404s `claude-sonnet-4-5`), `ARC_CONTEXT_WINDOW` must exceed Claude Code's trimmed prompt (32768 passed and failed boundary-close across runs — size varies with dynamic sections), and headless mode needs `--allowedTools` or the Write stops at the permission prompt. The trimmed launcher prompt measured 11,968 input tokens on a plain create-file turn (server-side `messages usage` log line, added 2026-12-17), so ARC_CONTEXT_WINDOW=32768 holds roughly 18k tokens of headroom when the launcher's trims are all active; the one observed prompt-too-long failure came from a manual run without those trims. One fidelity note: the 4B model added a trailing period to the exact requested file text. Earlier session facts still stand: Claude Code's default untrimmed request is ~375 KB / 112 tools (~95k tokens) — always launch through `scripts/run-claude-code.sh`/`.ps1`, which trims tools, MCP servers, setting sources and dynamic sections.

**Measured 2026-12-20 (Claude Code 2.1.353, headless `-p --output-format json`, launcher trims on, 6 tools, qwen-2.5-1.5b on the Arc iGPU).** The trimmed request arrived at 31,543 input tokens plus `max_tokens` 2048, so the runner answered `400 invalid_request_error: prompt is too long: 33591 tokens (prompt plus max_tokens) > 32768 maximum context window` before any stream byte was sent. The same turn with `--max-tokens 1024` fit the window and answered correctly (one output token) in 341.5 s, i.e. ~93 tokens/s of prompt processing for this 31.5k prompt. With this Claude Code build the 32768 window has no headroom at the default 2048: pass `--max-tokens` 1024 or a model with a larger window (qwen3-4b states 40960 in its config). Both launchers cap max_tokens automatically to (context window - 12288 reserved prompt tokens), minimum 256: a 32768 window keeps the 2048 default (measured clean-project prompt 12,166-12,374 tokens; a 12,288 reserve would leave 20,480, plenty for 4 KB files), a 13312 window gets 1024, and the dry run prints the effective `MAX_TOKENS=`. A project directory holding a large CLAUDE.md sent 31,543 tokens: pass `--max-tokens` 1024 there, otherwise the runner answers 400 prompt is too long. The launcher's `--exclude-dynamic-system-prompt-sections` and tool trims were active for both runs.

**Recommended model (measured 2026-12-20).** `qwen-2.5-coder-3b`: its tokenizer template carries
tools, so tool calls arrive in the format the model was trained on; with the structured-output
schema the runner returns one valid JSON call per request (or an array for parallel calls).
Expected cost on the Arc iGPU in a clean project directory: ~12.2k prompt tokens, about 100 s
to the first token on the first request (prefill), follow-up turns ~5 s because the GPU prefix
cache reuses the prompt (measured: 20 turns in a row at 12.3k-16.3k input tokens). Decode 23
tok/s. A project directory holding this repo's CLAUDE.md sent 31,543 tokens; keep large
instruction files out of the working directory or pass `--max-tokens` 1024.

## The context window

The engines enforce a context window as a software budget: a request fails when `prompt tokens + max_tokens` exceeds it. The window is not fixed; each model supplies its own. It is resolved once per loaded model, in this order:

1. `ARC_CONTEXT_WINDOW`, a positive integer written with ASCII digits only (no sign, spaces, separators or exponent), at most 2097152 (2**21). Anything else, including `0`, `-1`, `8 `, `1e3`, non-ASCII digits and values above the cap, stops the server at start with a `ConfigurationError` before any model is loaded. At most 7 digits are allowed, leading zeros included (`08` is accepted, `00000008` is rejected). Empty means unset. `arc-runner serve` reports an invalid value as one line on stderr naming the variable and the range (the value is not echoed) and exits with code 2.
2. `max_position_embeddings` in `<model_dir>/config.json`. The file is treated as untrusted: size cap 1 MiB, must be a JSON object, the value must be a real positive integer (booleans, floats and strings are rejected). A value above 2097152 is clamped to it with a WARNING in the log. Rope scaling keys are ignored: only the number the config states is used.
3. `context_window` in `<model_dir>/arc_model_manifest.json`, the manifest written by `arc-runner pull` and `arc-runner convert`. It is validated the same way as `config.json`.
4. GGUF metadata inside `model.gguf` (`<architecture>.context_length`, e.g. `qwen2.context_length`) when the directory runs the `openvino-gguf` runtime. The container is the only place a GGUF-only model states its real window.
5. 4096 (the old default), with an INFO log line that says why (no source had a valid value).

A pulled `qwen-2.5-coder-3b` reports 32768 (measured) and `qwen-2.5-3b` likewise: its `config.json` and its GGUF metadata both state 32768 (measured). A pulled `llama-3.2-3b` is listed in the registry at 131072 (UNVERIFIED: its downloaded `config.json` was not inspected). The same resolved number is used when the tokenizer is rebuilt from a GGUF container, so the rebuilt tokenizer does not impose a smaller cap. Set `ARC_CONTEXT_WINDOW` explicitly if memory is tight.

The window used is written to the server log at INFO when the model loads. For a speculative pair (draft model) the target model's config decides; the draft's is not consulted.

```bash
ARC_CONTEXT_WINDOW=32768 arc-runner serve --default-model llama-3.2-3b
```

When a request exceeds the window the answer is still `400 invalid_request_error` beginning `prompt is too long: N tokens (prompt plus max_tokens) > M maximum context window`, now with the new `M`. Lower `CLAUDE_CODE_MAX_OUTPUT_TOKENS` or run `/compact` / `/clear` if you hit it.

**Memory warning.** The window is only a limit; nothing is preallocated for it, and the KV cache grows with the tokens actually used. A large window therefore lets a long prompt allocate a large KV cache, and on a laptop whose GPU shares 15 GB with the system this can run out of memory. This has **not been measured on the target laptop**; no safe window size is claimed. If you see out-of-memory errors, set `ARC_CONTEXT_WINDOW` lower, or consider `ARC_KV_CACHE_PRECISION=u8` only with caution: the one committed quality run on the Arc GPU with default settings (`docs/benchmarks/quality/kv_u8_qwen-2.5-1.5b.json`) was rejected by the GPU plugin (paged-attention block-size error, 0 passing prompts), so u8 is not recommended here. The KV footprint estimate uses `num_hidden_layers`, `num_key_value_heads` (or `num_attention_heads`) and `head_dim` (or `hidden_size / num_attention_heads`) from `config.json` and the element width of the KV precision setting; when the config lacks them the old 28 / 8 / 128 assumption is used, flagged as an assumption and logged at WARNING.

Still UNVERIFIED: that a model's `max_position_embeddings` is a length it handles well on this hardware, and the exact message text Claude Code keys its automatic compaction on (the runner uses Anthropic's style). `CLAUDE_CODE_AUTO_COMPACT_WINDOW` cannot match a small local window, so `/compact` remains the recovery.

## 0. Prerequisites (Windows, first time)

1. Install the runner. No release is published yet, so `pip install arc-runner` does not work; follow the README section "Option 3: Windows Native Setup" (`.\install.bat` from a checkout), then open a NEW terminal. If `arc-runner` is not found, use `python -m arc_runner.cli.main --version`.
2. Install Claude Code separately (see Anthropic's setup page); this repository does not install it and no install command is given here. Check with `claude --version`.

## 1. Start the server

Pull a model once, then serve it (see the README for model names). `arc-runner pull` downloads from Hugging Face (and automatically falls back to `registry.ollama.ai` when an OpenVINO Hugging Face repository is unavailable, packaging it for Intel Arc OpenVINO) into the unified models directory (`~/.arc-runner/models`, or `ARC_RUNNER_MODELS_DIR` if set), in a folder named after the alias. `arc-runner convert`, `arc-runner models`, and `arc-runner serve` all use that same unified directory regardless of your current working directory (or pass `--dir D` to `pull` and `--model-dir D` to `serve`). `arc-runner models` lists what is installed.

```bash
arc-runner pull llama-3.2-3b
arc-runner models
arc-runner serve --host 127.0.0.1 --port 11434 --default-model llama-3.2-3b
```

If Ollama already listens on 11434, use another port such as 11435 and change the URL below to match. Find the exact model name Claude Code must send:

```bash
curl http://127.0.0.1:11434/v1/models
```

Use a value of `data[].id`: copy it into `ANTHROPIC_MODEL` and `ANTHROPIC_DEFAULT_HAIKU_MODEL` (PowerShell: `curl.exe http://127.0.0.1:11434/v1/models`, UNVERIFIED, not run on Windows). After `arc-runner pull llama-3.2-3b` the id is `llama-3.2-3b`; a folder copied by hand is listed under its folder name if it contains a `*.xml` file. An unknown name returns `404 not_found_error` listing the local models. There is no silent fallback to another model.

Up-check: `curl http://127.0.0.1:11434/health` answers `{"status":"ok"}` (HTTP 200, no key needed, touches no model); `GET /` answers `Ollama is running`, also without a key. Neither proves a model is visible: `/v1/models` does (it needs the key when `ARC_API_KEY` is set).

## 2. Point Claude Code at it

### Recommended: Use the isolated launcher script (keeps your existing Claude Code login untouched)

Use the built-in launcher script so all `ANTHROPIC_*` overrides are scoped **only to that session** via process-level environment variables and an ephemeral `--settings` file. Your existing `claude.ai` OAuth login, `~/.claude/settings.json`, `~/.claude/.credentials.json`, and persistent shell variables are never modified.

**Windows PowerShell:**

```powershell
.\scripts\run-claude-code.ps1 -Model qwen-2.5-coder-3b -StartServer
```

Or run against a project folder when `arc-runner serve` is already running:

```powershell
.\scripts\run-claude-code.ps1 -Model qwen-2.5-coder-3b -ProjectDir C:\path\to\your\project
```

**Bash / Linux / macOS:**

```bash
./scripts/run-claude-code.sh --model qwen-2.5-coder-3b --start-server
```

Pass `-DryRun` (PowerShell) or `--dry-run` (Bash) to inspect the resolved configuration before launching `claude`.

The launcher also trims what a small local model has to read, because every MCP tool definition and unused built-in tool costs prompt tokens that this model cannot spare:

- `--strict-mcp-config` is always passed, so MCP servers from your global or project config are **not** loaded. Opt in explicitly with `-McpConfig <path>` (PowerShell) or `--mcp-config <path>` (Bash).
- `--tools` restricts the built-in tools to `Read,Edit,Write,Bash,Glob,Grep` by default. Change it with `-Tools` / `--tools` (for example `-Tools "Read,Edit,Write,Bash"`).
- `--effort low` keeps the session at the lowest effort level by default. Change it with `-Effort` / `--effort` (`low`, `medium`, `high`, `xhigh`, `max`).
- `--setting-sources project,local`, `--disable-slash-commands`, and `--exclude-dynamic-system-prompt-sections` are passed by default so global `~/.claude/CLAUDE.md`, `~/.claude/rules/`, and skill lists do not bloat turn 1. Override with `-SettingSources` / `--setting-sources` or `-AllowSlashCommands` / `--allow-slash-commands`.
- `-StartServer` / `--start-server` passes `--default-model` so the model compiles and loads before the interactive session opens. On GPU, `OpenVINOGenAIEngine` enables `SchedulerConfig.enable_prefix_caching = True` by default (opt out with `ARC_PREFIX_CACHING=off`) so repeated system-prompt/tool prefixes are reused across turns.

```powershell
.\scripts\run-claude-code.ps1 -Model qwen-2.5-coder-3b -Tools "Read,Edit,Bash" -Effort low
```

### Manual environment setup (per shell session)

Bash:

```bash
export ANTHROPIC_BASE_URL=http://127.0.0.1:11434
export ANTHROPIC_AUTH_TOKEN=local
export ANTHROPIC_MODEL=llama-3.2-3b
export ANTHROPIC_DEFAULT_HAIKU_MODEL=llama-3.2-3b
export CLAUDE_CODE_MAX_OUTPUT_TOKENS=2048
export CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS=1
export CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1
export CLAUDE_CODE_ATTRIBUTION_HEADER=0
claude
```

Windows PowerShell:

```powershell
$env:ANTHROPIC_BASE_URL = "http://127.0.0.1:11434"
$env:ANTHROPIC_AUTH_TOKEN = "local"
$env:ANTHROPIC_MODEL = "llama-3.2-3b"
$env:ANTHROPIC_DEFAULT_HAIKU_MODEL = "llama-3.2-3b"
$env:CLAUDE_CODE_MAX_OUTPUT_TOKENS = "2048"
$env:CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS = "1"
$env:CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC = "1"
$env:CLAUDE_CODE_ATTRIBUTION_HEADER = "0"
claude
```

| Variable | Why |
|:---|:---|
| `ANTHROPIC_BASE_URL` | Host and port only, no `/v1`; Claude Code appends `/v1/messages` itself. |
| `ANTHROPIC_AUTH_TOKEN` | Sent as `Authorization: Bearer`. Any value works unless `ARC_API_KEY` is set (below). Preferred over `ANTHROPIC_API_KEY`, which makes interactive Claude Code ask once to approve the key. |
| `ANTHROPIC_MODEL` | The local model name from `/v1/models`. Claude Code does not validate it at start; a typo fails on the first request. |
| `ANTHROPIC_DEFAULT_HAIKU_MODEL` | Background tasks may use the "haiku" alias; pin it to the local model. `ANTHROPIC_SMALL_FAST_MODEL` is deprecated. |
| `CLAUDE_CODE_MAX_OUTPUT_TOKENS` | Claude Code assumes 32000 for unknown models. Set it well below the context window in use (see above). The runner rejects `max_tokens` above 32768 with a 400. |
| `CLAUDE_CODE_AUTO_COMPACT_WINDOW` | Claude Code assumes a 200K context for unknown model names and cannot learn a smaller one from the server. The documented minimum is 100000, so it cannot match a smaller local window; `/compact` is the recovery. |
| `CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS` | Strips beta fields. The runner ignores them anyway; this only avoids sending them. |
| `CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC` | No telemetry or update checks while working locally. |
| `CLAUDE_CODE_ATTRIBUTION_HEADER=0` | Omits a per-request attribution block at the start of the system prompt. Anthropic's docs recommend 0 when prefix caching matters; whether this runner's prefix reuse benefits was not measured. |
| `CLAUDE_CODE_ENABLE_GATEWAY_MODEL_DISCOVERY=1` (optional) | Makes Claude Code call `GET /v1/models`, which the runner serves. Off by default; not tested here. |

Settings in `~/.claude/settings.json` (`env` block) override shell exports.

`$env:` values last one PowerShell window and must be set in the window that runs `claude`. To avoid retyping, put the same names in the `env` block of `~/.claude/settings.json` (`%USERPROFILE%\.claude\settings.json`):

```json
{"env": {"ANTHROPIC_BASE_URL": "http://127.0.0.1:11434", "ANTHROPIC_AUTH_TOKEN": "local", "ANTHROPIC_MODEL": "llama-3.2-3b", "ANTHROPIC_DEFAULT_HAIKU_MODEL": "llama-3.2-3b"}}
```

A project `.claude/settings.json` env block applies only after Claude Code's trust prompt. `setx` is not suggested (not verified).

### If Claude Code asks you to log in or for an API key

- `ANTHROPIC_AUTH_TOKEN` and `ANTHROPIC_API_KEY` take precedence over a saved claude.ai login. `ANTHROPIC_AUTH_TOKEN` takes effect without an approval prompt; `ANTHROPIC_API_KEY` makes interactive Claude Code ask once to approve the key (declining ignores the key silently).
- UNVERIFIED: whether `ANTHROPIC_AUTH_TOKEN` alone suppresses the first-run onboarding or login screen on a fresh Claude Code install. Set the variables BEFORE the first `claude` launch. If a login screen still appears, do not log in with a real Anthropic account (traffic would then go to Anthropic, not the local server); report it. Inside Claude Code, `/status` shows an "Anthropic base URL" line when the variable is set.
- Precaution (interaction with `ANTHROPIC_AUTH_TOKEN` UNVERIFIED): clear a stale key before launching. PowerShell: `Remove-Item Env:ANTHROPIC_API_KEY -ErrorAction SilentlyContinue`; bash: `unset ANTHROPIC_API_KEY`. PowerShell lines are UNVERIFIED (not run).

### With `ARC_API_KEY`

When the server runs with `ARC_API_KEY` set, every route except `/`, `/health`, `/docs`, `/openapi.json`, `/static/*` and the `GET`/`HEAD /api/hello` probe needs the key. For `/v1/messages` the key may arrive in `Authorization: Bearer <key>` or in `x-api-key: <key>`; a match in either header is accepted (both are always compared, in constant time). Set `ANTHROPIC_AUTH_TOKEN` (or `ANTHROPIC_API_KEY`) to the same value. A wrong or missing key returns `401 authentication_error`. The `HEAD /api/hello` startup probe is answered without the key.

The server also checks the `Host` header (see `ARC_ALLOWED_HOSTS` in `docs/deployment.md`): `127.0.0.1`, `localhost` and any IP address are accepted, so `ANTHROPIC_BASE_URL=http://127.0.0.1:11434` or `http://localhost:11434` needs no change. If you point `ANTHROPIC_BASE_URL` at a host name (for example a machine name on your LAN), add that name to `ARC_ALLOWED_HOSTS` on the server or the request gets `421`. Claude Code and the Anthropic SDK send `Content-Type: application/json` and no `Origin` header, so the content-type and origin checks do not affect them.

## 3. Smoke tests with curl

Bash, blocking:

```bash
curl -s "http://127.0.0.1:11434/v1/messages?beta=true" \
  -H "content-type: application/json" -H "anthropic-version: 2023-06-01" -H "authorization: Bearer local" \
  -d '{"model":"llama-3.2-3b","max_tokens":64,"messages":[{"role":"user","content":"Say hi"}]}'
```

Expected shape (verified with a fake engine only; real-engine text and usage UNVERIFIED): `{"id":"msg_...","type":"message","role":"assistant","model":"<name>","content":[{"type":"text","text":"..."}],"stop_reason":"end_turn","stop_sequence":null,"usage":{}}`; `usage` is `{}` unless the engine measured counts.

Bash, streaming (`-N` turns off curl's buffering; you should see `event: message_start`, then deltas, then `event: message_stop`):

```bash
curl -sN "http://127.0.0.1:11434/v1/messages" \
  -H "content-type: application/json" -H "authorization: Bearer local" \
  -d '{"model":"llama-3.2-3b","max_tokens":64,"stream":true,"messages":[{"role":"user","content":"Say hi"}]}'
```

Token counting (measured with the engine tokenizer on the exact prompt, never estimated):

```bash
curl -s http://127.0.0.1:11434/v1/messages/count_tokens \
  -H "content-type: application/json" \
  -d '{"model":"llama-3.2-3b","messages":[{"role":"user","content":"Say hi"}]}'
```

Expected: `{"input_tokens":N}`.

Tools smoke test (bash). Expect a `text` block, then a `tool_use` block (`"id":"toolu_..."`, `"name":"get_weather"`, an `input` object) and `"stop_reason":"tool_use"`; that shape was seen with a fake engine, with a real model it is UNVERIFIED:

```bash
curl -s http://127.0.0.1:11434/v1/messages -H "content-type: application/json" \
  -d '{"model":"llama-3.2-3b","max_tokens":64,"tools":[{"name":"get_weather","description":"Get weather","input_schema":{"type":"object","properties":{"city":{"type":"string"}}}}],"messages":[{"role":"user","content":"Weather in Pune?"}]}'
```

PowerShell (UNVERIFIED, not run on Windows; write the body to a file to avoid quoting problems; use `curl.exe`, not the `curl` alias):

```powershell
Set-Content -Path body.json -Encoding ascii -Value '{"model":"llama-3.2-3b","max_tokens":64,"messages":[{"role":"user","content":"Say hi"}]}'
curl.exe -s http://127.0.0.1:11434/v1/messages -H "content-type: application/json" -H "authorization: Bearer local" --data-binary "@body.json"

Set-Content -Path stream.json -Encoding ascii -Value '{"model":"llama-3.2-3b","max_tokens":64,"stream":true,"messages":[{"role":"user","content":"Say hi"}]}'
curl.exe -sN http://127.0.0.1:11434/v1/messages -H "content-type: application/json" -H "authorization: Bearer local" --data-binary "@stream.json"

# tools: put the tools body above into tools.json the same way
curl.exe -s http://127.0.0.1:11434/v1/messages -H "content-type: application/json" --data-binary "@tools.json"
```

## 4. What is implemented

- `POST /v1/messages`, blocking and streaming; the query string (`?beta=true`) is ignored. Message ids are `msg_...`.
- Request fields: `model`, `max_tokens` (1 to 32768, required), `messages` (string or block content: `text`, `tool_use`, `tool_result`; `role: "system"` entries inside `messages` are accepted), `system` (string or text blocks), `stream`, `temperature` (0 to 2), `top_p`, `top_k` (0 means unset), `stop_sequences`, `tools`, `tool_choice`.
- Unknown fields are never rejected: `thinking` (including `adaptive`), `output_config`, `context_management`, `metadata`, `cache_control` anywhere, beta tool fields. `anthropic-beta` and other `anthropic-*` headers are ignored. Replayed `thinking` blocks in history are dropped.
- Streaming events in this order: `message_start`, per block `content_block_start`, `content_block_delta`, `content_block_stop`, then `message_delta` (stop reason and usage), `message_stop`. `ping` events are sent every 10 seconds while the engine is silent (slow prefill) so Claude Code's idle watchdog does not abort. No `thinking` blocks are ever produced. A failure after the stream started is sent as `event: error` and the stream ends without `message_stop`.
- Errors use `{"type":"error","error":{"type","message"},"request_id"}` with 400 `invalid_request_error`, 401 `authentication_error`, 404 `not_found_error`, 413 `request_too_large` (body above 64 MiB), 429, 500 `api_error`, 504 `timeout_error`, 529 `overloaded_error`. A prompt that does not fit the context window returns HTTP 400 before any stream bytes are sent.
- `HEAD` and `GET /api/hello` return 200 (Claude Code's connection probe). `GET`/`HEAD /health` return 200 `{"status":"ok"}` (liveness only).
- `POST /v1/messages/count_tokens` returns `{"input_tokens": N}` measured by the engine tokenizer. If the loaded engine has no tokenizer it returns `404 not_found_error` ("token counting is unavailable") and no number; Claude Code falls back to its own estimate (documented behaviour for a missing endpoint).
- Usage: `usage.input_tokens` and `usage.output_tokens` appear only when the engine measured them. When it did not, the `usage` object is empty rather than zero-filled. Whether Claude Code accepts an empty `usage` is UNVERIFIED.
- Engine access per model is serialised: a second request waits for the first. When the client disconnects the engine stream is closed at the next token; work already inside a prefill cannot be interrupted.

**Decoding default (measured 2026-12-20).** Claude Code sends no `temperature`; `/v1/messages`
answers with temperature 0.0 (greedy decoding) when the field is omitted, instead of the engine
default 0.7 / top_p 0.9 / top_k 40, so tool calls and code are stable across rewrites.

## 5. Tools

Claude Code needs tool calls to read and edit files. The runner supports them as follows, and tool quality depends entirely on the model:

1. The Anthropic `tools` are written into the system prompt as a compact, deterministic instruction (one JSON line per tool: name, description, `input_schema`). If an engine ever provides `render_chat_with_tools(messages, tools)` and its tokenizer template supports tools, that is used instead; no engine in this repository provides it today, so the instruction is always used.
2. When tools are declared, the request's engine config carries a JSON schema built from them
   (one object per tool: name const plus that tool's input_schema), applied through OpenVINO
   GenAI's `StructuredOutputConfig(json_schema=...)` so the reply is one valid JSON call object.
   Measured 2026-12-20 on qwen-2.5-coder-3b: free decoding produced fenced JSON with raw quotes,
   triple-quoted docstrings or unterminated blocks; schema-constrained decoding returned
   `{"name": "Write", "arguments": {...}}` and the runtime that lacks the class falls back
   to the old free-decoding path. The model is told to answer a call as
   `<tool_call>{"name": "<tool>", "arguments": {...}}</tool_call>`. Only that exact format is accepted: the name must be a declared tool, `arguments` must be a JSON object, no other keys. A fenced or bare JSON object of the same shape is also accepted, and a string value whose inner
double quotes are unescaped (for example a Python triple-quoted docstring) is repaired before
parsing: measured 2026-12-20 with qwen-2.5-coder-3b, which emitted a raw-quote docstring inside a
fenced JSON call and got the file created after the repair. Parallel calls in one turn are supported: the schema accepts one call object or an array of call objects, and the parser reads a top-level JSON array of calls into separate tool_use blocks (measured 2026-12-20 on qwen-2.5-coder-3b: free decoding emitted two Write calls in one reply, and an array-constrained decode returned a valid two-element array). Prose such as "I would call X", partial or malformed JSON, an unclosed tag, an unknown tool, or one bad block among several turns the whole answer into plain text. Nothing is ever invented from prose. Valid calls become `tool_use` blocks (`toolu_...` ids, `stop_reason: tool_use`; streamed as `content_block_start` with empty `input`, then `input_json_delta`).
3. `tool_use` and `tool_result` blocks in the history are rendered back as `<tool_call>` and `<tool_response id=... name=...>` text.
4. `tool_choice`: `{"type":"none"}` hides the tools and disables parsing. `any` and `tool` are accepted but not enforced.

Small models often ignore the format or produce bad arguments (UNVERIFIED for the models in this repository; not measured). Claude Code's tool list is large, so the system prompt is large; the time to first token with such a prompt on a 15 GB laptop has not been measured and no number is given here. Measured results exist only in the committed files under `docs/benchmarks/`.

## 6. Not supported

- Images and documents (`image`, `document` blocks, also inside `tool_result`): `400 invalid_request_error`, because there is no vision path behind this route. A conversation that already contains an image keeps failing until `/clear` or `/compact` removes it.
- Unknown block types in messages: 400 naming the type.
- `thinking` output, prompt caching (`cache_control` is ignored, so nothing is cached), citations, batches, the models-beta fields.
- `stop_reason: stop_sequence`: the engine does not report which stop string ended the output, so it is reported as `end_turn`. `max_tokens` is reported when the engine says it stopped for length (streaming) or when the measured completion count reached `max_tokens` (blocking).
- Assistant prefill (a trailing assistant message is rendered as a finished turn, not continued).
- `max_tokens` above 32768: `400` that names the limit.

## 7. Troubleshooting

| Symptom | Cause and fix |
|:---|:---|
| `404 not_found_error: model: X (not found; available local models: ...)` | `ANTHROPIC_MODEL` is not a name from `/v1/models`. Fix the variable; also set `ANTHROPIC_DEFAULT_HAIKU_MODEL`. |
| `401 authentication_error` | `ARC_API_KEY` is set on the server. Set `ANTHROPIC_AUTH_TOKEN` (or `ANTHROPIC_API_KEY`) to the same value in the shell that starts `claude`; `~/.claude/settings.json` `env` overrides the shell. |
| `400 prompt is too long: ...` | The prompt plus `max_tokens` does not fit the engine's context window (see "The context window"). Lower `CLAUDE_CODE_MAX_OUTPUT_TOKENS`, run `/compact` or `/clear`, or raise `ARC_CONTEXT_WINDOW`. A model without a usable `config.json` falls back to 4096 tokens, which cannot hold Claude Code's own prompt. |
| `400 max_tokens: ... exceeds the maximum of 32768` | Lower `CLAUDE_CODE_MAX_OUTPUT_TOKENS`. |
| `400 ... content is not supported by this runner` | An image or document is in the request. `/clear` or `/compact`. |
| Tool calls are ignored, or code is printed instead of edited | The model did not answer in the `<tool_call>` format, so the answer was returned as text. Try a larger or tool-tuned model; check `curl` with a `tools` array to see the raw text. |
| "API returned an empty or malformed response" | The URL probably points at something else (a proxy, another service on the port). `curl` the smoke test above against the same URL. |
| Long silence on the first request | The model is compiled on first use. Headers are not sent until the engine produces its first event or ten seconds pass; Claude Code waits up to `API_TIMEOUT_MS` (default 600000) for headers. |
| Port 11434 in use | Ollama is running. Use `--port 11435` and update `ANTHROPIC_BASE_URL`. |

## 8. UNVERIFIED summary

- Everything about Claude Code's runtime behaviour against this server: it was not run. The protocol details came from Anthropic's public documentation as read on 2026-10-30.
- That Claude Code accepts an empty `usage` object, a 404 from `count_tokens` and a 401 from `/api/hello`.
- The exact wording Claude Code recognises for automatic compaction after a context-length 400.
- The quality of tool calling for any model here, and time to first token with Claude Code's system prompt on any hardware.
- Real-model streaming behaviour: tests use fake engines; the OpenVINO engine's stream was not exercised through this route.


## Windows model picker

Run `scripts\run-claude-code.bat` (also supports double-click), or
`powershell -ExecutionPolicy Bypass -File .\scripts\run-claude-code.ps1`.
Choose an installed model by number or name. The launcher checks
`D:\ai-models\arc-runner` by default; `-ModelsDir` or `ARC_RUNNER_MODELS_DIR`
overrides it. Qwen3 and Gemma appear when installed.

When the default local server is unavailable, the launcher starts it in a new
CMD window with the chosen model. Exiting Claude Code stops that server and its
window. An already running server is reused and left running. For a custom
`-BaseUrl`, use `-StartServer` explicitly if a local server needs starting.
Startup waits without a time limit by default and reports progress every 15 seconds.
Use Ctrl+C to cancel, or `-StartupTimeoutSeconds 600` to impose a limit.
Gemma 3 multimodal exports with separate text embeddings use `VLMPipeline` for
text requests; their context limit comes from `text_config.max_position_embeddings`.
Restart a running server after updating the runner so it loads this pipeline fix.

To skip the menu: `scripts\run-claude-code.bat -Model qwen3-4b` or
`scripts\run-claude-code.bat -Model gemma-3-12b-it-int4-ov`.
BAT forwards all arguments to the PowerShell script.

## Running claude-global-library agents on the runner

`scripts/run-library-agent.sh --agent <name> --library <library dir> -- <claude args>` flattens a
library agent for a local session: the agent body becomes `--append-system-prompt`, the
front-matter tools become `--tools`/`--allowedTools` (internet-dependent tools are dropped with a
note), and the session starts inside the library so skills stay reachable through Read/Glob/Grep.
Verified end to end on qwen3-4b: the tax-optimizer-agent answered the 80C question correctly
(₹1,50,000 old regime; not allowed in the new regime), 121.6 s warm.

**Measured on effort levels (qwen3-4b, iGPU).** `low` is the working default: correct answers,
~2 min per grounded turn. `medium` hung past 700 s without emitting a first turn (uninvestigated);
`high` behaved like `low` but no better. Use `low`.

**Measured on skill grounding.** The library's SKILL.md files are ~36 KB (~10k tokens). After a
full `Read` of one, the next turn's long-context prefill degraded to ~20 tok/s and ran past
9 minutes - the 32768 window plus iGPU prefill cannot carry a full skill per turn. The working
pattern is Grep: the agent grepped `80C` inside the skill and answered from the matched lines
(274 s total, correct, quoted line). Prompt agents to Grep, never full-Read a skill.

**Measured on a two-agent file-handoff workflow (low effort).** The plumbing worked: agent 1
wrote `step1_regime.md`, agent 2 read it. Quality did not survive the 4B model: step 1 listed a
home-loan interest deduction under Section 80C (should be 24(b)), typed ₹25,00,000 for a ₹25,000
80D premium, put 80CCD(1B) in the new regime (it does not belong there), and produced
internally inconsistent totals; agent 2 answered in text and never wrote its output file. Honest
verdict: local 4B agents are fine for single focused questions with grounded retrieval, and not
yet trustworthy for unsupervised multi-agent tax arithmetic. A larger model (qwen3-8b measured
5.5 min per agent turn on this iGPU) or human review of every number is required.
