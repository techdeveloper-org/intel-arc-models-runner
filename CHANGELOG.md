# Changelog

All notable changes to this project are documented in this file. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses [Semantic Versioning](https://semver.org/). Tracking issue: [#42](https://github.com/techdeveloper-org/intel-arc-models-runner/issues/42).

## [Unreleased]

### Added
- Structured JSON schema for Anthropic tool calls: `GenerationConfig.structured_json_schema` wired to OpenVINO `StructuredOutputConfig`; `/v1/messages` builds one schema for single-object or array (parallel) calls.
- Template-native tool messages: `render_chat` preserves `tool_calls`, `anthropic_convert` emits assistant `tool_calls` + `role: "tool"` messages for the model template, and a lenient backtracking JSON parser handles malformed tool-call output (key-colon tolerance, 512-candidate cap, oversized bodies skipped).
- `StreamSegmenter` tracks streamed JSON arrays for parallel calls and exposes `call_complete`; greedy temperature 0.0 default on `/v1/messages` when the client omits it.
- Claude Code launchers: default model `qwen-2.5-coder-3b`, automatic `max_tokens` cap (reserve 12288 prompt tokens, minimum 256) with `MAX_TOKENS=` printed in dry-run, new Windows batch launcher `scripts/run-claude-code.bat`.
- Context window: `resolve_context_window` reads `text_config.max_position_embeddings` for multimodal model configs.
- Baseline JSON `docs/benchmarks/quality/ov_baseline_pre_diskfix.json` and updated `docs/claude-code.md`, `docs/delivery/RESUME.md` (v1.52.0), `docs/delivery/INDEX.md`, `docs/OPENVINO_UPSTREAM_GAPS_AND_PR_ROADMAP.md`.

### Fixed
- Tool-call parser depth-bomb hang (deeply nested JSON now returns None instead of recursing without bound).

## [0.3.5] - 2026-12-06

### Changed
- feat(installer): updated default patched OpenVINO wheel in `install.ps1` to `techdeveloper-org/openvino` `v2026.5.0-arc.2` (`openvino-2026.5.0-21-cp313-cp313-win_amd64.whl`), bundling:
  - `intel_gpu` compressed KV-cache `get_state()` and `set_state()` support (INT8/INT4, planar & `InterleavedScalesZP`), unblocking dual-silicon GPU+NPU speculative decoding (`openvino#6`).
  - `intel_npu/npuw` automatic routing for stateful dynamic-shape LLMs under `NPU_USE_NPUW=YES` and dynamic-shape guards in partitioning (`openvino#5`).
  - `intel_npu` `pfnCreate2` serialization and transient Level Zero race retry (`openvino#7`).

### Fixed
- fix(scripts): `scripts/verify/verify_gap11_greedy_regression.py` now resolves `ROOT` via `.parent.parent.parent` so `models/` and `docs/benchmarks/results/` point to the repository root (#90).

## [0.3.4] - 2026-12-04

### Changed
- feat(speculative): `HybridSpeculativeEngine.load_model()` now honors `ARC_KV_CACHE_PRECISION` (e.g., `u4`/`u8`) and explicit `KV_CACHE_PRECISION` kwargs on GPU instead of unconditionally overriding to `"f16"`, preserving `"f16"` as the default.

## [0.3.3] - 2026-12-03

### Changed
- feat(packaging): promoted `[gguf]` (`transformers>=4.36,<5`, `tokenizers>=0.15,<1`) and `[video]` (`imageio>=2.34.0`, `imageio-ffmpeg>=0.4.9`) into core `[project] dependencies` so `pip install arc-runner` includes everything out-of-the-box; kept empty `gguf = []` and `video = []` extras for backward compatibility (#89).

## [0.3.2] - 2026-12-03

### Fixed
- fix(ci): `pypi-publish.yml` aligned with `ci.yml` (Python `3.13` and `python src/arc_runner/native/build_native.py` before `pytest`) to resolve the 30m hang on release verification (#88).

## [0.3.1] - 2026-12-03

### Fixed
- fix(ci): `pypi-publish.yml` now uses `fetch-depth: 0` on checkout and installs `.[dev,gguf,video]` before running `scripts/check_docs_sync.py` (#87).

## [0.3.0] - 2026-12-03

### Added
- feat(cli): `arc-runner doctor` runs seven pre-flight checks (interpreter, OpenVINO wheel series, `openvino_genai` import, DLL search path, Level Zero Sysman, visible accelerators, model directory), prints one remediation line per problem and exits non-zero only on a failure; `--json` emits a `doctor.v1` report.
- feat(engine): `arc_model_manifest.json` (`context_window`) and GGUF `*.context_length` are now context-window sources, so each model states its own window instead of inheriting a fixed 8192 or 4096. Order: `ARC_CONTEXT_WINDOW`, `config.json`, manifest, GGUF metadata, 4096 (#73).
- feat(quant): `tokenizer_artifacts` rebuilds a GGUF tokenizer as uncapped OpenVINO IR from the container's vocabulary and merges, and records the model's own window as `model_max_length` (#73).
- feat(scripts): the Claude Code launchers pass `--strict-mcp-config`, `--tools Read,Edit,Write,Bash,Glob,Grep` and `--effort low` by default, and accept `-McpConfig` / `--mcp-config` to opt back into MCP servers (#73).
- feat(installer): `install.ps1` installs the patched `techdeveloper-org` `openvino`, `openvino-genai`, and `openvino-tokenizers` GitHub Release wheels on Python 3.13 Win64 by default (opt out via `ARC_USE_PYPI_OPENVINO=1`) (#84).

### Changed
- refactor(package): `arc_runner.benchmarks` merged into `arc_runner.benchmark` (silicon telemetry and the bottleneck analyzer now sit beside the harness that produces their input), and `arc_runner.hardware.silicon_profiles` moved to `arc_runner.devices.silicon_profiles`. `hardware/` and `benchmarks/` no longer exist, so a directory name means one thing again.
- chore(repo): the `scratch/` folder is gone. Live benchmark runners are in `scripts/live/`, upstream-gap verification scripts and their IR fixtures in `scripts/verify/`, diagram tooling in `scripts/diagrams/`, PR and issue drafts in `docs/research/upstream/`, and the measured-but-not-schema-v1 result files in `docs/benchmarks/results/legacy/`. Screenshots and one dead helper moved out of git into a gitignored local archive.
- chore(repo): `benchmarks/reports/` (generated benchmark reports) and `probe_new.json` (the UTF-16 file Windows PowerShell writes) are now gitignored; the committed copies are removed. The top-level `benchmarks/` directory is deleted.
- fix(engine): a GGUF model now loads through a tokenizer rebuilt from its own vocabulary instead of the embedded one, whose 8192-token cap was invisible to `encode(max_length=..., truncation=False)`. A rejected derived tokenizer falls back to the embedded one with a WARNING (#73).
- fix(engine): pre-rendered prompts set `apply_chat_template=False`, so ChatML is no longer wrapped a second time; sampling is enabled when `temperature > 0`, the tokenizer EOS is inherited when the request leaves it unset, and `max_length` comes from the resolved window (#73).
- fix(engine): `generate_stream` holds back a stop-sequence-length tail, so a stop split across chunks is matched and the held tail is flushed at the end instead of being dropped (#73).
- fix(hub): `pull` tries the native OpenVINO IR `fallback_repo_id` before the GGUF `ollama_tag`, in both the stream and sync paths, and reports every failed fallback (#73).
- fix(quant): `OpenVINOGraphSynthesizer` no longer fabricates tokenizer XML; it emits real artifacts only when a GGUF container is present, and `package_gguf_for_openvino` stops deleting existing ones (#73).
- fix(server): Qwen3 `think` blocks are stripped before tool-call parsing, and trailing `role: "system"` turns are folded into the leading system prompt instead of being rendered after the user's message (#73).
- fix(engine): prompt token counting detects a tokenizer that silently truncates and recounts the prompt in chunks with a WARNING, so an oversized prompt is rejected rather than measured as 8192 tokens (#73).

### Not done
- The rebuilt tokenizer was verified on one model only (`qwen-2.5-3b`); other GGUF families with a non-GPT-2 vocabulary keep the embedded tokenizer and the chunked recount.

### Fixed
- fix(utils): a DriverStore directory that holds a stale `ze_loader.dll` is no longer registered as a DLL directory. Windows keeps every installed driver package under `DriverStore`, so `os.add_dll_directory` made ctypes resolve a stale Level Zero loader whose `zeInit` threw a C++ exception (Windows 0xe06d7363) or blocked; the System32 loader is used whenever it exists and the DriverStore copy stays the fallback when it does not. This is why `scripts/probe_hardware.py` and four `test_benchmark_measurement.py` cases timed out after 60 s.
- fix(devices): `zes_preinit` and `LevelZeroSysman` keep the `ctypes.CDLL` handle for the Level Zero loader in `_LOADER_HANDLES`, so the loader is never unloaded between `zesInit` and `zeInit` (a dropped handle loses the loader's own init state).
- fix(deps): `openvino` is constrained to `>=2026.4.1,<2026.5`, the series `openvino-genai` is built against; an unpinned `openvino 2026.5.0` installed by pip made every engine test fail with `DLL load failed ... The specified procedure could not be found`.
- fix(tests): the draft-device tests assert the documented NPU, GPU, CPU chain (GPU first after an NPU rejection, CPU only when the GPU refuses too) and the `KV_CACHE_PRECISION=f16` target property, instead of the pre-chain behaviour.
- fix(ci,tests): `pypi-publish.yml` installs `.[dev,gguf,video]` (matching `ci.yml`) and `tests/test_gguf_tokenizer_artifacts.py` guards optional `[gguf]` synthesis tests with `pytest.importorskip` (#86).


## [0.2.7] - 2026-11-07

### Added
- feat(quant): `zero_point_math` module with the nibble codec (low nibble first), symmetric zero-point detection, exact XOR conversion (0x88 for u4, 0x80 for u8) and per-group minimax requantisation with an f16 scale floor and a per-element error bound (#67, 411cde5).
- feat(quant): `find_growth_axis` derives the state growth axis from the graph (static initial size 0, matching the downstream Concat axis, through Gather and Convert); `verify_bounded` reads the rewritten model back with OpenVINO and reports variables with an unbounded non-batch dim; `NpuGraphRewriter(verify=True)` fails on them (#67, b2cc880).
- feat(quant): `conversion_mode` (lossy, exact, off; env `ARC_NPU_CONVERSION_MODE`); the manifest records measured `weight_conversion` statistics, `certified_exact` and `quality=unmeasured` when requantised (#67, e4152c2).
- feat(engine): `HybridSpeculativeEngine.draft_fallback_reason` exposes why the draft fell back (#69, 1fedcca).
- docs: delivery stage record `docs/delivery/stages/NPU-0.2.7/STAGE.md`.

### Changed
- perf(quant): requantisation works in 2M-element row chunks; `rewrite()` edits a copy of the weights through mmap, writes atomically via a sibling temp dir, checks free disk >= 2x weights, skips when the manifest source signature matches, and overwrites stale tokenizer assets. Qwen3-0.6B rewrite 39 s before, 18.0 s and 19.7 s in two runs after, with identical error statistics (max_abs 0.0737, max_rel 0.06709). Peak memory not measured (#68, 4c492c2).
- fix(engine): the draft device chain is NPU, GPU, CPU (GPU, CPU; CPU alone; other devices then CPU); each tier starts from the original draft path, never the requantised NPU copy; a compile failure records the reason and logs structured fields before the next tier. 8 new tests, not run on hardware (#69, 96653c1).
- fix(engine): only `NpuGraphRewriterError` triggers the CPU fallback, logged at ERROR with code and details; other exceptions now propagate (#69, 1fedcca).

### Fixed
- fix(quant): the rewriter no longer removes every Subtract or XORs every u4 Const. It converts only true zero-point Subtracts, exactly when symmetric and by requantising otherwise, handles u8, validates offsets, sizes and overlaps before writing, and removes orphan zero-point chains. On Qwen3-0.6B 197 zero-points were requantised (139 u4, 58 u8), 0 unconverted, max relative error 0.06709 (#67, e4152c2).
- fix(quant): state freezing no longer assumes rank 4 and axis 2; the Assign reuses the bound of its ReadValue; non-numeric dims raise a typed error. Qwen3-0.6B: 56 of 56 variables unbounded before, 0 of 56 after, 112 layers frozen (#67, b2cc880).

### Not done
- Quality of requantised models is unmeasured (`quality=unmeasured`).
- NPU compile of the rewritten model has not been run; `verify_bounded` is a read-back check only.
- Parameter and Result bounds and the reshape-corner check are not done; the batch axis stays dynamic.
- The mutation campaign has not been run.
- The fallback reason is not surfaced in API telemetry; per-output lock file not added.

## [0.2.6] - 2026-10-31

### Added
- feat(perf): WP-CONC & WP-PERF concurrency correctness and performance optimization verification — Comprehensive concurrency correctness verification suite (`tests/test_concurrency_correctness.py`) satisfying CCC-1 through CCC-10 (single worker invariant, FIFO ordering, cancellation slot release, backpressure buffer bounds, multi-client SSE stream isolation, continuous batching preemption, speculative rejection divergence, thermal throttle concurrency step-down, shutdown drain, and mmap ref-count safety); performance criteria verification suite (`tests/test_perf_optimizations.py`) validating PCC-1 through PCC-8 (TTFT <= 200ms, ITL <= 50ms, dispatch overhead P99 <= 1500us, continuous batching step throughput < 1.0s, zero-copy pointer lookup < 50ms, fast tensor map lookup < 2.0ms, Sysman telemetry query < 100ms, and complete non-regression); stage delivery record `docs/delivery/stages/PERF-WP08/STAGE.md`.

## [0.2.5] - 2026-10-31

### Added
- feat(devices): WP-07 thermal monitor and throttle policy — Proactive closed-loop hardware surveillance with `ThermalMonitor` daemon thread (`arc-thermal-monitor`); 3-state hysteresis control machine (`ThrottlePolicy`) triggering concurrency throttling at 80°C (`T_WARN_C`) or 95% PL1 TDP ceiling, and single-sequence emergency mode at 90°C (`T_CRITICAL_C`); 5.0°C hysteresis window preventing rapid oscillation; Level Zero Sysman integration with `ThermalReading`, `PowerState`, and graceful handling of `ARC_SYSMAN_DISABLE=1`; live `thermal` and `power` telemetry in `/health`.


## [0.2.4] - 2026-10-31

### Added
- feat(engine): WP-05 speculative decode engine — Heterogeneous dual-silicon speculative decoding coupling an NPU draft model (`DraftEngine`, Intel AI Boost NPU 48 TOPS) with parallel Arc GPU verification (`VerifierEngine`); Leviathan et al. (2023) `AdjustedRejectionSampler` with vector mismatch rejection; `NpuDetector` via OpenVINO Core device enumeration; automatic fallback on `ARC_NPU_DISABLE=1` or when token acceptance rate drops below `SPECULATION_MIN_ACCEPT_RATE=0.6` after 50 warmup steps.


## [0.2.3] - 2026-10-31

### Added
- feat(native): WP-06 pybind11 native binding (ABI v4) — Modern C++20 pybind11 module (`arc_native_pybind.h`, `arc_native_pybind.cpp`) providing RAII memory-mapped file context manager `ArcMmapContext` (`__enter__`, `__exit__`, `ptr()`, `size()`, `unmap()`); high-performance tensor pointer map `TensorPtrMap`; ABI version bumped to 4 across headers, build configuration, and Python bridge; strict fallback with `NativeLayerError` when `ARC_NATIVE_DISABLE=1` and `NativeBoundsError` on stale ABI version.


## [0.2.2] - 2026-10-31

### Added
- feat(engine): WP-04 continuous batching scheduler — `ContinuousBatchingScheduler` wrapping OpenVINO GenAI iteration pipeline; thread-safe admission control and dynamic concurrency cap; Banach contraction progress loop with `CB_MAX_STEPS_WITHOUT_PROGRESS` ceiling; `/health` telemetry `scheduler_status` extension.

## [0.2.1] - 2026-10-31

### Added
- feat(server): WP-03 serial inference worker — SerialWorker FIFO daemon thread eliminates event-loop stall (52ms→2ms probe, 0 stream token loss); AsyncTokenStream ordered sync→async channel bridge for streaming tokens; JobContext and LoadPhaseError lifecycle isolation; bounded shutdown via uvicorn graceful shutdown.
- Automated mathematical testing suite (`test_stream_telemetry_math.py`, `test_ui_design_tokens.py`, `test_ui_proof_purge.py`) validating TTFT/TPOT/TPS formulas, 8pt grid tokens, OKLCH contrast, and zero lingering proof assertions (37/37 tests passing).
- Testing stage record `docs/delivery/stages/TEST-01/STAGE.md`.
- Mathematical UI/UX design token system (`tokens.css`) implementing an 8pt spatial grid, Major Third typography, OKLCH color space with APCA contrast, and damped harmonic oscillator motion physics.
- Real-time client telemetry engine in `app.js` with `HardwareTelemetryPoller` bound to `/api/devices` and `StreamTelemetryTracker` for exact microsecond TTFT, TPOT, and live TPS accounting.
- Stage record `docs/delivery/stages/UI-01/STAGE.md` and PlantUML telemetry architecture sequence diagram `uml/webui_telemetry_flow.puml`.

### Changed
- WebUI template (`index.html`) overhauled: eradicated all unverified claims (`1.86x Active`, static `5W NPU`, `Proof M135 Cloud ROI`), replaced with dynamic header chips and live stage telemetry.

### Added
- `quick_v1` benchmark result for DeepSeek-R1-1.5B (1 warmup + 5 timed runs via `/v1/messages` API);
  result file: `docs/benchmarks/results/llm_deepseek-r1-1.5b_20261031T041751Z.quick.json`
- Mean GPU decode throughput for Qwen-2.5-1.5B INT4 published in README table (40.44 tok/s),
  sourced from existing 30-run harness file `llm_qwen-2.5-1.5b_20261030T070037Z.v1.json` (n=90).
- `TestQuickBenchSchema` (13 tests) in `tests/test_bench_results.py` covering the `quick_v1`
  result schema (7 positive, 3 negative, 3 edge cases).

### Changed
- `scripts/validate_bench_json.py`: glob changed from `*.json` to `*.v1.json` to exclude
  `quick_v1` files from the schema-v1 validator.

### Security
- Host-header validation (HTTP 421, DNS rebinding; `ARC_ALLOWED_HOSTS`), cross-origin and content-type guards (403 for a foreign `Origin`, 415 for a non-JSON body on mutating methods), `/api/pull` names validated before any directory is created, client-visible errors no longer carry filesystem paths or raw exception text, tool-call parser handles `RecursionError`, API-key open paths match the documentation (`/api/hello` GET/HEAD now open; `/staticfoo` no longer exempt), `X-Request-ID` limited to 64 characters of `[A-Za-z0-9._-]`, startup WARNING for a non-loopback bind without `ARC_API_KEY`. See `docs/deployment.md` section 5.

### Added
- Context-window enforcement in `HybridSpeculativeEngine` (shared `ContextBudgetMixin`).
- Opt-in best-effort layer pinning (`pin_resident_layers`, `ARC_PIN_RING=1`) and opt-in Level Zero USM staging (`DeviceLayerStager`) in the flash-stream weight manager.
- Sysman package power (energy-counter delta), GPU frequency and free device memory, each `None` with a reason when unavailable; `benchmark.power.PowerMeter`.
- Schema-v1 `workload` and `metrics` fields (additive), `benchmark/workloads`, `benchmark/nonllm`, `benchmark/harness_common`; schema-v1 runners for LLM, embeddings, VLM (`scripts/live/run_live_vlm_benchmarks.py`), audio, image and video.
- u8 KV-cache quality gate (`benchmark/kv_quality`, `scripts/bench_kv_quality.py`, hypothesis H-D); `scripts/check_mermaid.py` and a CI job that renders every Mermaid block.
- `core/path_policy`: model-name validation, containment checks and an allow-list of directories (`ARC_ALLOWED_PATHS`); optional API key (`ARC_API_KEY`) and extra CORS origins (`ARC_CORS_ORIGINS`) for the server.
- Streamed `total_tokens` use the pipeline tokenizer; `scripts/list_unverified_numbers.py`; plan test-list audit with new boundary, 80-layer, lock-refusal and `@hardware` tests.
- Optional `failures` list in schema-v1 result files, recording tiers that failed on the device; `--tiers` option for the image and video benchmark scripts.
- First measured result files and `probe.json` from an Intel Arc iGPU machine (LLM, VLM, audio), committed under `docs/benchmarks/results/`.
- Independent review reports R01 to R10 under `docs/delivery/reviews/`.

### Changed
- Image and video stage timings, step rate, power, energy yield and peak memory are `None` when the engine did not measure them; the studio pipeline and co-benchmark no longer attach fixed memory, RTF, tok/s or cloud-price figures (ROI is computed only from caller-supplied prices).
- Four hand-written Mermaid diagrams (communication, component, composite, object) and the state-diagram generator were fixed so they parse.
- Server: request-supplied model names and paths are validated against the allowed roots (HTTP 403 `PATH_NOT_ALLOWED`); CORS is limited to local origins plus `ARC_CORS_ORIGINS` and no longer allows credentials; when `ARC_API_KEY` is set every route except `/`, `/docs`, `/openapi.json` and `/static` requires it.
- Flash-stream ring slots carry a generation so a stale unpin or a load finishing after eviction or close cannot touch a slot that now holds another layer.
- Level Zero and bridge hardening from the review wave (R01, R05, R06, R09): the DMA CPU fallback checks the whole range against tracked allocations, bridge calls are serialised so close cannot unmap under a lookup, GGUF unknown type ids and bad alignment raise `GGUFParseError`, `validate_result` enforces the published schema. The native C changes need a Windows DLL rebuild by the maintainer (ABI unchanged).
- Sysman: `zesInit` runs before `zeInit` (`zes_preinit`), `probe_hardware` falls back to PowerShell when `wmic` is missing, generated benchmark tables use three significant digits.
- Image and video engines accept plain-float, dict and `MeanStdPair` perf metrics; video benchmark specs point to the upstream source repositories and convert locally with `optimum-cli`.
- A benchmark pass that returns no token raises `NO_TOKENS_GENERATED` instead of reporting a floored throughput; the image and video scripts keep going after `CL_OUT_OF_RESOURCES` and exit with code 3 after writing the result file.

### Fixed
- `cli/main.py` reused double quotes inside f-string fields, a `SyntaxError` on Python 3.11.
- `fix(tests)`: add `ids=` parameter to `@pytest.mark.parametrize` in `test_context_window` to avoid Windows 32 767-char env-var limit on parametrize node IDs (`28101d6`)
- `fix(scripts,hub)`: resolve 4 pre-existing test failures on Windows -- UTF-8 encoding in `check_delivery_docs.py`; `.as_posix()` paths in `check_docs_sync.py` and `list_unverified_numbers.py`; `TYPE_CHECKING` circular-import guard in `hub/manager.py`; `resolve_model_dir` call replacing broken dict-key loop in `server/routes_ui.py` (`e2730ce`)

### Removed
- `scratch/run_full_catalog_benchmark_audit.py` (fixed timings and a constant PASS) and the legacy result JSONs holding formula-derived numbers.

## [0.2.0] - 2026-10-29

Not published yet: tagging and publishing (PyPI, GHCR) need the maintainer's explicit approval, and the items under "Needs a real machine" are not done.

### Added
- Native memory-mapping layer ABI version 3: `arc_range_ok`, status codes, sealed layer table, UTF-8/long-path file open on Windows, build info and sidecar (`<library>.build.json` with sha256, compiler, flags, ABI) verified by the Python bridge.
- `NativeLayerError`, `NativeBoundsError`, `ARC_NATIVE_DISABLE`, `ARC_ZE_LOADER_PATH`, `ARC_ZE_SYNC_TIMEOUT_MS`, `ARC_KV_CACHE_PRECISION`.
- Direct-mapped ring buffer with a single loader per slot, safe shutdown, deferred unmap while NumPy views are alive, `get_resident_memory_bytes()`; model in `docs/formal/RingSlots.tla` and `scripts/check_ring_model.py`.
- `arc_ze_types.h` and a rewritten Level Zero bridge: GPU-only selection, bounded waits (< Windows TDR), tracked allocations, dead-context handling.
- `EngineTelemetry` fields `metrics_source`, `is_estimate`, `is_ttft_valid`, `is_tps_valid`, `prompt_tokens`, `tpot_ms`, `decode_tokens_per_second`, `kv_cache_precision`; `engine/telemetry.py`.
- Context-window enforcement in the OpenVINO engine (prompt and prompt + `max_new_tokens`), `tokenize()`.
- Benchmark statistics and claim gates (`arc_runner.benchmark.stats`), schema-v1 result files, `docs/benchmarks/METHOD.md`, `scripts/{validate_bench_json,render_bench_docs,probe_hardware,bench_native_micro,bench_regression}.py`.
- C sanitizer harnesses (`tests/native_c/`), CI workflows for Linux and Windows, `scripts/check_docs_sync.py`, `scripts/check_delivery_docs.py`, `SRS.md`, `CLAUDE.md`, `docs/delivery/`.

### Changed
- The u8 KV cache is no longer the default on GPU; opt in with `KV_CACHE_PRECISION=u8` or `ARC_KV_CACHE_PRECISION=u8`.
- `generate()` uses one pipeline call form; failures propagate instead of being retried with another form.
- Tensors are viewed with their own dtype (bfloat16 as raw uint16, quantized types as raw uint8) and row-major reversed GGUF dimensions in both native and Python paths.
- Level Zero structure types now match `ze_api.h`; queue priority is NORMAL; the synchronize timeout is 1.5 s (max 1.9 s) instead of 10 s.
- `-mavx2` removed from the native build; native sources build with `-std=c17 -Wall -Wextra -Wpedantic -Werror`.
- Student-t multipliers for 11-19 degrees of freedom were too small in both runners; both now use one exact table.
- Version strings of the Ollama-compatible endpoint and the API app follow the package version.

### Fixed
- Out-of-bounds pointer from wrapped `offset + size` in the mapping layer (also in lock/unlock), unchecked tensor counts, silent truncation of tensor counts, names and dimensions, negative integers wrapping in ctypes.
- GGUF parser crashed with `MemoryError` / `OverflowError` on hostile length fields.
- Duplicate loads and shutdown races in the ring buffer.

### Removed
- Fabricated telemetry: constant `22.0` W package power, system RAM reported as GPU free memory, word-count token estimates, `elapsed * 200/400/500` TTFT guesses, speculative acceptance and speed-up generated from constants, Ollama-compatible duration splits of 0.2/0.8, `hash(word)` prefix-cache token ids, hard-coded `REFERENCE_SWEEP` benchmark rows and hard-coded heavy-model constants. Unverified published numbers are labelled in the docs (see `docs/benchmarks/`).

### Still open (needs a real machine)
- Run TLC on `docs/formal/RingSlots.tla`, a full `pytest -m hardware` pass on the Arc machine (one hardware test failed on a host without the requested device), the regression benchmark, and package-power results with the Sysman fix. The Windows DLL was rebuilt (ABI 3 with sidecar) and the first probe and result files are committed.

## [0.1.0]

Initial release (PyPI wheel and container).
