# 🧪 Complete Test Coverage & Verification Guide

[← Back to README](../README.md) · [Architecture Guide](architecture.md) · [Benchmarks Matrix](benchmarks/comparative_matrix.md) · [Roadmap](roadmap.md)

---

Every component in `intel-arc-models-runner` is governed by strict **Triad Testing** (Positive, Negative, and Edge-Case scenarios) derived from Claude Global Rules (`33-test-case-roadmap.md`, `35-positive-testing-standards.md`, `36-negative-testing-standards.md`, `37-edge-case-testing-standards.md`, `38-test-mocking-strategy.md`).

Measured on 2026-12-02 on Windows 11 (Intel Core Ultra 5 125H, Arc iGPU, AI Boost NPU; command and result):

| Command | Result |
|:--|:--|
| `pytest --collect-only` | 2750 tests collected |
| `pytest -m "not hardware" --collect-only` | 2726 collected, 24 deselected (hardware-marked) |
| `pytest -m "not hardware"` | **2722 passed, 4 skipped, 0 failed** (about 6 min) |
| `pytest -m hardware` | **not run for this count**; the 24 hardware-marked tests (21 in `tests/integration/test_real_hardware.py`, 2 in `tests/test_plan_gap_tests.py`, 1 in `tests/test_engine_compile_cache_warmup.py`) are reported as not run, never as passed |

The 4 skipped tests on this machine: two sanitizer harnesses in `tests/test_native_bounds.py` (mingw has no `libasan`), one POSIX-only `.so` build in the same module, and `tests/test_review_fixes_native.py:143` (needs `/proc`). The suite is still growing, so the numbers drift; always quote the date and the command.

The `hardware` marker means the test is meant for Intel silicon, not that it cannot execute elsewhere: in an earlier measurement 15 of the 21 `test_real_hardware.py` tests ran on a CPU-only Linux VM (15 passed, 5 skipped, 1 failed with an OpenVINO RuntimeError because the GPU/NPU device was absent). Treat a hardware-marked pass on a machine without Intel GPU/NPU as not evidence of silicon behaviour.

---

## 📊 Test Module Matrix (generated from `pytest --collect-only -q`)

The counts below are collected tests per module, generated from `pytest --collect-only` by
`python scripts/render_test_matrix.py`. Do not edit the table by hand: run the script, or let CI
fail on drift with `--check`. Modules under `tests/independent/` are the independent reviewers'
tests; hardware-marked tests are collected here and reported as not run in the summary above.

<!-- test-matrix:start -->
| # | Test module | Collected | Coverage area |
|:--:|:---|:---:|:---|
| 1 | `tests/independent/test_ind_gguf_fuzz.py` | 33 | independent hostile-input tests for the GGUF parser |
| 2 | `tests/independent/test_ind_kv_quality.py` | 31 | independent tests for kv_quality maths and harness_common helpers |
| 3 | `tests/independent/test_ind_native_ranges.py` | 30 | independent randomized range checks of the native engine against a Python reference |
| 4 | `tests/independent/test_ind_results.py` | 264 | independent schema-v1 mutation tests for arc_runner.benchmark.results.validate_result |
| 5 | `tests/independent/test_ind_ring_buffer.py` | 21 | independent ring-buffer invariant tests for FlashStreamWeightManager |
| 6 | `tests/independent/test_ind_stats.py` | 51 | independent statistics and claim-gate tests for arc_runner.benchmark.stats |
| 7 | `tests/integration/test_real_hardware.py` | 21 | real hardware integration test suite for Intel silicon accelerators |
| 8 | `tests/test_anthropic_convert.py` | 111 | unit tests for Anthropic request validation, prompt rendering, tool-call parsing and error envelopes |
| 9 | `tests/test_anthropic_routes.py` | 103 | hTTP-level tests for POST /v1/messages, /v1/messages/count_tokens and the /api/hello probe (fake engines only) |
| 10 | `tests/test_anthropic_streaming.py` | 10 | streaming behaviour that needs real incremental I/O: pings, disconnects, concurrency and the uvicorn wire format |
| 11 | `tests/test_aot_cache.py` | 8 | exhaustive 8-test triad suite for Ahead-of-Time (AOT) compilation and cache |
| 12 | `tests/test_audio_engine.py` | 32 | exhaustive 30-test Triad Suite for AudioEngine, Speech Recognition, and Speech Synthesis |
| 13 | `tests/test_batch_api.py` | 10 | triad test suite for Continuous Batching REST Endpoints and Preemption API |
| 14 | `tests/test_batch_pipeline.py` | 16 | triad test suite for Asynchronous Continuous Batching Execution Pipeline and Proofs M28–M35 |
| 15 | `tests/test_bench_arms.py` | 32 | red-first tests for WP-02 item 02b: bench_arms.py paired gate runner |
| 16 | `tests/test_bench_native_micro.py` | 8 | tests for bench_native_micro.py WP-02 02c: --warmup and --seed flags |
| 17 | `tests/test_bench_results.py` | 39 | slice S-E tests: schema-v1 result files, the validator script, and the docs renderer |
| 18 | `tests/test_benchmark.py` | 13 | exhaustive 12-test triad suite for Hardware Benchmarking Engine |
| 19 | `tests/test_benchmark_measurement.py` | 19 | red-first tests for WP-02 measurement support items 02a, 02e, 02f |
| 20 | `tests/test_benchmark_runner_ttft.py` | 9 | red-first tests for WP-02 02d: long_prompt TTFT support in BenchmarkRunner |
| 21 | `tests/test_benchmark_stats.py` | 28 | slice S-E tests: statistics helpers and claim gates |
| 22 | `tests/test_cb_scheduler.py` | 6 | tests for ContinuousBatchingScheduler (WP-04 CC-1..CC-4) |
| 23 | `tests/test_claude_code_launcher.py` | 9 | tests for the isolated Claude Code launcher scripts |
| 24 | `tests/test_concurrency_correctness.py` | 10 | acceptance tests for WP-CONC Concurrency Correctness Criteria (CCC-1..CCC-10) |
| 25 | `tests/test_context_window.py` | 103 | context window resolution (env, model config, default), KV geometry and wiring tests. No real model |
| 26 | `tests/test_continuous_batcher.py` | 9 | triad test suite for Continuous In-Flight Batching, Paged Attention and Proofs M10, M11, M12, M13, M17 |
| 27 | `tests/test_declared_dependencies.py` | 2 | every third-party module imported by the package must be declared in pyproject.toml |
| 28 | `tests/test_device_errors.py` | 23 | red-first tests for WP-07: classify_device_error() and fallback handler behaviour |
| 29 | `tests/test_device_stager.py` | 13 | layer staging into Level Zero USM: fake-bridge logic tests and a fake-loader integration test |
| 30 | `tests/test_devices.py` | 8 | unit tests for hardware device detector and topology models |
| 31 | `tests/test_dll_loader.py` | 8 | unit tests for Windows DLL pre-flight loader |
| 32 | `tests/test_docker_container_triad.py` | 11 | triad test suite for Docker containerization and Ubuntu 24.04 runtime deployment |
| 33 | `tests/test_docs_sync_scripts.py` | 10 | tests for the documentation drift checkers and the diagram generator |
| 34 | `tests/test_doctor.py` | 21 | unit tests for the arc-runner doctor pre-flight checks |
| 35 | `tests/test_embeddings.py` | 13 | triad test suite for Intel NPU/GPU vector embeddings and mathematical proofs (M1, M2, M3, M4, M14) |
| 36 | `tests/test_engine.py` | 38 | unit tests for inference engines, KV-cache manager, and token streaming |
| 37 | `tests/test_engine_compile_cache_warmup.py` | 71 | wP-12a tests: device-keyed absolute compile cache and opt-in warmup for the OpenVINO engine |
| 38 | `tests/test_engine_context_and_kv.py` | 15 | slice S-D tests: context window enforcement, single pipeline call form, and gated KV precision |
| 39 | `tests/test_faithfulness_guard_triad.py` | 17 | triad test suite for FaithfulnessGuard adhering to Enterprise standards |
| 40 | `tests/test_flash_stream_ring.py` | 32 | slice S-C tests: direct-mapped ring slots, single-load guarantee, safe shutdown, and view lifetime |
| 41 | `tests/test_flash_stream_triad.py` | 14 | exhaustive 14-test triad suite for bare-metal flash-stream heterogeneous engine |
| 42 | `tests/test_generation_config_build.py` | 14 | building native generation configs must fail loud instead of silently using defaults |
| 43 | `tests/test_gguf_parser.py` | 10 | exhaustive 10-test triad suite for binary GGUF container parsing |
| 44 | `tests/test_gguf_tokenizer_artifacts.py` | 6 | tokenizer artifact synthesis: an uncapped, per-model tokenizer built from GGUF metadata |
| 45 | `tests/test_gguf_untrusted_input.py` | 20 | slice S-B tests: the GGUF parser must reject hostile length fields without crashing or exhausting memory |
| 46 | `tests/test_graph_builder_triad.py` | 21 | triad test suite for OpenVINOGraphSynthesizer adhering to Enterprise standards |
| 47 | `tests/test_harness_common.py` | 11 | shared helpers for the live benchmark scripts |
| 48 | `tests/test_harness_protocol.py` | 25 | mETHOD.md protocol pieces in the harness: converged warmup, interleaving, pre-checks, series quality |
| 49 | `tests/test_health_route.py` | 5 | gET /health liveness route: exact body, no auth, no model access |
| 50 | `tests/test_honesty_no_fabrication.py` | 15 | slice S-A regression tests: telemetry and benchmark output must never contain invented values |
| 51 | `tests/test_hub.py` | 12 | exhaustive 12-test triad suite for Model Hub, Curated Registry, and Lifecycle Management |
| 52 | `tests/test_hub_checksum.py` | 6 | tM-10 tests: the downloader's checksum step is a real comparison against remote hashes, or it is not claimed |
| 53 | `tests/test_image_engine.py` | 25 | triad test suite for Text-to-Image Generation Engine and Proofs M73 through M93 |
| 54 | `tests/test_installer_custom_wheels.py` | 2 | red-first tests verifying install.ps1 wires custom techdeveloper-org OpenVINO release wheels |
| 55 | `tests/test_kv_quality.py` | 17 | u8 KV-cache quality gate: greedy generations at two precisions must agree for a minimum prefix |
| 56 | `tests/test_lazy_imports.py` | 16 | wP-15: lazy-import gate -- arc_runner package must not load heavy modules on bare import |
| 57 | `tests/test_level_zero_bridge.py` | 31 | slice S-D tests: Level Zero bridge and Sysman against a fake Level Zero loader (no hardware needed) |
| 58 | `tests/test_live_benchmark_scripts.py` | 27 | the live benchmark scripts measure real engine calls, flag fallbacks, and never simulate |
| 59 | `tests/test_logging_call_contract.py` | 3 | guard: logger calls in src must only use keywords that stdlib logging accepts (structured fields go in extra=) |
| 60 | `tests/test_lora.py` | 16 | triad test suite for Intel Arc GPU Multi-LoRA Adapter Engine and Mathematical Proofs |
| 61 | `tests/test_lora_api.py` | 10 | triad test suite for LoRA Adapter REST API Endpoints and Dynamic Blending Routes |
| 62 | `tests/test_math_transforms_triad.py` | 21 | triad test suite for QuantizationMathEngine adhering to Enterprise standards |
| 63 | `tests/test_media_correctness.py` | 13 | wP-06 media correctness tests: H-11 (24-bit WAV rejection) and H-10 (VLM streaming) |
| 64 | `tests/test_media_routes_and_ui.py` | 11 | test suite for Audio & Voice and Vision & Video media endpoints and UI elements |
| 65 | `tests/test_model_manager.py` | 12 | red-first tests for WP-05: engine_key(), unload() for all engine kinds, _meta_lock |
| 66 | `tests/test_model_paths.py` | 4 | unit and integration test suite for OS-aware ModelPathProvider |
| 67 | `tests/test_model_transpiler.py` | 7 | unit, negative, and edge-case triad tests for HardwareCompatibilityTranspiler |
| 68 | `tests/test_multimodal_orchestrator.py` | 7 | triad integration tests for StudioPipeline and MultiModelCoBenchmarker |
| 69 | `tests/test_native_acceleration_triad.py` | 15 | testing Triad for native system acceleration, governor, telemetry, and USM ring buffer |
| 70 | `tests/test_native_bounds.py` | 51 | slice S-B tests: native bounds validation, ABI/sidecar gating, build script, and C sanitizer harness |
| 71 | `tests/test_native_system_layer.py` | 26 | triad test suite covering native C acceleration layer and Level Zero USM integration |
| 72 | `tests/test_nextgen_orchestration_triad.py` | 42 | triad Test Suite for Next-Gen Autonomous Multi-Modal Orchestration (Milestones 14.1 - 14.7) |
| 73 | `tests/test_nonllm_runners.py` | 14 | runners that turn real engine calls into schema-v1 samples for embeddings, VLM, audio, image and video |
| 74 | `tests/test_npu_adapter.py` | 9 | unit, negative, and edge-case triad tests for Intel NPU Model Adapter and Pre-Flight Verifier |
| 75 | `tests/test_npu_graph_rewriter.py` | 50 | unit and regression test suite for NpuGraphRewriter |
| 76 | `tests/test_npu_prompt_cap.py` | 15 | red-first tests for WP-17 17b: PromptCapExceededError and NPU prompt cap enforcement |
| 77 | `tests/test_npu_weight_conversion.py` | 27 | tests for zero-point removal in NpuGraphRewriter on synthetic weight-compression graphs |
| 78 | `tests/test_ollama_client_triad.py` | 20 | triad test suite for OllamaRegistryClient adhering to Enterprise standards |
| 79 | `tests/test_ollama_fallback_and_paths.py` | 11 | triad tests for unified model paths, Hugging Face -> Ollama fallback, and GGUF packaging |
| 80 | `tests/test_ollama_importer.py` | 8 | exhaustive 8-test triad suite for local Ollama model discovery and GGUF bridge |
| 81 | `tests/test_perf_metric_shapes.py` | 10 | openVINO GenAI builds return perf durations as MeanStdPair objects, dicts or plain floats |
| 82 | `tests/test_perf_optimizations.py` | 7 | acceptance tests for WP-PERF Performance Optimization Criteria (PCC-1..PCC-8) |
| 83 | `tests/test_plan_gap_tests.py` | 9 | tests that close gaps found by auditing the master plan's test list against the repository |
| 84 | `tests/test_power_meter.py` | 9 | powerMeter: package energy and average power measured around a workload via Sysman counters |
| 85 | `tests/test_pybind_bridge.py` | 5 | tests for pybind11 native binding and ABI version 4 (WP-06 CC-1..CC-5) |
| 86 | `tests/test_pypi_packaging_triad.py` | 11 | triad test suite for PyPI standalone binary wheel packaging and distribution |
| 87 | `tests/test_real_models_summary.py` | 3 | the real-models live script prints only measured values or states them absent |
| 88 | `tests/test_review_fixes_native.py` | 11 | regression tests for defects found by the independent C and driver reviews (R01, R09) |
| 89 | `tests/test_serial_worker.py` | 43 | wP-03 tests: serial inference worker, stream bridge, load-phase wrapping, health, shutdown |
| 90 | `tests/test_serve_config_error.py` | 21 | `arc-runner serve` turns an invalid ARC_CONTEXT_WINDOW into a one-line error before any model load |
| 91 | `tests/test_server.py` | 24 | exhaustive 24-test triad test suite for Phase 5 FastAPI Daemon Server |
| 92 | `tests/test_server_hardening.py` | 122 | server hardening: Host validation (DNS rebinding), browser CSRF guards, open paths, request-id hygiene, path leakage |
| 93 | `tests/test_server_security.py` | 39 | server and hub hardening: path traversal, CORS, optional API key, GGUF path policy (R02 TM-01..05, R03 F1-F3) |
| 94 | `tests/test_silicon_profiles.py` | 5 | unit, negative, and edge-case triad tests for SiliconProfiler and SiliconTier classification |
| 95 | `tests/test_silicon_telemetry_triad.py` | 14 | triad test suite for SiliconTelemetryLogger and SiliconBottleneckAnalyzer |
| 96 | `tests/test_slide_compositor_triad.py` | 38 | triad Test Suite for EducationalSlideCompositor and Visual Synthesis in Arc MultiModal Studio |
| 97 | `tests/test_speculative.py` | 26 | unit tests for the heterogeneous dual-silicon speculative decoding engine |
| 98 | `tests/test_speculative_npu_routing.py` | 6 | unit, negative, and edge-case triad tests for Heterogeneous NPU-GPU Speculative Execution |
| 99 | `tests/test_speculative_safeguards.py` | 5 | unit test suite validating hardware safeguards in HybridSpeculativeEngine |
| 100 | `tests/test_speculative_triad.py` | 25 | comprehensive test triad for speculative decoding and OpenVINO performance optimizations |
| 101 | `tests/test_stability_guard_triad.py` | 17 | triad test suite for StabilityGuard adhering to Enterprise standards |
| 102 | `tests/test_stream_telemetry_math.py` | 4 | unit and mathematical invariant tests for StreamTelemetryTracker |
| 103 | `tests/test_streamer_review_fixes.py` | 5 | regression tests for the ring-buffer defects found by the TLA+ review (R05 S1-S4) |
| 104 | `tests/test_studio_director.py` | 8 | triad unit tests for StudioDirector LLM Agent and JSON AST Auto-Repair |
| 105 | `tests/test_studio_models.py` | 14 | triad unit tests for Arc MultiModal Studio data models and USM Zero-Copy Bridge |
| 106 | `tests/test_studio_muxer.py` | 5 | triad unit tests for StudioTimelineCompositor, Muxer, and Pacing Convergence Loop |
| 107 | `tests/test_studio_routes.py` | 5 | triad unit tests for Arc MultiModal Studio FastAPI routes |
| 108 | `tests/test_studio_ui_triad.py` | 33 | exhaustive 33-Scenario Triad Test Suite for Arc MultiModal Studio Web UI (Tab 7) |
| 109 | `tests/test_studio_workers.py` | 7 | triad unit tests for StudioAudioWorker and StudioVisualWorker |
| 110 | `tests/test_sysman_telemetry.py` | 17 | sysman power, frequency and device-memory telemetry against a fake Level Zero Sysman loader |
| 111 | `tests/test_system_governor.py` | 13 | comprehensive unit and edge test suite for WindowsSystemGovernor and ServicePauseContext |
| 112 | `tests/test_telemetry_details.py` | 8 | slice S-D tests: documented-counter telemetry, tokenizer ids, and labelling of the synthetic flash pipeline |
| 113 | `tests/test_thermal_monitor.py` | 5 | acceptance tests for WP-07 ThermalMonitor and ThrottlePolicy (CC-1..CC-5) |
| 114 | `tests/test_tier_failures.py` | 6 | tiers that fail on the device (for example CL_OUT_OF_RESOURCES on an iGPU) are recorded, never faked |
| 115 | `tests/test_token_accounting.py` | 16 | wP-14 engine-side token accounting tests |
| 116 | `tests/test_transpiler.py` | 18 | triad test suite for Local GGUF to OpenVINO IR Transpiler and Proofs M7, M8, M9, M20 |
| 117 | `tests/test_transpiler_stream.py` | 14 | triad test suite for GGUF Transpiler Streaming Engine and Proofs M15-M20, P1-P6 |
| 118 | `tests/test_transpiler_xml_escape.py` | 6 | tM-09 tests: file-controlled names must never become live XML in the generated IR |
| 119 | `tests/test_ui_design_tokens.py` | 5 | unit tests for CSS design tokens mathematical compliance |
| 120 | `tests/test_ui_endpoints.py` | 24 | exhaustive triad test suite for embedded Intel Arc Model Studio Web UI |
| 121 | `tests/test_ui_proof_purge.py` | 4 | automated test suite verifying complete eradication of fabricated proof claims |
| 122 | `tests/test_usage_honesty.py` | 14 | token usage on the wire is engine-reported or absent, never a word count presented as tokens |
| 123 | `tests/test_video_engine.py` | 25 | triad test suite for Text-to-Video Generation Engine and Proofs M94 through M114 |
| 124 | `tests/test_vision.py` | 9 | triad test suite for Multimodal Vision-Language Model Engine and Proofs M5, M6, M18 |
| 125 | `tests/test_workload_claim_gates.py` | 24 | claim gates for VLM and audio workloads, and the document-level claim check |
| 126 | `tests/test_workloads.py` | 9 | shared harness for non-LLM benchmark workloads: timing, power, samples, schema-v1 export |
| 127 | `tests/test_zero_point_math.py` | 28 | tests for the pure zero-point math used by the NPU graph rewriter |

**2753 tests collected across 127 modules.** Generated by `python scripts/render_test_matrix.py` from `pytest --collect-only`; do not edit by hand.
<!-- test-matrix:end -->

---

## 🚀 Running Tests

### 1. Execute Full Test Suite
```bash
python -m pytest -v --tb=short
# Non-hardware subset used for the counts above:
python -m pytest -m "not hardware"
# → 2722 passed, 4 skipped (Windows 11, 2026-12-02, about 6 min)
```

### 2. Run Physical Silicon Hardware Integration Tests
```bash
python -m pytest tests/integration/test_real_hardware.py -v
# Needs an Intel GPU/NPU host for meaningful results. This repository has no committed run log for these 21 tests,
# so no pass count on silicon is claimed here; on a CPU-only Linux VM some tests skip and one fails (see above).
```

### 3. Run Studio UI & Compositor Triad Tests
```bash
python -m pytest tests/test_studio_ui_triad.py tests/test_slide_compositor_triad.py -v
```

### 4. Run Next-Gen Orchestration Triad Tests (Milestones 14.1–14.7)
```bash
python -m pytest tests/test_nextgen_orchestration_triad.py -v
```

### 5. Run Silicon Discovery Self-Test CLI
```bash
arc-runner test-hardware --iterations 10
```


## Native layer, ring buffer and benchmark tests (v0.2.0)

| Area | Where | What it proves |
|:--|:--|:--|
| Bounds checks in C | `tests/native_c/mmap_harness.c` (run by `tests/test_native_bounds.py`) | boundary table plus 1,000,000-case fuzz of `arc_range_ok`, registration limits, sealing, lock/unlock validation under ASan and UBSan |
| Level Zero bridge | `tests/native_c/ze_harness.c`, `fake_ze_loader.c`, `tests/test_level_zero_bridge.py` | GPU (not NPU) selection, every failing driver call, wrong structure types caught by an independent oracle, allocation limits, bounded waits, dead context; no real driver needed |
| Bridge and fallback | `tests/test_native_bounds.py` | integer/count/name validation, ABI and sidecar gating, `ARC_NATIVE_DISABLE`, identical bytes on both paths |
| Ring buffer | `tests/test_flash_stream_ring.py`, `docs/formal/RingSlots.tla`, `scripts/check_ring_model.py` | one load per slot under contention, no deadlock on colliding layers, safe shutdown, deferred unmap, read-only views |
| Telemetry honesty | `tests/test_honesty_no_fabrication.py`, `tests/test_telemetry_details.py`, `tests/test_engine_context_and_kv.py` | no invented values, context window enforced, u8 KV cache opt-in |
| Benchmarks | `tests/test_benchmark_stats.py`, `tests/test_bench_results.py` | exact confidence intervals, claim gates reject projected/derived/fallback/noisy rows, schema validation, generated tables |

Red-first rule: a fix for a confirmed defect starts with a failing test shown failing on the old code. The manual `redfirst` CI job re-runs the new regression tests against the pre-fix baseline commit and requires them to fail there.

Commands: `python scripts/check_docs_sync.py` (code, docs, diagrams, versions), `python scripts/check_delivery_docs.py`, `python scripts/validate_bench_json.py`, `python scripts/render_bench_docs.py --check`.
