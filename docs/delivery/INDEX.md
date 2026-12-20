---
doc_id: DOC-INDEX
title: Delivery document index
stage: all
version: 1.67.0
status: draft
created: 2026-10-29
updated: 2026-12-20
authors: [main session, CLI session, Gemini 3.8 Flash]
reviewers: [user]
---

# Delivery document index

Every document under `docs/delivery/` is listed with its current version; `python scripts/check_delivery_docs.py` keeps this table in sync with the files.

| doc_id | Title | Version | Status | Stage | Path |
|:--|:--|:--|:--|:--|:--|
| DOC-DECISION-LOG | Decision log | 1.20.0 | draft | all | DECISION_LOG.md |
| DOC-RESUME | Resume checkpoint | 1.52.0 | draft | all | RESUME.md |
| DOC-TRACEABILITY | Finding to requirement to code to test traceability | 1.8.0 | draft | all | TRACEABILITY.md |
| DOC-SA-STAGE | Slice S-A - remove fabricated values | 1.0.0 | draft | S-A | stages/S-A-honesty/STAGE.md |
| DOC-SB-STAGE | Slice S-B - native memory safety | 1.0.0 | draft | S-B | stages/S-B-memory-safety/STAGE.md |
| DOC-SC-STAGE | Slice S-C - ring buffer, dtype, and view lifetime | 1.0.0 | draft | S-C | stages/S-C-ring-and-lifetime/STAGE.md |
| DOC-SD-STAGE | Slice S-D - engine context window and Level Zero bridge | 1.0.0 | draft | S-D | stages/S-D-engine-and-level-zero/STAGE.md |
| DOC-SE-STAGE | Slice S-E - benchmark protocol, statistics, and provenance | 1.0.0 | draft | S-E | stages/S-E-benchmarks/STAGE.md |
| DOC-SF-STAGE | Slice S-F - documentation, version, CI, and checks | 1.0.0 | draft | S-F | stages/S-F-docs-and-release-prep/STAGE.md |
| DOC-SG-STAGE | Slice S-G - remaining technical items | 1.13.0 | draft | S-G | stages/S-G-remaining-items/STAGE.md |
| DOC-UI-01-STAGE | Modernization of Intel Arc Model Studio UI & Telemetry | 1.0.0 | draft | UI-01 | stages/UI-01/STAGE.md |
| DOC-TEST-01-STAGE | Multi-Agent Automated Test Architecture & Invariant Verification | 1.0.0 | draft | TEST-01 | stages/TEST-01/STAGE.md |
| DOC-PERF-WP03-STAGE | WP-03 serial inference worker | 1.0.0 | draft | PERF-WP03 | stages/PERF-WP03/STAGE.md |
| DOC-PERF-WP04-STAGE | WP-04 continuous batching scheduler | 1.0.0 | draft | PERF-WP04 | stages/PERF-WP04/STAGE.md |
| DOC-PERF-WP05-STAGE | WP-05 speculative decode engine | 1.0.0 | draft | PERF-WP05 | stages/PERF-WP05/STAGE.md |
| DOC-PERF-WP06-STAGE | WP-06 pybind11 native binding (ABI v4) | 1.0.0 | draft | PERF-WP06 | stages/PERF-WP06/STAGE.md |
| DOC-PERF-WP07-STAGE | WP-07 thermal monitor and throttle policy | 1.0.0 | draft | PERF-WP07 | stages/PERF-WP07/STAGE.md |
| DOC-PERF-WP08-STAGE | WP-CONC and WP-PERF concurrency correctness and performance optimization verification | 1.0.0 | draft | PERF-WP08 | stages/PERF-WP08/STAGE.md |
| DOC-NPU-027-STAGE | Release 0.2.7 - NPU draft graph rewriter correctness, performance and fallback | 1.0.0 | draft | NPU-0.2.7 | stages/NPU-0.2.7/STAGE.md |
| DOC-R01-REVIEW | R01 - Independent review of the native C layer and ctypes bridge | 1.0.0 | draft | S-G | reviews/R01_c_native_review.md |
| DOC-R02-REVIEW | R02 - STRIDE threat model with attack trees | 1.0.0 | draft | S-G | reviews/R02_threat_model.md |
| DOC-R03-REVIEW | R03 SAST review: src/arc_runner (Python) and src/arc_runner/native (C) | 1.0.0 | draft | S-G | reviews/R03_sast.md |
| DOC-R04-REVIEW | R04 - Secrets scan and dependency audit | 1.0.0 | draft | S-G | reviews/R04_secrets_and_dependencies.md |
| DOC-R05-REVIEW | R05 - TLA+ review of RingSlots against the ring-buffer weight streamer | 1.0.0 | draft | S-G | reviews/R05_tla_review.md |
| DOC-R06-REVIEW | R06 Independent test authorship (integration testing engineer + testing mathematics expert) | 1.0.0 | draft | S-G | reviews/R06_independent_tests.md |
| DOC-R08-REVIEW | R08 Benchmark methodology review | 1.0.0 | draft | S-G | reviews/R08_benchmark_methodology.md |
| DOC-R09-REVIEW | R09 - Level Zero / Sysman / OpenVINO device handling: second opinion | 1.0.0 | draft | S-G | reviews/R09_gpu_driver_second_opinion.md |
| DOC-R10-REVIEW | R10 Release-readiness review for v0.2.0 (nothing tagged, published or pushed) | 1.0.0 | draft | S-G | reviews/R10_release_readiness.md |
| DOC-R07-REVIEW | R07 Faithfulness audit of repository claims | 1.0.0 | draft | S-G | reviews/R07_faithfulness_audit.md |
| DOC-INDEX | Delivery document index | 1.67.0 | draft | all | INDEX.md |

## Revision history
| Version | Date | Author | What changed | Why | Commit |
|:--|:--|:--|:--|:--|:--|
| 1.0.0 | 2026-10-29 | main session | first version | index of the delivery documents | 93868c6 |
| 1.1.0 | 2026-10-29 | main session | added S-G stage | remaining technical items | 8605588 |
| 1.2.0 | 2026-10-29 | main session | traceability to 1.1.0 | plan test-list audit | 0fe6981 |
| 1.3.0 | 2026-10-29 | main session | S-G stage to 1.1.0 | E5, E6, audit | 0fe6981 |
| 1.4.0 | 2026-10-29 | main session | listed review reports R01-R10 | independent review wave A | a64e2ce |
| 1.5.0 | 2026-10-29 | main session | decision log and resume to 1.2.0 | performance programme, plan section 23 | d6043f3 |
| 1.6.0 | 2026-10-29 | main session | decision log and resume to 1.3.0 | plan section 23 v8.4, review resolution | 58ff19e |
| 1.7.0 | 2026-10-29 | main session | decision log and resume to 1.4.0 | plan section 23 v8.5, round-2 review resolution | d0744e3 |
| 1.8.0 | 2026-10-29 | main session | decision log and resume to 1.5.0 | plan section 23 v9.0, round-3 review resolution by simplification | ae428e4 |
| 1.9.0 | 2026-10-29 | main session | decision log and resume to 1.6.0 | plan section 23 v9.1, round-4 review resolution (fix only) | 3aa9f72 |
| 1.10.0 | 2026-10-29 | main session | decision log and resume to 1.7.0 | plan section 23 v9.2, round-5 review resolution (fix only) | f4db269 |
| 1.11.0 | 2026-10-29 | main session | decision log and resume to 1.8.0 | plan section 23 v9.3, round-6 review resolution (simplify and fix) | 3d95ee0 |
| 1.12.0 | 2026-10-29 | main session | decision log and resume to 1.9.0 | plan section 23 v9.4, round-7 review resolution (fix only) | 8cdf045 |
| 1.13.0 | 2026-10-29 | main session | decision log and resume to 1.10.0 | plan section 23 v9.5, round-8 review resolution (fix only) | a312ee1 |
| 1.14.0 | 2026-10-30 | main session | decision log and resume to 1.11.0 | plan section 23 v9.6, round-9 review resolution (fix only) | 1a4ccfe |
| 1.15.0 | 2026-10-30 | main session | decision log and resume to 1.12.0 | plan section 23 v9.7, round-10 review resolution (fix only) | 2abe58f |
| 1.16.0 | 2026-10-30 | main session | decision log and resume to 1.13.0 | plan section 23 v9.8, round-11 final-check resolution (fix only) | 35b2dc3 |
| 1.17.0 | 2026-10-30 | main session | resume to 1.14.0 | handoff for the CLI session: code since the plan, measured results, open decisions | next revision |
| 1.18.0 | 2026-10-30 | CLI session | S-G stage to 1.3.0 | WP-02 02a/02e/02f measurement support items | pending |
| 1.19.0 | 2026-10-30 | CLI session | S-G stage to 1.4.0 | WP-02 02b bench_arms.py paired gate runner | pending |
| 1.20.0 | 2026-10-30 | CLI session | S-G stage to 1.5.0 | WP-02 02c bench_native_micro --warmup/--seed flags | pending |
| 1.21.0 | 2026-10-30 | CLI session | S-G stage to 1.6.0 | WP-02 02d run_benchmark long_prompt parameter | pending |
| 1.22.0 | 2026-10-30 | CLI session | S-G stage to 1.7.0 | WP-17 17b PromptCapExceededError NPU prompt cap enforcement | pending |
| 1.23.0 | 2026-10-30 | CLI session | S-G stage to 1.8.0 | WP-05 engine_key, unload all engine kinds, _meta_lock | pending |
| 1.24.0 | 2026-10-30 | CLI session | S-G stage to 1.9.0 | WP-07 classify_device_error, DEVICE_LOST/OOM raise ModelLoadError | pending |
| 1.25.0 | 2026-10-30 | CLI session | S-G stage to 1.10.0 | WP-06 H-11 24-bit WAV rejection, H-10 VLM true streaming with inner thread | pending |
| 1.26.0 | 2026-10-31 | CLI session | S-G stage to 1.11.0 | WP-14 engine-side token accounting | c5d5235 |
| 1.27.0 | 2026-10-31 | CLI session | S-G stage to 1.12.0 | WP-15 lazy imports, version cold-start fix | 545370c |
| 1.28.0 | 2026-10-31 | CLI session | Reflect DOC-SG-STAGE v1.13.0 (Windows test-infra fixes) | keep index current | 28101d6, e2730ce |
| 1.29.0 | 2026-10-31 | CLI session | Reflect DOC-RESUME v1.15.0 (add commits 28101d6, e2730ce) | keep index current | 28101d6, e2730ce |
| 1.30.0 | 2026-10-31 | CLI session | Reflect DOC-RESUME v1.16.0 (transpiler fix #47, benchmark publish #49) | feat(benchmarks) commit 090e4ab; issue #49 | 090e4ab |
| 1.33.0 | 2026-10-31 | Gemini 3.8 Flash | Add DOC-UI-01-STAGE and DOC-TEST-01-STAGE | modern UI and test suites | pending |
| 1.31.0 | 2026-10-31 | CLI session | DOC-DECISION-LOG to 1.14.0, DOC-TRACEABILITY to 1.2.0, DOC-RESUME to 1.16.0 | documentation sync after #49 (D1-D4 complete) | next revision |
| 1.32.0 | 2026-10-31 | CLI session | DOC-RESUME to 1.17.0 — add Pending Items Tracker PT-01..PT-09 | surface benchmark inconsistencies and open test items for tracking | — |
| 1.34.0 | 2026-10-31 | CLI session | Add DOC-PERF-WP03-STAGE v1.0.0, update DOC-DECISION-LOG v1.15.0, DOC-RESUME v1.18.0, DOC-TRACEABILITY v1.3.0 | WP-03 serial inference worker delivery | pending |
| 1.35.0 | 2026-10-31 | CLI session | Add DOC-PERF-WP04-STAGE v1.0.0, update DOC-DECISION-LOG v1.16.0, DOC-RESUME v1.19.0, DOC-TRACEABILITY v1.4.0 | WP-04 continuous batching scheduler delivery | pending |
| 1.36.0 | 2026-10-31 | CLI session | Add DOC-PERF-WP06-STAGE v1.0.0, update DOC-DECISION-LOG v1.17.0, DOC-RESUME v1.20.0, DOC-TRACEABILITY v1.5.0 | WP-06 pybind11 native binding delivery | pending |
| 1.37.0 | 2026-10-31 | CLI session | Add DOC-PERF-WP05-STAGE v1.0.0, update DOC-DECISION-LOG v1.18.0, DOC-RESUME v1.21.0, DOC-TRACEABILITY v1.6.0 | WP-05 speculative decode engine delivery | pending |
| 1.38.0 | 2026-10-31 | CLI session | Add DOC-PERF-WP07-STAGE v1.0.0, update DOC-DECISION-LOG v1.19.0, DOC-RESUME v1.22.0, DOC-TRACEABILITY v1.7.0 | WP-07 thermal monitor and throttle policy delivery | pending |
| 1.39.0 | 2026-10-31 | CLI session | Add DOC-PERF-WP08-STAGE v1.0.0, update DOC-DECISION-LOG v1.20.0, DOC-RESUME v1.23.0, DOC-TRACEABILITY v1.8.0 | WP-CONC & WP-PERF concurrency correctness and performance optimization delivery | pending |
| 1.40.0 | 2026-11-07 | technical-writer-agent | Add DOC-NPU-027-STAGE v1.0.0, update DOC-RESUME v1.24.0 | release 0.2.7 documentation (#67, #68, #69) | pending |
| 1.41.0 | 2026-12-02 | CLI session | Update DOC-RESUME to v1.25.0 | session 2026-12-02: environment defect fixes, arc-runner doctor, honest README benchmark table, generated test matrix | pending |
| 1.42.0 | 2026-12-02 | CLI session | Update DOC-RESUME to v1.26.0 | repository restructure session | pending |
| 1.43.0 | 2026-12-03 | CLI session | Update DOC-RESUME to v1.27.0 | session 2026-12-03: issue #94 doctor/TTS/lint fixes and the Kokoro GPU diagnostic | pending |
| 1.44.0 | 2026-12-14 | CLI session | Update DOC-RESUME to v1.28.0 | session 2026-12-14: issue #95 studio shell refactor landed with browser verification | pending |
| 1.45.0 | 2026-12-15 | CLI session | Update DOC-RESUME to v1.29.0 | session 2026-12-15: issue #97 backend verification and the two defects fixed | pending |
| 1.46.0 | 2026-12-15 | CLI session | Update DOC-RESUME to v1.30.0 | session 2026-12-15 part 2: issue #98 contract guards and AC.5 ratchets | pending |
| 1.47.0 | 2026-12-16 | CLI session | Update DOC-RESUME to v1.31.0 | session 2026-12-16: issue #99 model-agnostic chat + measured quality table | pending |
| 1.48.0 | 2026-12-16 | CLI session | Update DOC-RESUME to v1.32.0 | session 2026-12-16 part 2: issue #100 audio fixes and measured multimodal results | pending |
| 1.49.0 | 2026-12-16 | CLI session | Update DOC-RESUME to v1.33.0 | session 2026-12-16 part 3: issue #101 generate parity, NPU and 4B measurements | pending |
| 1.50.0 | 2026-12-16 | CLI session | Update DOC-RESUME to v1.34.0 | session 2026-12-16 part 4: text-to-image result file | pending |
| 1.51.0 | 2026-12-15 | CLI session | Update DOC-RESUME to v1.35.0 | session 2026-12-15: Claude Code tool rendering, SSE tool calls, launcher window/alias/timeout fixes | pending |
| 1.52.0 | 2026-12-17 | CLI session | Update DOC-RESUME to v1.36.0 | session 2026-12-17: issue #103 video generation measured, per-component video devices, model fallback | pending |
| 1.53.0 | 2026-12-17 | CLI session | Update DOC-RESUME to v1.37.0 | session 2026-12-17 part 2: video quality, inspection script, card defaults, engine reuse | pending |
| 1.54.0 | 2026-12-17 | CLI session | Update DOC-RESUME to v1.39.0 | session 2026-12-17 part 3: ARC_THINKING governs plain chat, 34-36x wall-time cut, caches moved to D | pending |
| 1.55.0 | 2026-12-17 | CLI session | Update DOC-RESUME to v1.40.0 | session 2026-12-17 part 4: Claude Code end-to-end verified on qwen3-4b | pending |
| 1.56.0 | 2026-12-17 | CLI session | Update DOC-RESUME to v1.41.0 | session 2026-12-17 part 5: measured token log, multi-turn verified | pending |
| 1.57.0 | 2026-12-17 | CLI session | Update DOC-RESUME to v1.42.0 | session 2026-12-17 part 6: library-agent bridge, effort and multi-agent measurements | pending |
| 1.58.0 | 2026-12-18 | CLI session | Update DOC-RESUME to v1.43.0 | session 2026-12-18 part 7: ARC_DRAFT_MODEL wired, speculative defect measured, champion confirmed | pending |
| 1.59.0 | 2026-12-18 | CLI session | Update DOC-RESUME to v1.44.0 | session 2026-12-18 part 8: speculative root cause + prompt-lookup mode | pending |
| 1.60.0 | 2026-12-18 | CLI session | Update DOC-RESUME to v1.45.0 | session 2026-12-18 part 9: agentic tool-call harness green | pending |
| 1.61.0 | 2026-12-18 | CLI session | Update DOC-RESUME to v1.46.0 | session 2026-12-18 part 10: GenAI greedy EOS-trim fix deployed | pending |
| 1.62.0 | 2026-12-18 | CLI session | Update DOC-RESUME to v1.47.0 | session 2026-12-18 part 11: speculative speed matrix measured | pending |
| 1.63.0 | 2026-12-18 | CLI session | Update DOC-RESUME to v1.48.0 | session 2026-12-18 part 12: GenAI property fixes, CB speculative, NPU wall | pending |
| 1.64.0 | 2026-12-18 | CLI session | Update DOC-RESUME to v1.49.0 | session 2026-12-18 part 13: NPU audit, CB spec metrics fix, TTFT guard | pending |
| 1.65.0 | 2026-12-18 | CLI session | Update DOC-RESUME to v1.50.0 | session 2026-12-18 part 14: optimization harness shipped and self-validated | pending |
| 1.66.0 | 2026-12-18 | CLI session | Update DOC-RESUME to v1.51.0 | session 2026-12-18 part 15: NPU power unmeasurable, gamma sweep inconclusive | pending |
| 1.67.0 | 2026-12-20 | CLI session | Update DOC-RESUME to v1.52.0 | session 2026-12-20 part 16: speed audit, disk bottleneck on D: USB HDD, hot models on C: NVMe, GAP-01 fused at runtime | pending |
