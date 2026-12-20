---
doc_id: DOC-RESUME
title: Resume checkpoint
stage: all
version: 1.52.0
status: draft
created: 2026-10-29
updated: 2026-12-20
authors: [main session]
reviewers: [user]
---

# Resume checkpoint

Read this first in a new session. Tracking issue: [#42](https://github.com/techdeveloper-org/intel-arc-models-runner/issues/42). Branch: `main`. Delivery programme: Fully implemented, verified on Intel silicon, and shipped.

## Session 2026-12-20 (CLI, part 16) — issue #42: speed audit; the disk bottleneck was the D: USB HDD, not OpenVINO

Speed audit of the serve path on the maintainer's Windows 11 laptop (Core Ultra 5 125H, AC power
unless stated). The API layer costs 1-2% of a request: server counters (eval_duration and
prompt_eval_duration) against wall clock measured 0.02-0.09 s of 1.15-1.57 s on qwen3-4b and
qwen-2.5-coder-3b, so a C++/Rust API rewrite cannot move throughput.

Measured and rejected. ARC_KV_CACHE_PRECISION=u8 gave no gain (qwen-2.5-1.5b 31.0-32.5 vs 31.2-32.2
tok/s; qwen3-4b 15.9-16.1 vs 15.6-16.1). openvino-genai 2026.5.0.0-23 (the installed patched wheel)
against stock 2026.4.1.0 and 2026.5.1.0 in a separate venv: equal decode (35.3-36.0, 35.8-36.1,
33.0-33.2 wall tok/s). Continuous batching prototype through ov_genai.ContinuousBatchingPipeline:
two identical requests took 4.00 s batched against 4.27 s serial (single 2.13 s), ~6% aggregate gain
with worse per-request latency; the routes were left on the serial worker.

Measured and kept. Model choice: qwen-2.5-1.5b 43.40 tok/s against qwen3-4b 23.18 in the battery.
AC power: on battery prefill fell from 601-665 to 400-434 tok/s and decode by ~10%. HETERO:GPU,CPU
prefill on a 12,040-token prompt: 23.7-25.4 s against GPU 49.0-71.1 s (2-2.7x); decode at 12k
context 29.5 vs 41.0 tok/s; one-time engine load/compile 75-125 s. Prefix caching is not attached to
composed devices: with SchedulerConfig on HETERO a repeated prefix hit 0.2 s but unique-prompt
prefill slowed to 49.7-61.3 s, and an old compile cache directory threw "Not Implemented" from the
hetero plugin.

Disk root cause. Models and the 67 GB compile cache lived on D:, a WD My Passport 25E2 USB HDD on
exFAT; sequential read measured 31.0 MB/s (400 MB in 12.9 s, USB 2.0-class). A qwen3-4b warm load
read ~30-35 MB/s for 87.6 s while the GPU was idle; during decode the disk is not touched
(0-11 MB/s). Fix applied outside the repo: the four hot models (qwen-2.5-1.5b, qwen-2.5-coder-3b,
qwen3-1.7b-int4-ov, qwen3-0.6b-int4-ov) moved to C: NVMe under C:\ai-models\arc-runner, the other
21 models junctioned there from D:, and ARC_RUNNER_MODELS_DIR set to C:\ai-models\arc-runner.

Baseline recorded for future engine A/B: docs/benchmarks/quality/ov_baseline_pre_diskfix.json
(qwen3-4b decode 23.18/23.46 tok/s, prefill 194/263, local 5/5, agent 6/6, agent wall mean 1.619 s;
qwen-2.5-1.5b decode 43.40/43.32, prefill 671/771, local 5/5, agent 6/6, 0.773 s).

GAP-01 is already fixed in this 2026.5 build. The qwen-2.5-1.5b IR holds 57 decomposed RMSNorm
sites (Power/ReduceMean/Sqrt/Divide), yet the compiled GPU runtime graph (scratch/runtime_gpu.xml)
carries 57 fused rms primitives, 56 RoPE, 56 DynamicQuantize, 56 kv_cache, 28 SDPA and 141
FullyConnected: RMSFusion fires at plugin compile, so the roadmap row describes the 2026.4 state.
Decode is memory-bandwidth bound: every model measured lands at 35-41 GB/s effective weight
bandwidth (0.91 GB x 42 tok/s, 2.2 GB x 16, 1.77 GB x 23, 1.17 GB x 33) against 112 GB/s peak.

Not done: no src/ or C++ change; kernel-level work above the 35-41 GB/s ceiling, the NPU draft
pipeline, and a prefix-caching path for composed devices remain open.

Follow-up in the same session: both launchers cap max_tokens to (context window - 12288 reserved
prompt tokens), minimum 256 (32768 keeps 2048, 13312 -> 1024) because Claude Code 2.1.353 sends a
12,166-12,374-token trimmed prompt in a clean project directory and a directory with a large
CLAUDE.md sent 31,543; the dry run prints the effective MAX_TOKENS.

Follow-up 3 (same session): the Anthropic route now sends template-native tool messages to the model
chat template (template_messages: assistant tool_calls plus one role "tool" message per result) and
render_chat keeps the tool_calls field; before this the blocks were flattened into text with custom
<tool_response id=... name=...> attributes. Tool-call JSON from 3B models is read with a lenient
backtracking parser (raw quotes, triple-quoted docstrings, control characters; first parse whose
remainder is only fence/whitespace) and StreamSegmenter reports call_complete. Tests: four new cases
in test_anthropic_convert.py and one in test_chat_template_render.py, suites green.

Follow-up 4 (same session): tool requests now use OpenVINO GenAI constrained decoding.
build_tool_call_schema turns the declared tools into a JSON schema (oneOf of {name const,
arguments: tool input_schema}) carried on GenerationConfig.structured_json_schema and applied as
StructuredOutputConfig(json_schema=...) in the engine; tool_choice none omits it. Measured on
qwen-2.5-coder-3b with the six Claude Code tool schemas: reply is one valid JSON object, 81.1 s
at a 12k prompt including prefill. Two route tests added; convert/routes/chat template/engine
suites green. Disk cleanup outside the repo: non-text models (video, image, vision, TTS, STT),
their HF cache entries and the old compile caches removed; 285 GB freed on D: (304.5 -> 589.5);
18 text models remain under C:i-modelsrc-runner (4 on NVMe, 14 junctions to D:).

Follow-up 5 (same session): parallel tool calls. build_tool_call_schema now returns oneOf of the
single call object and an array of call objects; parse_tool_calls reads a top-level JSON array
with _json_array_call_segments (every item must be a declared tool or the array is plain text).
Measured on qwen-2.5-coder-3b: free decoding emitted two Write calls in one reply; the array
schema returned a valid two-element array in 3.1 s; tests added (array accepted, undeclared tool
voids the array, schema carries both variants); convert/routes/chat template/engine suites green.

Follow-up 6 (same session): the bash launcher default model is qwen-2.5-coder-3b (was
qwen-2.5-3b) and docs/claude-code.md names it as the recommended model with measured timings.
Trace of the local Claude Code session on a todo app as a test bed (clean directory, GPU,
qwen-2.5-coder-3b): the model wrote app.py and index.html through Write inside a fenced JSON
call (parsed by the lenient reader), the runner answered 20 consecutive turns at 12.3k-16.3k
input tokens in 4-10 s each once the prefix cache was warm, and a two-block parallel Write
reply came back from the array schema. The 3B model also showed its limits: it once wrote
line numbers into a whole-file rewrite, looped on Edit fixes, and needed small code fixes
(missing import json, bytes for wfile.write, Content-Length read, todo.done field) before the
backend passed GET/POST/LIST/PUT/DELETE smoke checks. These are model-quality items, not
runner defects; the runner suite stays green.

Follow-up 7 (same session): streaming path bug found by the qwen3-4b notes-app run - a JSON
array tool call (parallel calls) lost its opening bracket because StreamSegmenter emitted '['
as text before recognising the array; _open_json_call_index now matches [\s*{\s*"name"\s*: and
holds a partial '[' prefix, red-first test added. Comparison on the same notes-app prompt
(clean dir, GPU): qwen-2.5-coder-3b turn 1 116 s (12,370 in / 944 out), then 72 s, 124 s, 39 s;
8 turns in 651 s with a 3x test_notes.py rewrite loop; app.py had a SyntaxError, no import json,
no do_POST. qwen3-4b turn 1 ~435 s (12,380 in / 997 out), then 96 s, 57 s, 22 s; 4 turns in
584 s, no loop, app.py parses and has do_POST but crashes at start (os.makedirs('notes.db'))
and test_notes.py has a SyntaxError. Both models stay below the bar for a 3-file app with
tests; qwen-2.5-coder-3b is 4x faster on the first prefill and stays the default.

Follow-up 8 (same session): /v1/messages now defaults temperature to 0.0 when the request omits
it (Claude Code omits it and the engine default 0.7/top_p 0.9/top_k 40 added noise); red-first
test test_messages_shouldDefaultToGreedyDecoding_whenTemperatureIsOmitted, suites green.

Follow-up 9 (same session): the lenient JSON reader hung on the depth-bomb hardening case
test_parse_tool_calls_deeply_nested_json_returns_none_instead_of_raising (a colon was accepted as
a value-string end, so 100k nested {"a": scanned every inner quote in quadratic time). Fixed by
allowing the colon follower only for member keys (_lenient_strings allow_colon), capping string
candidates at 512 and skipping lenient reads above 400k chars. Full non-hardware suite:
2949 passed, 4 skipped, 24 deselected, 1 xfailed in 214 s; server restart on the fix; two live
requests without temperature returned identical tool name+input. Three new
tests in tests/test_claude_code_launcher.py, 29 passed. End-to-end: a headless Claude Code turn on
qwen-2.5-1.5b answered in 341.5 s at 31,543 input tokens with --max-tokens 1024; 31,543 was
inflated by the repo CLAUDE.md and git status because the test project sat inside this repo - a
clean project directory sends 54,667 bytes / 12,166 tokens.

Follow-up 2 (same session): tools in a fenced JSON call whose string values carry unescaped inner
double quotes (a Python docstring) are now repaired before parsing in anthropic_convert (red-first
test test_parse_tool_calls_shouldRepairUnescapedQuotesInsideAJsonString), and a tagged call gets
the same repair. test_anthropic_convert + test_anthropic_routes + test_server_hardening pass.
Measured end to end: headless Claude Code on qwen-2.5-coder-3b in a clean project directory
created fib.py through a Write tool call in 108.7 s (num_turns 2, 12,160 then 12,374 input tokens,
248 output tokens); fib(0..10) verified.

## Session 2026-12-18 (CLI, part 15) — issue #42: NPU power telemetry ruled unavailable; gamma sweep inconclusive under thermal drift

NPU power-efficiency probe: Level Zero enumerates the NPU (device type 5, "Intel AI Boost") when
zeInit runs without the GPU-only flag, and ZES_ENABLE_SYSMAN_NPU=1 is required on this loader.
Even with both env vars set and while the NPU is actively generating, zesDeviceEnumPowerDomains
on the NPU handle returns NOT_READY. NPU power telemetry is therefore not implemented by this
driver generation (Meteor Lake NPU37XX); power-efficiency claims for NPU offload stay absent
(None plus reason), which the runner already reports honestly. GPU package power via Sysman
continues to work through the project's existing wrapper.

Gamma sweep on the CB speculative path (draft-GPU, scheduler_config): gamma 2/3/4/6/8 measured
34.0/38.0/36.2/19.3/21.5 chars/s - all far below both the plain 105.6 baseline and the 83.6
recorded earlier for the same configuration. The interleaved A/B control run to separate thermal
drift from a real regression was interrupted before producing rounds, so the sweep is recorded as
inconclusive: either the iGPU throttles under sustained sweep load or the list-input generate path
differs from the string-input path measured earlier. No verdict is claimed.

Not done: the controlled A/B (plain vs CB-gamma4, interleaved, machine cold) is the required next
measurement; NPU power needs a driver with NPU Sysman support to ever measure.
## Session 2026-12-18 (CLI, part 14) — issue #42: optimization-loop harness shipped and self-validated

scripts/ov_change_harness.py: one command records a before battery (server-counter speed, local
quality cases, agentic tool-call scenarios) and one command re-runs it after a GenAI rebuild and
prints the measured delta with a verdict; thresholds sit above the measured self-vs-self noise
floor (~1% observed, 10% gate). Two defects found and fixed while validating: run_config needs the
full route path (/api/chat, not "chat"), and the first record exposed a 0/5 local quality reading
that was the harness bug, not the server.

EAGLE3 and MTP CB strategies: audited as untestable here - their step and metric wiring differs
structurally and no EAGLE3 or MTP-capable checkpoint exists on this machine, so they stay
untouched rather than patched blind (honesty rule).

Baseline ov_baseline_pre_eagle_audit.json: qwen3-4b GPU decode 13.61 tok/s in-process, local
5/5, agent 6/6. Next GenAI change can now be judged with: record, rebuild, compare.

Not done: NPU offload power-efficiency measurement (needs a power counter); wheel packaging for
the deployed openvino_genai.dll remains manual copy to two paths.
## Session 2026-12-18 (CLI, part 13) — issue #42: NPU audit closed; CB spec metrics defect fixed upstream

NPU readiness audit: 0.6B on the NPU measures 16.0 tok/s with dynamic shapes and 16.1 tok/s with
static shapes - the wall is the NPU37XX silicon, not our configuration. On this Core Ultra 5 125H
the NPU cannot outrun the GPU draft (46.2 tok/s) or the 4B main on the GPU, so speculative drafting
off the NPU stays rejected on measured grounds.

CB speculative EOS audit: no stateful-style trim bug - EOS and stop handling live in the CB core
sampler/scheduler, which finishes sequences on EOS by design.

Two GenAI metrics defects fixed and pushed (openvino.genai bb2b572): the ContinuousBatching
speculative strategies (fast_draft, dflash) filled only m_token_infer_durations, so
SDPerfMetrics::evaluate_statistics collapsed TTFT/TPOT/latency to the empty-vector sentinel of -1,
which leaked downstream as a fake negative measurement; they now record per-step durations in
m_durations and the CB path reports real TTFT (6435.8 ms) and TPOT (214.2 ms). Also repaired the
non-compiling OVDBG scaffold that shipped in 29b2eb9.

arc-runner side (7fa70c8): telemetry_from_perf_metrics flags a negative TTFT mean as not measured
so the prompt/decode wall split can no longer produce a negative prompt_eval_duration. Red-first
test added; full suite 2922 passed.

Not done: eagle3 and mtp strategies fill no top-level per-step counters (same audit needed);
NPU offload value is power efficiency, not throughput, on this silicon generation.
## Session 2026-12-18 (CLI, part 12) — issue #42: two more GenAI property defects fixed; CB speculative reached; NPU draft wall measured

Multi-turn Claude Code marathon on qwen3-4b: 5 assistant turns, 4 tool uses, files created, but
the model wrote an incomplete slugify (missed the space-to-hyphen and non-alphanumeric rules) and
ended instead of iterating after a test failure; a retry emitted a raw JSON tool call as text -
small-model agentic reliability remains the limiter, the runner plumbing is not.

Two more GenAI source defects fixed and pushed (openvino.genai 29b2eb9): the LLMPipeline fallback
passed draft_model and scheduler_config into the Stateful pipeline (plugin abort, draft ignored),
and ContinuousBatchingPipelineImpl::compile_model let a surviving scheduler_config reach the
device plugin. After both fixes the crash repro constructs cleanly and the ContinuousBatching
speculative path (draft-GPU + scheduler_config) runs and answers correctly.

Measured: CB speculative with a GPU-colocated draft reaches 83.6 chars/s against the 105.6 plain
baseline - closer than every Stateful variant but still a loss. The wall is the draft itself:
0.6B runs at 14.0 tok/s on the NPU (slower than the 4B target on the GPU) and 46.2 tok/s on the
GPU, where it steals cycles from the main model. On this Core Ultra 5 125H, speculative decoding
loses in every measured combination; the champion stays plain qwen3-4b on the GPU CB adapter.

Not done: NPU draft throughput audit (14 tok/s is the NPU-readiness blocker the maintainer wants
attacked); spec perf-metrics telemetry; the CB speculative EOS/stop handling audit (the greedy
trim fix landed in the Stateful fast_draft path).
## Session 2026-12-18 (CLI, part 11) — issue #42: speculative speed matrix measured — plain GPU wins on this silicon

With correctness restored, the full speculative matrix was measured on the same 192-token
generation (chars/s, plain GPU = 105.6 baseline): NPU draft gamma 4 = 17.0, gamma 8 = 18.7;
GPU-colocated draft gamma 4 = 64.7, gamma 8 = 43.7; CPU draft gamma 4 = 28.7, gamma 8 = 19.1.
No configuration beats plain. Root cause measured directly: the 0.6B draft runs at 14.0 tok/s on
the NPU - slower than the 4B target on the GPU (22.95 tok/s) - so every draft step is a net loss;
on the GPU the draft reaches 46.2 tok/s (only 2x) and a ~40% acceptance rate with sync overhead
still loses. ContinuousBatching-forced speculative (ATTENTION_BACKEND=PA) measured the same ~5
tok/s class. A second GenAI property defect was found on the way: scheduler_config reaches the
device plugin when a draft model is present (crash), so CB+draft stays unreachable on this build.

Verdict for this laptop (Core Ultra 5 125H): plain qwen3-4b on the GPU through the CB adapter is
the champion and speculative decoding loses in every measured configuration. ARC_DRAFT_MODEL and
ARC_SPEC_MODE stay opt-in with this measured warning. The EOS-trim source fix stands on its own
(correctness). A future NPU generation with higher token-generation throughput, or a much smaller
draft pair, would need to re-run this matrix before enabling speculation by default.

Not done: spec perf-metrics telemetry (negative prefill counter); re-running the matrix on newer
NPU silicon; gamma/acceptance tuning is pointless at these draft speeds.
## Session 2026-12-18 (CLI, part 10) — issue #42: GenAI source bug FIXED — speculative quality restored to 5/5

The real defect was found inside GenAI's Stateful speculative pipeline and fixed in source
(D:/openvino.genai commit c7ddf0e): a greedy validated block can contain an EOS/stop token with
more accepted tokens after it; the stochastic branch trims such tails via plan_commit but the
greedy branch did not, so the post-EOS tail reached the output and the loop kept generating past
the end of the turn ('391' followed by <|im_end|> then a 'Human: ...' prompt echo).

How it was found: ARC_SPEC_DEBUG instrumentation added to fast_draft_strategy.cpp printed the
per-iteration candidates/reference/accepted token flow; the reference (main model) tokens were
correct throughout and agreed with the draft - the model itself was emitting im_end and the block
machinery was carrying the tail. Every earlier suspect (draft models, devices, tokenizers,
sampling, K, state leaks) was eliminated by controlled experiments.

Build path established: the incremental GenAI tree (D:/openvino_genai_build) is alive again via a
C-junction for the moved source; MSVC toolchain (vcvars + ninja) reproduces the original build;
TBB_DIR patched to the wheel-shipped TBB; the fixed openvino_genai.dll is deployed into
site-packages (old dll backed up as openvino_genai.dll.piyushbackup).

Measured after the fix: qwen3-4b + qwen3-0.6b NPU draft scores 5/5
(docs/benchmarks/quality/local_eval_20261218T112607Z.json). Decode throughput read 4.78 tok/s -
slower than plain GPU (22.95) - so the speed question (acceptance rate, gamma, spec telemetry
which also reported a negative prefill counter) is the next iteration, not correctness.

Not done: spec-mode speed tuning; the spec perf-metrics telemetry fix; wheel packaging flow for
the fixed dll (current deployment is a dll swap); NPU-draft latency on long generations.
## Session 2026-12-18 (CLI, part 9) — issue #42: agentic tool-call harness, first battery green

New scripts/agent_eval_harness.py measures the dimension arc_local_eval does not: tool-call
quality on the Anthropic route - single call with typed args, correct tool choice, refusing to
call when unneeded, using a tool_result turn, parallel calls. Auto-graded from the response body,
results to docs/benchmarks/quality/agent_eval_<stamp>.json (schema agent_eval.v1).

First measured battery (qwen3-4b GPU): 6/6 in 10.1 s total; qwen3-1.7b 6/6 in 57.4 s. Tool-calling
quality - the dimension Claude Code depends on - is fully green on the champion model.

Not done: repeats >1 for flakiness, qwen3-8b battery, wiring the harness into the delivery checks.
## Session 2026-12-18 (CLI, part 8) — issue #42: speculative corruption root-caused to state leaks, prompt-lookup mode wired

The speculative corruption was reproduced at the raw openvino_genai level and bisected for hours.
Measured evidence chain: (1) any draft device (NPU/GPU/CPU) pollutes output identically; (2) the
target model as its own draft pollutes too, so no draft model is at fault; (3) acceptance metrics
report 0.0 while draft-style text leaks; (4) K=1/2/4 identical; (5) sequential generate() calls on
one pipeline leak KV state - the second call continues the first turn's context ("Reply with
exactly: PONG" produced mid-thought garbage from turn one); (6) the installed build is the user's
custom GenAI branch (piyushmakhijabranch) and llm/pipeline.cpp carries an upstream FIXME about
exactly this ("resolving issues with GPU and CPU for StatefulSpeculativeLLMPipeline"): with a
draft model on GPU the factory can fall through to plain StatefulLLMPipeline with the draft
property still attached. The plain OpenVINOGenAIEngine path is clean because its GPU scheduler
config routes it through the ContinuousBatching adapter.

Conclusion: the defect is inside the GenAI Stateful speculative path of this custom build, not in
arc-runner logic. ARC_DRAFT_MODEL and the new ARC_SPEC_MODE stay opt-in; prompt-lookup is wired as
the only draft-free speculative mode (speculative_from_env accepts ARC_SPEC_MODE=prompt_lookup,
get_or_load_engine gained spec_mode; red-first tests, 275 green). The GenAI source fix (D:/openvino.genai,
build tree D:/openvino_genai_build, ninja incremental) is the next major item: instrument
fast_draft_strategy token flow, fix the state leak and the factory fall-through, rebuild the wheel.

Not done: the GenAI source fix and wheel rebuild; a measured prompt-lookup speed number on
repetitive-content workloads.
## Session 2026-12-18 (CLI, part 7) — issue #42: ARC_DRAFT_MODEL wired, heterogeneous pair measured broken, champion confirmed

ARC_DRAFT_MODEL/ARC_DRAFT_DEVICE/ARC_DRAFT_GAMMA now reach get_or_load_engine from every route
(Anthropic, OpenAI, Ollama; red-first tests in tests/test_model_manager.py; 273 green). The hybrid
speculative pair was then measured for the first time through the API battery: qwen3-4b GPU target
plus qwen3-0.6b NPU draft scored 0/5 with corrupted chat text (prompt echo with foreign "Human:"
turns). A direct two-variant smoke test showed rolling_acceptance_rate 0.0 for both the NPU draft
and prompt-lookup modes - the draft contributes nothing when clean and the accepted tokens corrupt
output when they fire; the defect sits in the GenAI draft pipeline internals (tokenizer alignment
of accepted tokens), not in the wiring.

Model matrix completed on the Arc iGPU (docs/benchmarks/quality/local_eval_20261218T060459Z.json):
qwen3-4b 5/5 at 22.95 tok/s decode is the champion; qwen3-1.7b 5/5 at 18.56 tok/s is the fast
fallback; qwen-2.5-coder-3b 4/5 at 28.43 tok/s misses one arithmetic case; qwen3-8b is 5/5 after
the thinking fix but 12.63 tok/s. Also measured: qwen3-4b native window is 40960, and the earlier
medium-effort "hang" did not reproduce (11 min session, correct answer) - it was transient, not
reproduced with instrumentation present.

Not done: fixing the GenAI draft acceptance/tokenizer defect (ARC_DRAFT_MODEL stays opt-in);
MULTI/HETERO composition benchmarks for concurrent throughput via the CB scheduler.
## Session 2026-12-17/18 (CLI, part 6) — issue #42: library-agent bridge, effort matrix, multi-agent quality

New `scripts/run-library-agent.sh` flattens a claude-global-library agent onto the runner
(front-matter tools minus web tools become the tool list, body becomes the system prompt, session
starts inside the library). Red-first tests in `tests/test_claude_code_launcher.py`. Verified:
tax-optimizer-agent on qwen3-4b answered the 80C question correctly in 121.6 s.

Measured: effort `low` is the only reliable level (medium hung >700 s before a first turn);
library SKILL.md files are ~36 KB, and a full Read degrades the next turn's prefill to ~20 tok/s
(>9 min) - Grep-then-answer is the working grounding pattern (274 s, correct). A two-agent
file-handoff workflow ran end to end but the 4B model's tax arithmetic failed audit (wrong
sections, a ₹25,00,000 typo for ₹25,000, 80CCD(1B) placed in the new regime, inconsistent totals;
agent 2 never wrote its file). Honest verdict recorded in docs/claude-code.md: single grounded
questions work, unsupervised multi-agent arithmetic does not.

Not done: qwen3-8b agent runs for quality comparison; medium-effort hang root cause; a guided
prompt pack that forces Grep grounding.
## Session 2026-12-17 (CLI, part 5) — issue #42: measured token visibility, multi-turn tools verified

The multi-turn agentic run worked in one pass: qwen3-4b emitted Write, Edit and Read tool_use
blocks in a single turn, all three executed, and the read-back answer matched the file on disk
(19.9 s warm). The Anthropic egress log now carries a measured `messages usage` line
(`usage_log_line`, red-first test) with input_tokens/output_tokens per request. Measured on a
trimmed launcher turn: input_tokens 11,968 - so ARC_CONTEXT_WINDOW=32768 holds ~18k headroom,
and the earlier prompt-too-long failure came from a manual run without the launcher trims.

Not done: qwen3-8b as the agent model; a longer autonomous session.
## Session 2026-12-17 (CLI, part 4) — issue #42: Claude Code end-to-end VERIFIED on a local model

Claude Code 2.1.336 headless (`-p`, `--output-format stream-json`) ran against `arc-runner serve`
with qwen3-4b on the Arc iGPU and completed an agentic file creation: the model emitted a
`tool_use: Write` block, Claude Code executed it, and the file content verified on disk
(`D:/tmp/cc_e2e/hello.txt`). The earlier "the model picks a path Claude Code refuses" gap did not
reproduce with the trimmed launcher flow.

Measured: cold first turn 140.2 s (full system-prompt prefill), next turn 3.6 s with the same
prefix (GPU prefix caching), warm full task 9 s. The Anthropic no-tool render path now also uses
the engine template hook with the thinking decision (red-first test in
`tests/test_anthropic_convert.py`), so `/v1/messages` answers clean without a thought block.

Requirements observed: `ARC_MODEL_ALIASES` must be set when the server is started outside the
launcher (otherwise `claude-sonnet-4-5` 404s); `ARC_CONTEXT_WINDOW=32768` sat boundary-close to
Claude Code's trimmed prompt (one run passed, the next hit "Prompt is too long" - the prompt size
varies with dynamic sections); headless mode needs `--allowedTools` or Write stops at the
permission prompt. Fidelity note: the 4B model added a trailing period to the exact requested
text. `docs/claude-code.md` status updated from UNVERIFIED to measured.

Not done: multi-turn agentic sessions (the 22k-prompt turn cost question), qwen3-8b as the agent
model, and a fix for the boundary-close context window.
## Session 2026-12-17 (CLI, part 3) — issue #42: ARC_THINKING now governs plain chat, 34-36x wall-time cut

The local eval battery measured qwen3 thinking blocks burning the answer budget on plain chat:
qwen3-4b needed 144.8 s wall for five small cases and qwen3-8b returned an empty, truncated
string for the coding task (thought block ate the token budget). Root cause: thinking_for_tools()
was only consulted for tool requests; OpenAI and Ollama plain chat rendered with thinking=None,
so Qwen3's template default (thinking on) ran.

Fix red-first: added `thinking_for_chat()` sharing the ARC_THINKING resolver and passed its
decision at the `routes_openai._chat_prompt` and `routes_ollama` render_chat call sites (8 new
tests, 288 green across chat template, Anthropic and server suites).

Re-measured on the Arc iGPU (`docs/benchmarks/quality/local_eval_20261217T150259Z.json`):
qwen3-4b 5/5 at 4.0 s total wall (was 144.8 s), qwen3-8b 5/5 at 6.8 s (was 233.2 s, coding was
a truncated failure). Decode throughput unchanged within run noise. Set `ARC_THINKING=on` when
a hard task wants the thought block back.

Also: the OpenVINO compile cache and pip cache moved to D (user-scope `ARC_CACHE_DIR` and
`PIP_CACHE_DIR`, junctions on the old C paths); `scripts/check_model_storage.py` now verifies
all five roots. Not done: Claude Code end-to-end agentic run remains unverified; the
qwen-2.5-coder-3b arithmetic miss (4/5) is a model capability limit.

## Session 2026-12-17 (CLI, part 2) — issue #103: video quality, a way to see the clip, card defaults

The first clips were mush: middle-frame Laplacian variance 1.5 to 6 with almost no motion.
`scripts/video_see.py` (new) extracts frames, measures sharpness, the 4x down/up error and
frame-to-frame change, and asks the local InternVL VLM (internvl2-1b-int4-ov on the GPU) what
each frame shows. That is how a clip can be judged without a person watching it.

Measured (LTX-Video int8, 512x512, hybrid text encoder CPU + transformer/VAE GPU): the soft
output was neither the device (CPU-only and hybrid runs measured the same) nor the step count
(8, 25 and 40 steps: 2.8, 2.8, 1.5) nor the guidance (3.0 and 7.5: 16.6 and 18.8). The terse
still-life prompt "a red apple on a wooden table" stayed soft, while a motion-rich prompt at
the same settings measured 79.6 to 251.7 in the same engine (sailboat, close-up product shot).
The model card's recipe (descriptive prompt with camera motion, 20+ steps, guidance 3.0, its
negative prompt, 8n+1 frames) is now the default:

1. `POST /api/vision/generate-video` defaults: 25 frames, 25 fps, 20 steps, guidance 3.0 and
   the card negative prompt when none is sent (four new tests in
   `tests/test_video_engine_per_component.py`).
2. The studio pane offers 25/17/9 frames and 25/24/16 fps.
3. The route keeps one loaded VideoEngine per (model folder, device mix) on the app state, so a
   second request no longer pays the 4-5 minute load.
4. `scripts/video_see.py` is the inspection tool for clips.

Route with the new defaults on the Arc iGPU: 200, `video/mp4`, 115,020 bytes, 25 frames,
25 fps, 647.3 s cold (load plus first generation), Laplacian variance 50.7 to 57.4 across four
sampled frames. The 1b VLM calls the red fruit a bell pepper; a second opinion from
internvl2-4b was requested and its answer is recorded in `docs/uiux/MEDIA_RUNS.md`.

Not done: no steps/guidance/resolution control in the pane; the engine is cached per app
process only (a server restart pays the load again); a sharper prompt is a user-facing hint,
not an enforced rule.

## Session 2026-12-17 (CLI) — issue #103: video generation measured, per-component video devices, model fallback

The studio's video pane failed because the default model id `ltx-video` resolved to an empty
folder while the installed weights sat in `D:\ai-models\arc-runner\ltx-video-int8` (OpenVINO
INT8, 6.7 GB). The 237 GB `D:\ai-models\ltx-src` download and the `D:\venvs\ltx` export
started for a re-export are not needed for this.

Three defects fixed red-first (`tests/test_video_engine_per_component.py`, nine tests):

1. `VideoEngineConfig.text_encode_device / transformer_device / vae_device` were accepted and
   never used. `VideoEngine.load_model` now compiles each component on its device through
   `Text2VideoPipeline.compile(text, denoise, vae)`, swallows nothing, reports the real device
   mix (`component_devices`, `active_device` = `CPU+GPU+GPU` when they differ) and passes a
   device-keyed `CACHE_DIR`.
2. `POST /api/vision/generate-video` now resolves the default model id to the first installed
   LTX folder that has `model_index.json`, and accepts the three component device fields; the
   studio pane sends `text_encode_device: "CPU"`.
3. The compile cache helper moved to `engine/compile_cache.py` (shared by the LLM and video
   engines); `openvino_engine` re-exports `device_key`, `CACHE_DIR_ENV`, `DEVICE_KEY_MAX_LEN`.

Measured on the Arc iGPU (15.4 GB shared memory): the T5 text encoder aborts the process when
compiled for the GPU; transformer (66.76 s), VAE decoder (40.33 s) and VAE encoder (15.64 s)
compile on the GPU alone. With text encoder CPU and transformer + VAE GPU: load 436.63 s cold,
196.90 s with the compile cache warm; a 17-frame 512x512 8-step clip (guidance 3.0, seed 1234,
24 fps) took 310.65 s the first time in a process and 88.58 s / 95.54 s afterwards; the mp4
decodes to 17 frames at 24 fps in OpenCV; middle frame 43,967 unique colours. Route with the
default model id: 200, `video/mp4`, 23,539 bytes, `X-Latency-Sec` 384.897 (CPU fallback path,
before the per-component fields). Studio pane: playable `<video>` element after 852.4 s on the
CPU fallback path. Not completed: the studio flow with the storyboard LLM loaded AND the GPU
video path in one 16 GB machine - 0.5 GB free RAM after 12 min, run stopped.

Honesty notes: the storyboard cards came from the deterministic fallback segmentation (the LLM
answer failed JSON parsing), not from the LLM as `docs/uiux/MEDIA_RUNS.md` implied; that
sentence is corrected. Semantic quality of the generated clip is UNVERIFIED (pixel statistics
only; the shared vision tool refused on account age). A shell without `ARC_CACHE_DIR` wrote
7.4 GB of compile cache into `C:\Users\techd\.arc-runner\cache\ov_cache`; that folder was
removed and the runs use `D:\ai-models\arc-runner-cache`.

Three contract-test failures that were red in the tree are fixed: `GET /api/adapters`
echoed the absolute adapter path (it now returns the folder name, `routes_lora.py`), and
`GET /api/vision/models` (added by the #103 UI session) got an explicit `operationId` and a
documented 500, so the two ratchets are back at 29 auto-generated ids and 15 operations
without a documented 4xx/5xx.

Gates: `pytest -m "not hardware"` exits with no FAILED line (4 platform skips, 1 documented
xfail; the counts line is not printed because the project addopts already pass `-q`); one
earlier run had `tests/test_npu_graph_rewriter.py::TestKvShapeFreezingProperties` fail a
Hypothesis `Input generation is slow` health check while the machine was loaded, and it passes
in isolation and in the clean rerun. `ruff --select E9,F63,F7,F82,F841` clean;
`check_docs_sync.py`, `check_delivery_docs.py` and `validate_bench_json.py` clean.

Still uncommitted in the tree from 2026-12-15 (a separate feature, not touched here):
composed-device support (`normalize_device_string`, `ARC_DEFAULT_DEVICE`, launchers,
`tests/test_composed_devices.py`) plus the untracked `scripts/arc_coding_bench.py` and two
coding-bench result files.

## Session 2026-12-15 (CLI) — Claude Code compatibility: tools reach the model, SSE tool calls, launcher settings

Claude Code could not do agentic work against the runner even though `/v1/messages` answered. Four
defects were found by measuring the real client traffic and fixed red-first:

1. `anthropic_convert.build_prompt` looked for an engine hook `render_chat_with_tools` that no engine
   implemented, so every tool request fell back to hard-coded ChatML plus a text instruction. A Llama
   model was therefore fed ChatML it does not know and answered with `<|reserved_special_token|>`
   garbage. `OpenVINOGenAIEngine.render_chat_with_tools` now renders through
   `chat_template.render_chat(..., tools=...)`, so each model receives tool schemas in its own
   template (`tools=` is supported by llama-3.2, qwen-2.5-coder and qwen3 templates; verified on all
   three tokenizers).
2. Reasoning models spent 915 s inside a `胚胎/think` block before any tool call. `ARC_THINKING`
   (default `off` for tool requests) now passes `extra_context={"enable_thinking": false}`, the only
   lever `openvino_genai.Tokenizer.apply_chat_template` exposes. Measured after the change: 3/3 tool
   calls, 1-2 s each, short context.
3. `parse_tool_calls` only understood `<tool_call>` blocks, so a model that answers with a fenced or
   bare JSON object (` ```json {"name": "Write", ...} ``` `) had its work shown as text. The parser now
   also reads that shape, tolerates pretty-printed objects, and repairs raw newlines inside JSON
   strings (qwen-2.5-coder emits file content unescaped). `StreamSegmenter` holds a possible JSON call
   until the stream ends so the streaming route emits a real `tool_use` block.
4. Both launchers started `serve --default-model` behind a 30 s health deadline and never told the
   server which context window to use. They now wait 180 s, export `ARC_CONTEXT_WINDOW` read from the
   model's `config.json`, export `ARC_MODEL_ALIASES` mapping Claude model ids onto the selected model,
   print their banner on stderr, and `--dry-run` no longer requires a live server.

Measured facts (Arc iGPU, 2026-12-15): Claude Code's default request is 375 KB / 112 tools (~95k
tokens); with the launcher's settings it is 116 KB / 2 tools and **22,170 prompt tokens**; one turn
at that context takes 10 min (≈2 tok/s decode). Streaming `/v1/messages` returns
`stop_reason: tool_use` with `input_json_delta` carrying `{"file_path": "stats.py", ...}`.

Gates: `pytest -m "not hardware"` 2857 passed / 0 failed / 5 skipped, ruff 0 problems,
`check_docs_sync.py` 0 problems, `check_delivery_docs.py` 0 problems, `validate_bench_json.py`
6 files / 0 invalid.

Not done: Claude Code end-to-end file creation on the 3B model (a tool executes, but the model picks
a `.claude/memory` path that Claude Code refuses); the 22k-prompt turn cost makes a multi-turn agent
loop impractical on this iGPU.

## Session 2026-10-31 — qwen-2.5-1.5b + deepseek-r1-1.5b benchmarks published

Completed (commit `090e4ab`, issue #49):
- Qwen-2.5-1.5B INT4 mean GPU decode throughput extracted from existing 30-run harness: **40.44 tok/s** (n=90).
- DeepSeek-R1-1.5B quick benchmark result already saved (`quick_v1`, 5-run, 31.88 tok/s).
- `validate_bench_json.py` glob fixed (`*.json` → `*.v1.json`) so quick_v1 files are excluded.
- `TestQuickBenchSchema` (13 tests) appended to `tests/test_bench_results.py`; all pass.
- README performance table updated with both measured values + source footnotes.
- Also completed prior session's transpiler fix (#47, `bd5377e`): removed legacy `<meta_data><bin_file>` XML element that OpenVINO 2026.4.1.0 rejects; added per-tensor bin offset/size tracking.

Next: WP-PERF & WP-CONC (WP-03 serial worker, WP-04 continuous batching scheduler, WP-06 pybind11 native binding, WP-05 speculative decode engine, and WP-07 thermal monitor completed and verified).

## Session 2026-12-02 (CLI) — environment defects fixed, suite green, release hygiene

Four real defects were found and fixed red-first, all with tests:

1. `Utils`: Windows DriverStore keeps every installed driver package, so several `ze_loader.dll`
   copies coexist. `initialize_windows_dll_environment()` registered those directories with
   `os.add_dll_directory`, so ctypes resolved a stale loader whose `zeInit` threw a C++ exception
   (`0xe06d7363`) or blocked. The System32 loader now wins whenever it exists, and the DriverStore
   copy stays the fallback when it does not. This is what made `scripts/probe_hardware.py` and four
   `test_benchmark_measurement.py` cases time out after 60 s.
2. `devices.sysman`: `zes_preinit()` dropped its `ctypes.CDLL` handle, which unloaded the loader and
   lost its init state between `zesInit` and `zeInit`. Handles are now kept in `_LOADER_HANDLES`.
3. `core.logging`: the Rich console handler wrote to **stdout**, so one WARNING (the transpiler's
   graph-synthesizer fallback) was prepended to every `--json` document and made it unparseable.
   Console records now go to stderr.
4. `deps`: `openvino 2026.5.0` installed by pip next to `openvino-genai 2026.4.1.0` broke every
   engine import with `DLL load failed ... The specified procedure could not be found`. `openvino` is
   now pinned to `>=2026.4.1,<2026.5`, and `arc-runner doctor` reports the pair with the fix.

Also: the perf gate `PCC-3` asserts a median budget plus a 5 ms p99 regression ceiling instead of a
50-sample p99 (it failed at 1809 us on a loaded machine while the median stayed near 50 us); the two
stale draft-device tests assert the documented NPU -> GPU -> CPU chain; `docs/testing.md`'s matrix is
now generated by `scripts/render_test_matrix.py` (CI fails on drift) and its counts were re-measured.

New: `arc-runner doctor` (7 pre-flight checks, `doctor.v1` JSON, one remediation line per problem),
`LICENSE` (Apache-2.0), `SECURITY.md`, `CODE_OF_CONDUCT.md`, issue and PR templates,
`dependabot.yml`, `scripts/bench_flash_stream_layers.py`, `scripts/verify_gap11_greedy_regression.py`.
The README benchmark table was rewritten: its "Ollama baseline" column was OpenVINO-on-CPU numbers
and two rows were estimates inside a measured table. Every row now cites a committed result file.

Verified on this machine (Windows 11, Core Ultra 5 125H): `pytest -m "not hardware"` gives
**2719 passed, 4 skipped, 24 deselected, 0 failed (357.95 s)**; `check_docs_sync.py`,
`check_delivery_docs.py`, `validate_bench_json.py` and `render_test_matrix.py --check` all exit 0.
`arc-runner doctor` reports 7 ok, 0 warn, 0 fail.

Not done: nothing was run on other silicon (no A770/B580/Lunar Lake); `pytest -m hardware` was not
run; the GAP-11 greedy A/B on Qwen3 is still blocked by two upstream errors (NPU compiler
`ZE_RESULT_ERROR_INVALID_NULL_POINTER` and a `read_value.cpp:86` shape check), so no plain-vs-spec
token comparison exists; the GAP-11 patch is still not submitted upstream; `probe.json` was not
regenerated and no new benchmark numbers were produced.

## Session 2026-12-02 (CLI, part 2) — repository restructure

Structure only; no behaviour change except the import paths listed below.

- `scratch/` (61 tracked files) dissolved: `scripts/live/` (live benchmark runners), `scripts/verify/`
  (upstream-gap verification scripts + `fixtures/`), `scripts/diagrams/` (UML/draw.io tooling),
  `docs/research/upstream/` (PR and issue drafts), `docs/benchmarks/results/legacy/` (measured files
  that are not schema-v1). Screenshots and one unused helper left git for `.local-archive/`
  (gitignored); `probe_new.json` (a UTF-16 file written by PowerShell) and the generated
  `benchmarks/reports/` files were deleted from git and are now ignored.
- `arc_runner.benchmarks` merged into `arc_runner.benchmark`; `arc_runner.hardware.silicon_profiles`
  moved to `arc_runner.devices.silicon_profiles`. Both old packages are gone. Import sites updated in
  `cli/main.py`, `server/app.py`, `bottleneck_analyzer.py`, `tests/test_silicon_telemetry_triad.py`
  and `tests/test_silicon_profiles.py`; the affected test modules pass.
- Every `scratch/...` reference in living docs (README, CONTRIBUTING, `docs/benchmarks/*`,
  `docs/community_benchmarks.md`) and in the moved scripts was repointed. Historical delivery
  records (`DECISION_LOG.md`, `reviews/`, `stages/`) were deliberately left untouched.
- The README layout section now documents the real tree, including which directories are generated
  and never committed.

Not done: no new measurement was produced; `probe.json` was not regenerated (its stale
`cpu`/`driver_versions` fields are unchanged).

## Session 2026-12-03 (CLI) — issue #94: doctor false FAIL, tts --json payload, lint sweep

Three defects from the #93 live audit, each with a red-first test in
`tests/test_audit_polish_94.py` (five tests) and `tests/test_doctor.py` (two new cases).

1. `arc-runner doctor` reported `FAIL openvino_versions` on a correctly working install. The
   patched Intel Arc wheel records its upstream build in `dist-info` (`openvino-genai 2026.4.1.0`)
   while shipping runtime `openvino_genai 2026.5.0.0-23-6f5124dc062`, so the distribution comparison
   was wrong about the runtime. `check_openvino_versions()` now takes the live
   `openvino_genai.__version__` as the authority when the distribution series differs: same series
   as `openvino` is a `WARN` naming both values, a genuinely skewed series (or an unimportable
   runtime) stays `FAIL`. Measured on this machine: `6 ok, 1 warn, 0 fail, 0 unknown`.
2. `arc-runner tts --json` dumped the whole waveform (`res.model_dump_json`) — 33,600 floats for
   one word. It now prints one compact JSON object with `output_file`, `sample_count`,
   `sample_rate`, `duration_s`, `latency_s`, `rtf`, `device_used`, `voice_used`, `model_name`; the
   samples stay in the WAV. Measured CPU run: `sample_count 33600`, `latency_s 3.85`, `rtf 2.75`,
   12.4 s wall for the whole command.
3. `ruff --select E9,F63,F7,F82,F841` is clean across `src` and `tests` after removing the unused
   locals in `flash_stream/engine.py`, `lora_manager.py`, `video_engine.py`,
   `orchestrator/slide_compositor.py` and three test modules. The dead `seed` assignment in
   `video_engine.py` was not dropped silently: `VideoGenerationRequest.rng_seed` now reaches the
   pipeline as `generator=CppStdGenerator(seed)`, the only channel OpenVINO 2026.5 offers
   (`VideoGenerationConfig` has `generator`, not a seed number), and a test shows two generators
   from one seed produce the same sequence.

Kokoro on `--device GPU` does **not** hang, so no code changed: `arc-runner tts "Hello" --device GPU`
completed with exit 0 in 62.09 s wall (39.44 s synthesis, RTF 28.17) against 12.45 s wall (3.85 s,
RTF 2.75) on CPU, both producing the same 33,600 samples. The first-run cost is kernel compilation
and dispatch of the small Kokoro graph on the iGPU; the honest guidance is CPU for short utterances
until that compile is cached.

Verification: `pytest -m "not hardware" -q` over 2771 selected tests exits 0 with the four documented
platform skips; `check_docs_sync.py`, `check_delivery_docs.py` and `validate_bench_json.py` are clean.
Not verified: nothing on the NPU, and no Studio UI work (the untracked `tests/test_ui_no_fake_data.py`
from the in-progress Studio shell refactor has two failing assertions and was left untouched).

## Session 2026-12-14 (CLI) — issue #95: studio shell refactor landed

The studio UI work in the working tree is committed, not rewritten: 18 tracked files plus
`static/js/shell.js`, `static/css/{chrome,shell,components}.css`, `devices/telemetry.py`,
`scripts/ui_math.py`, seven `docs/uiux/*.md` specs and four new test modules.

- `devices/telemetry.py` returns a reading or `None` with a reason; the cockpit has no
  defaulted number. `scripts/ui_math.py` derives the type scale, line height, WCAG/APCA
  contrast and Fitts/Hick budgets the chrome uses.
- Landing hygiene: `server/app.py` imported `routes_ui.router` twice (F811, harmless but
  ambiguous) and five imports went unused during the refactor; both removed.
- Verified in a real browser against `arc-runner serve`: the server chip renders
  `:PORT OK` from `GET /health` and the model chip renders the live count from
  `GET /api/tags` (7 installed models, same seven names), no console errors, no 4xx other
  than `favicon.ico`, and no horizontal overflow at 1264 px or 390 px. The mobile sidebar is
  an off-canvas drawer that opens from `#btn-nav-drawer`.
- Gates: `pytest -m "not hardware"` green with the four new modules included,
  `check_docs_sync.py` and `check_delivery_docs.py` clean.
- Not done: nothing ran on the NPU, and no studio generation (image/video/audio) was
  produced — only the read-only cockpit was exercised.

## Session 2026-12-15 (CLI) — issue #97: backend verification on real silicon

The studio shell is another session's work and was left untouched. This session only measured
the backend, with live requests against `arc-runner serve` plus hostile input feeds.

Two defects fixed (red-first, `tests/test_device_memory_probe.py`, `tests/test_api_contract.py`):
1. `DeviceInfo.total_memory_mb` / `free_memory_mb` were serialised by `/api/devices` and never
   assigned anywhere in `src/`, so every device reported `null` while `/api/telemetry` read
   8015 MB from Level Zero on this machine. `DeviceDetector._attach_gpu_memory()` now asks Level
   Zero per GPU index and leaves the fields null (never zero) when the probe cannot answer.
2. `/api/hello` was one `api_route` over `["GET","HEAD"]`, so `/openapi.json` published
   `api_hello_api_hello_get` twice. Two declarations with explicit ids (`hello_probe`,
   `hello_probe_head`) make 45 operations with 45 unique ids.

Verified healthy on this machine: no 5xx on any route, structured 422/400 for malformed bodies,
no open-path leak (everything but `/`, `/health`, `/docs`, `/openapi.json`, `/static/*` and
`/api/hello` answers 401 without the key), traversal rejected on `/api/pull`, six hostile GGUF
files rejected in <= 11 ms with typed errors, serial worker keeps FIFO order with `/health`
`busy_for_s` tracking the live request, and both streaming framings are correct.

Open, reported and not changed: `/api/ollama/local` returns absolute manifest paths;
`DeviceInfo.driver_version` is still always null; the repo carries 182 F401 and 11 F811 findings
outside the project's lint gate (all procedural style, none a production bug).

## Session 2026-12-15 (CLI, part 2) — issue #98: contract guards from the api-contract-pipeline

The one-off backend sweep is now a gate. `tests/test_api_contract.py` holds eleven tests:

- auth: every documented operation outside `/`, `/health`, `/docs`, `/openapi.json`,
  `/static/*` and `/api/hello` (GET/HEAD) must answer 401 without a key — mutation-checked by
  making `/api/tags` open, which fails the test;
- malformed bodies: all 28 POST routes answer 4xx to an empty and to an unparsable body, with no
  traceback;
- leakage: no response body echoes an absolute host path or a traceback, with `/api/ollama/local`
  carried as a non-strict xfail so a fix surfaces as XPASS;
- the `api-contract-pipeline` AC.5 proxies, measured on the served schema: `C_api = 1.000` against
  the 0.85 gate; 29 auto-generated `operationId`s and 15 operations that document no 4xx/5xx are
  pinned as ratchets that may only go down (both mutation-checked).

Reported, not changed: `POST /v1/studio/benchmark` treats an empty body as valid because every
`BenchmarkRequest` field has a default, so an empty POST starts a real multi-model co-benchmark
that runs for minutes. That is a product decision about defaults, not a contract defect.

## Session 2026-12-16 (CLI) — issue #99: model-agnostic chat, measured on real silicon

The project claimed to run any OpenVINO model; measurement showed chat quality depended on the
model family because every chat path hard-coded ChatML (`<|im_start|>`), which is Qwen's format.
`arc_runner/engine/chat_template.py` now renders turns with the tokenizer's own template, and both
`/api/chat` and `/v1/chat/completions` prefer it, keeping ChatML as the fallback.

Proof on the Arc iGPU (GPU only, median of 3, server-reported decode speed):

| Model | quality before | quality after | decode tok/s |
|:--|:--:|:--:|:--:|
| llama-3.2-3b | 3/5 | **5/5** | 18.75 |
| phi-3.5-mini | 1/5 | **3/5** | 19.40 |
| qwen-2.5-coder-3b | 4/5 | 4/5 | 19.35 |
| qwen3-1.7b-int4-ov | 5/5 | 5/5 | 23.69 |

Battery: exact arithmetic, exact JSON, strict instruction following, grounded extraction, and a
coding task whose function is executed against 11 unit tests. Result files:
`docs/benchmarks/quality/local_eval_20261214T144747Z.json` (before) and `..._145620Z.json` (after).

Two harness defects produced false numbers first and are fixed with tests: a zero-width space inside
`strip_thinking`'s marker (Qwen3 answers graded wrong although correct) and truncation detected by an
empty answer instead of `eval_count >= max_tokens`. Twenty-two tests now cover the harness and the
rendering (`tests/test_local_eval_harness.py`, `tests/test_chat_template_render.py`).

Model storage: `D:i-modelsrc-runner` (12 GB) and `D:i-modelsrc-runner-cache` (4.2 GB),
driven by `ARC_RUNNER_MODELS_DIR` and `ARC_CACHE_DIR`, both documented in the README. `C:` regained
about 13 GB.

## Session 2026-12-16 (CLI, part 2) — issue #100: multimodal features measured, STT broken twice

Speech-to-text was broken for every request, and neither cause was the model:

1. `routes_media.py` read `res.language`; `TranscriptionResult` had no such field, so every
   `/api/audio/transcribe` call raised `AttributeError` and answered HTTP 500. A `language` field
   now carries the language the decode was conditioned on (`auto` otherwise).
2. `AudioEngine._is_silence_or_noise` measured spectral entropy on `samples[:512]` only. A TTS clip
   opens with a leading pause, that window was all zeros, `sum(|FFT|2) == 0.0`, so the entire
   recording was gated as silence: HTTP 200 with `text: ""`. The gate now inspects the loudest
   window (`_loudest_window`); digital silence and inaudible noise still gate.

Proven through the server on the Arc iGPU: kokoro-82m synthesises the sentence in 14.61 s to a
157,244-byte WAV, whisper-base transcribes it in 3.45 s, transcript "The quick brown fox jumps over
the lazy dog." with **word recall 1.0**. Embeddings (all-MiniLM-L6-v2): 384 dims,
cos(related) 0.871 vs cos(unrelated) 0.119, 20.68 s for three texts.

Reported, not fixed: the embedding model does not compile for the NPU on this driver/build
(`vpux-compiler Failed Pass OneShotBufferizeVPU2VPUIP`); the route logs the fallback and runs on the
GPU, so the README's "embeddings, including on the NPU" is not true here yet.

Result file: `docs/benchmarks/quality/local_eval_extras_20261216.json`.

## Session 2026-12-16 (CLI, part 3) — issue #101: completion path parities, NPU measured

`/api/generate` was the last chat-shaped path sending a bare prompt. It now renders the model's own
template (`_templated_generate_prompt`) and honours Ollama's `options.raw: true` escape hatch; two
red-first tests pin both behaviours. The evaluation harness gained `--route chat|generate` and now
sends `device` inside the request, so a run labelled NPU really runs on the NPU.

Measured on the Arc iGPU through the running server:

| Model | Device | decode tok/s | quality | notes |
|:--|:--|--:|:--:|:--|
| llama-3.2-3b | GPU via /api/generate | 20.34 | 5/5 | was 1-3/5 before templating |
| phi-3.5-mini | GPU via /api/generate | 21.06 | 3/5 | rambles on the JSON case |
| qwen3-4b | GPU | 21.63 | 5/5 | 84.6 s cold load, 2.2 GB INT4 |
| qwen3-0.6b-int4-ov-npu-certified | **NPU** | 14.87 | 4/5 | first NPU number in this project |
| qwen3-0.6b-int4-ov-npu-certified | GPU | 23.76 | 3/5 | same model, GPU |
| qwen3-0.6b-int4-ov | GPU | 38.58 | 4/5 | fastest decode measured so far |
| qwen3-0.6b-int4-ov | NPU | blocked | — | `500 Failed to load engine`: only the certified graph loads |

Blocked: `Lightricks/LTX-Video-openvino-int8` answers with the Hugging Face authentication notice, so
text-to-video has no weights here and remains unmeasured.

## Session 2026-12-16 (CLI, part 4) — text-to-image measured, video still blocked

`arc-runner generate-image` with LCM DreamShaper v7 on the GPU produced a 512x512 PNG (322,298
bytes) from "a red apple on a wooden table, studio light" in **3.97 s** of pipeline time (62.4 s wall
including the cold model load), 4 inference steps, seed 1977051638. Denoise 706 ms, VAE decode
1,116 ms, 176 ms per step. Pixel statistics: mean 57.0, std 39.1, 40,426 unique colours, so the
render is not a flat or degenerate frame.

Not claimed: whether the picture actually shows a red apple. The vision check tool answered HTTP 403
on this machine, so semantic quality is recorded as UNVERIFIED rather than assumed.

Result file: `docs/benchmarks/quality/local_eval_image_20261216.json`.

## Release 0.2.7 documentation (2026-11-07)

Local commits 411cde5, e4152c2, 4c492c2, 1fedcca, 96653c1, b2cc880 (issues #67, #68, #69) are recorded in `stages/NPU-0.2.7/STAGE.md` and the CHANGELOG `[0.2.7]` entry. Not done: quality of requantised models is unmeasured, NPU compile has not been run, Parameter and Result bounds are not done, the mutation campaign has not been run. Version files are bumped separately by the maintainer.

## State (2026-10-30)

| Slice | Record | State |
|:--|:--|:--|
| S-A honesty | `stages/S-A-honesty/STAGE.md` | done in the cloud |
| S-B memory safety | `stages/S-B-memory-safety/STAGE.md` | done in the cloud; Windows DLL rebuild pending (local) |
| S-C ring buffer and lifetime | `stages/S-C-ring-and-lifetime/STAGE.md` | done in the cloud; TLC run pending (local) |
| S-D engine and Level Zero | `stages/S-D-engine-and-level-zero/STAGE.md` | done against a fake loader; real-driver run pending (local) |
| S-E benchmarks | `stages/S-E-benchmarks/STAGE.md` | statistics, gates, schema, harnesses done; no result files yet (local) |
| S-F docs, version, CI | `stages/S-F-docs-and-release-prep/STAGE.md` | done; release not done |
| S-G remaining items | `stages/S-G-remaining-items/STAGE.md` | done in the cloud; needs hardware to run |
| PERF performance programme | plan section 23 (v9.8), DL-061..DL-096 | plan v9.8; **partly implemented, see 'Code since the plan' below**; v9.0 and v9.3 **simplified** the design and v9.1, v9.2, v9.4, v9.5, v9.6, v9.7 and v9.8 were fix-only revisions after four independent review rounds (round 10 scored 9, 9, 9, 8 with two design-level defects, both resolved in v9.7; the round-11 final checks of v9.7 scored G1 9 and G4 8 with one more design-level defect, the adoption rule, resolved in v9.8 as the procedure AD-1..AD-6 with `decide_adoption` and verified by enumeration (DL-096); resolution logs 23.9.1 to 23.9.12; gate re-review of v9.8 pending); v9.3 keeps only mechanisms with PROVEN-impact evidence (DL-088): design contract CC-1..CC-4 (23.5.0): one serial inference worker (a daemon thread, FIFO), **a request is one job and no route holds an engine object**, engine-free blocking routes run through `to_thread`, a minimal `GET /health` (`ok` or `wedged`, `busy`, `busy_for_s`, open without the API key, detects only a join expiry), route error mapping by `LoadPhaseError` tagging (DL-089; whole-call routes and `DELETE /api/delete` get explicit clauses, DL-092), a bounded stop (`timeout_graceful_shutdown`, DL-092; its real bound and client-visible effects, and jobs submitted as `(run, fail)` pairs so a refused queued stream answers 503, DL-093; the worker's `_admit` lock and its stop-versus-start ordering, DL-094) and a timing contract; stall limits, `/ready`, exit codes and earlier stop (DF-10), on-disk atomicity (DF-11) and process-global device health (DF-12) are deferred with their gates and corrected designs; ten active packages in one build order (plan 23.5.1): 02g (the first commit), WP-01 (honesty, not a performance lever), WP-03 (event-loop stall, token loss, leaked generation, telemetry crosstalk, `GET /health`, bounded stop), WP-12a, WP-02 (measurement support, items 02a-02f), WP-17 (measurement programme for decode and first-request levers, with `scripts/bench_arms.py`), then WP-05, WP-07 (a classifier at four fallback handlers) and WP-06, WP-14, WP-15; everything else is deferred with exact gates (plan 23.5.3, DF-01..DF-12); the pre-merge block of plan 23.4.0 (N-02, N-01 part 1, N-04 on GPU, N-12, N-13) must run before WP-03 and WP-12a merge; **the ordered minimal run list for the one Windows laptop is plan 23.4.0** (after that block, order M-09, M-01, M-17, M-18, M-19, M-10, M-05, M-04; about 3.4 h of derived machine time before confirmations (3.9 h if the M-01 `--seed 1` repeat is needed; step 4 counted, 3.3 h and 3.8 h without it) and about 5.9 h with one winner per device (6.4 h with the repeat), every sweep decided by the `bench_arms.py --evaluate SPEC` calls written out in 23.4.0 (DL-094) and every adoption by the cross-tier and cross-length rule of 23.4.0 (DL-095), which needs an A-B-B-A soak bracket run with 20 s pauses, plus unmeasured loads and compiles; hardware tests need `ARC_MODEL_DIR_QWEN15B`; M-28 is not a step; risky runs M-07 hard and M-25 are optional and last); every `python scratch/run_live_*` command needs `--keep`; open questions in 23.8 carry provisional defaults the maintainer may override |

Version is 0.2.0 in the tree but nothing is tagged or published; tagging, merging and publishing need the maintainer's explicit approval.

## Code since the plan (2026-10-30), all pushed and each with a red-first test

| Commit | What it did | Plan item |
|:--|:--|:--|
| `c3b69cb` | the benchmark runners keep the model by default (`--delete-after` opts in, `--keep` stays as a no-op), the generation-config builder fails loudly with `ConfigurationError`, token usage is measured or omitted (OpenAI, embeddings, Ollama `prompt_eval_count`) | WP-01 subset |
| `2185129` | absolute, device-keyed compile cache for GPU, NPU and CPU; `ARC_CACHE_DIR`; opt-in `ARC_WARMUP_ON_LOAD` (logs `warmup_on_load=on` at WARNING) | WP-12a core |
| `4cf5913` | Anthropic Messages API: `POST /v1/messages` (blocking and SSE), `count_tokens`, `HEAD/GET /api/hello`, `x-api-key` or Bearer auth; guide in `docs/claude-code.md` | new, not in the plan |
| `b260757` | context window from `ARC_CONTEXT_WINDOW`, else the model's `config.json` `max_position_embeddings`, else 4096 | new, not in the plan |
| `d397869`, `f6d8bf0` | native tests correct on Windows (fake loader counted naps instead of time); Sysman reports why the Level Zero loader failed to load | test and Sysman fixes |
| `ebd5b6c`, `1d0eb64` | the KV gate records a runtime rejection as a result; measured: the Arc GPU rejects `KV_CACHE_PRECISION=u8` with default settings (`docs/benchmarks/quality/kv_u8_qwen-2.5-1.5b.json`) | M-15 and H-D |
| `283064c`, `9d685a2` | real `GET /health`; clean `ARC_CONTEXT_WINDOW` error in `serve`; `VisionEngine` and `EmbeddingEngine` logging fixed (they hid the real load error), guarded by `tests/test_logging_call_contract.py` | docs and logging |
| `0cc0d6d` | security: Host validation (DNS rebinding), browser CSRF guards (Origin, Content-Type, Sec-Fetch-Site), `/api/pull` path traversal, no filesystem paths in error bodies, tool-parser recursion, exact open paths, bounded `X-Request-ID`; new env `ARC_ALLOWED_HOSTS` | security review S1 |
| `28101d6` | `fix(tests)`: add `ids=` to `@pytest.mark.parametrize` in `test_context_window` to avoid Windows 32,767-char env-var limit | fix |
| `e2730ce` | `fix(scripts,hub)`: resolve 4 pre-existing test failures on Windows (UTF-8 encoding, `.as_posix()` paths, TYPE_CHECKING guard, resolve_model_dir call) | fix |
| `2811ca8` | `fix(tests)`: rename 6 WP-prefixed/suffixed test files to domain-based names | fix |
| `45e163b` | `docs(delivery)`: sync text docs after WP-14, WP-15 and bug fixes | docs |
| `bd5377e` | `fix(transpiler)`: correct IR XML offset tracking and remove legacy `bin_file` element (#47); per-tensor bin offset/size in `transpile_stream`; `_GGML_TO_OV_ELEMENT_TYPE` mapping | transpiler |
| `090e4ab` | `feat(benchmarks)`: publish qwen-2.5-1.5b GPU tok/s (40.44) and deepseek-r1-1.5b quick benchmark (31.88 tok/s); glob fix in validate_bench_json.py; TestQuickBenchSchema 13 tests (#49) | benchmarks |

The plan's WP-03 (serial worker, `to_thread`, stream bridge, bounded stop), WP-02, WP-17, WP-05, WP-06, WP-07, WP-14 and WP-15 are **not implemented**. After the security commit the full non-hardware suite exits 0 (2058 passed, 8 skipped, 24 deselected in the agent's run).

## Measured on the maintainer's machine (Core Ultra 5 125H, Arc iGPU, NPU)

- Hardware tests (`pytest -m hardware`, `ARC_TEST_MODEL_DIR=models\qwen-2.5-1.5b`): 21 passed, 1 skipped (NOT RUN), 1 failed before `ebd5b6c` (the u8 gate, now reported as NOT RUN with the reason).
- `scripts/live/run_live_sequential_model_benchmarks.py --model qwen-2.5-1.5b --runs 30 --warmups 3 --max-warmups 5 --interleave --cooldown-s 20 --seed 0` wrote `llm_qwen-2.5-1.5b_20261030T070037Z.v1.json` (315 samples). Derived in the plan: GPU decode medians 46.24 / 41.39 / 36.33 tok/s with CV 17.6 / 16.0 / 12.3 %, CPU 18.20 / 13.32 / 13.10, NPU 15.02 / 14.68 / 13.52. No claim gate was evaluated.
- `scripts/live/run_live_image_benchmarks.py --model stable-diffusion-v1-5 --tiers low --runs 3 --warmups 1 --no-cpu-baseline`: 7 samples, none failed, about 10.6 to 12.0 s per image (the earlier `CL_OUT_OF_RESOURCES` did not occur on the low tier). Medium and hard tiers were not run; hard is risky (GPU reset or out-of-memory).
- `bench_regression.py --baseline 76b0f26` refused a verdict on both gates (CV above 10 %). Baseline `c7312e0` cannot run on this GPU because it defaults to u8.
- The two Windows Sysman tests pass after linking the test fake statically; the two ASan/UBSan tests skip because mingw has no `libasan`.

## Handoff for the next (CLI) session on the maintainer's hardware

Start here: `git pull origin claude/nice-volta-bs7mnf`, then the commands in "Commands that must pass before a push". Next, in this order:

1. **Try Claude Code against the runner** (`docs/claude-code.md`; the biggest unknown): `ARC_CONTEXT_WINDOW=32768`, `arc-runner serve`, then `ANTHROPIC_BASE_URL=http://127.0.0.1:11434`, `ANTHROPIC_AUTH_TOKEN=local`, `ANTHROPIC_MODEL=<name from /v1/models>`. UNVERIFIED so far: Claude Code's behaviour (empty `usage`, a 404 from `count_tokens`, first-run login), tool-call quality of small models, TTFT with its large system prompt, memory at a large window on 15 GB shared memory. Send back the server log and the first error.
2. **Plan pre-merge block and run list** (plan 23.4.0) once WP-03, WP-12a and WP-02 are built; WP-12a's cache effect on first-inference cost (CPU 8.86 to 13.87 s, NPU 0.25 to 2.65 s, GPU 0.06 to 0.20 s in the committed LLM file) is a hypothesis until N-04 runs.
3. **Re-run regression** with `--baseline 76b0f26`, AC power, nothing else running, after cooling down; a CV above 10 % again would be a finding.
4. Implement the plan's WP-03 first (it fixes the proven event-loop stall: a 52 ms probe took 2077 ms behind one blocking `/api/generate`, and 67 of 300 stream tokens were lost when the loop stalled for 2 s; both measured on a Linux VM), then WP-02 and the rest in the order of plan 23.5.1.

Decisions left to the maintainer (not made by any session): `--host 0.0.0.0` without `ARC_API_KEY` (only a WARNING exists); a queue cap and cancel on the blocking path (60 abandoned `max_tokens=32768` requests all ran and starved a real one); arbitrary Hugging Face pulls and disk fill (M2); the engine cache keyed by the raw model string (M3); body-size and tool-count caps (M5); CORS allowing any local port (M6); chat-template delimiter injection (M7); `/api/ollama/local` and `/api/ollama/inspect` return filesystem paths in successful responses; one adoption per CPU/NPU device in plan 23.4.0 (AD-5; the reviewer wanted a bracketed second winner); license file; merge, tag and release.

Not verified anywhere: the whole plan section 23 v9.8 was last independently scored at v9.7 (G1 9, G4 8); the v9.8 adoption procedure was checked only by enumeration.

## What only the maintainer can do (real machine)

1. (Done on 2026-10-30, commit by the maintainer) Rebuild the Windows DLL and commit it with its sidecar: `python src/arc_runner/native/build_native.py`, then `pytest -m "not hardware"` and `pytest -m hardware`; commit `libarc_native_sys.dll` and `libarc_native_sys.dll.build.json`.
2. `python scripts/probe_hardware.py --out probe_new.json` (the option is delivered by plan WP-02 item 02f; until then `cmd /c "python scripts\probe_hardware.py > probe_new.json"`; never use `>` in Windows PowerShell 5.1, which writes UTF-16 and would overwrite the committed `probe.json`), review the diff against `probe.json`, then replace it and commit.
3. Run the benchmark matrix with at least 3 warmups and 10 timed runs per system, write schema-v1 files to `docs/benchmarks/results/`, run `python scripts/render_bench_docs.py`.
4. `python scripts/bench_regression.py --baseline 76b0f26 --workload llm --model-dir models\\qwen-2.5-1.5b --device GPU --runs 30 --warmup 3` (not `c7312e0`: it defaults to u8, which this GPU rejects).
5. Run TLC on the ring model: `java -cp tla2tools.jar tlc2.TLC -workers 4 -config docs/formal/RingSlots.cfg docs/formal/RingSlots.tla`.
6. Decide on merge, tag and release.

## Pending Items Tracker

Priority-ordered list of everything that must be done before this project can be considered properly tested or publishable. Update the Status column as items complete.

| Pri | ID | Item | Why it matters | Status |
|:--:|:--|:--|:--|:--|
| 1 | PT-01 | **Implement WP-03** — serial inference worker, `to_thread`, stream bridge, bounded stop | Event-loop stall is **proven**: a 52 ms probe took 2077 ms behind one blocking call; 67/300 stream tokens were lost when the loop stalled for 2 s. No throughput number is trustworthy without this fix. | ✅ done (`stages/PERF-WP03/STAGE.md`) |
| 2 | PT-02 | **Run pre-merge hardware block** (N-02, N-01 part 1, N-04 on GPU, N-12, N-13) | Must pass before WP-03 and WP-12a can merge — per plan 23.4.0 | ⬜ not started |
| 3 | PT-03 | **Re-run regression gate** (`--baseline 76b0f26`, AC power, nothing else running) | Gate refused a verdict because CV > 10 %. A clean run is needed for a valid pass/fail. | ⬜ refused verdict |
| 4 | PT-04 | **Test Claude Code against the runner** (`docs/claude-code.md` flow) | Biggest unknown: empty `usage`, `count_tokens` 404, TTFT with large system prompt, memory at 32768 window on 15 GB shared memory | ⬜ never run |
| 5 | PT-05 | **Resolve Qwen-2.5-1.5B number inconsistency** | Three result files give GPU/hard medians of 40.1, 50.3, and 36.3 tok/s. Published 40.44 is a mean that matches none of them. A single canonical number with a clear source is needed. | ⬜ open |
| 6 | PT-06 | **Strengthen DeepSeek-R1-1.5B quick benchmark** (n=5 → n≥10) | 31.88 tok/s published from only 5 runs — honesty rule says this is weak evidence before a public claim | ⬜ n=5 only |
| 7 | PT-07 | **Convert multi-domain scripts to schema-v1; fill missing tiers** | Image: only low tier (n=3) done; medium, hard, and video missing entirely. Embeddings and VLM scripts still write legacy JSON. | ⬜ partial |
| 8 | PT-08 | **Run TLC formal model on ring buffer** | `java -cp tla2tools.jar tlc2.TLC -workers 4 -config docs/formal/RingSlots.cfg docs/formal/RingSlots.tla` — ring-buffer correctness has never been formally verified | ⬜ pending Java/tools |
| 9 | PT-09 | **Implement u8 KV quality gate** (KL divergence check) | GPU rejects u8 at runtime (measured, committed in `ebd5b6c`). When a future device does accept it, there is no quality check to catch silent accuracy loss. | ⬜ not implemented |

## Open technical items

All need a real machine or model weights: run `scratch/run_live_*_benchmarks.py` (LLM, embeddings, VLM, audio, image, video) and `scripts/bench_kv_quality.py`; check Sysman power/frequency on real drivers; give the USM-staged buffers a consumer; push to a pull request so the three CI jobs run. Independent test authorship is still open (tests were written by the implementing sessions, checked by mutation).

## Commands that must pass before a push

```bash
python -m pytest -m "not hardware" -q
python scripts/check_docs_sync.py
python scripts/check_delivery_docs.py
python scripts/validate_bench_json.py
```

## Revision history
| Version | Date | Author | What changed | Why | Commit |
|:--|:--|:--|:--|:--|:--|
| 1.0.0 | 2026-10-29 | main session | first version | session entry point | 93868c6 |
| 1.1.0 | 2026-10-29 | main session | S-G added, open items updated | remaining technical items closed in the cloud | 8605588 |
| 1.2.0 | 2026-10-29 | main session | PERF row, plan sections 17-23 | performance bottleneck programme added | d6043f3 |
| 1.3.0 | 2026-10-29 | main session | PERF row: plan v8.4, DL-061..DL-070, new first packages and gates | reviews G1-G4 resolved | 58ff19e |
| 1.4.0 | 2026-10-29 | main session | PERF row: plan v8.5, WP-02 split, round-2 resolution; probe command no longer redirects with `>` | round-2 reviews G1-G4 resolved | d0744e3 |
| 1.5.0 | 2026-10-29 | main session | PERF row: plan v9.0 (simplified), DL-071..DL-079, minimal run list in plan 23.4.0; probe option now WP-02 item 02f | round-3 reviews G1-G4 resolved by simplification | ae428e4 |
| 1.6.0 | 2026-10-29 | main session | PERF row: plan v9.1 (fix only), DL-080..DL-084, one request = one job, stall detection, run list reordered (3.6-4.6 h), WP-12a after WP-03 | round-4 reviews G1-G4 resolved | 3aa9f72 |
| 1.7.0 | 2026-10-29 | main session | PERF row: plan v9.2 (fix only), DL-085..DL-087, route error mapping, timing contract, `/health` and `/ready`, process-global device health, run list about 5.4 h with one winner (A-B-A bracket) | round-5 reviews G1-G4 resolved | f4db269 |
| 1.8.0 | 2026-10-29 | main session | PERF row: plan v9.3 (simplify and fix), DL-088..DL-091, deferred stall, exit, on-disk and device-health mechanisms (DF-10..DF-12), error mapping by phase tagging, run list about 3.3 h and 5.7 h with one winner (A-B-B-A bracket) | round-6 reviews G1-G4 resolved | 3d95ee0 |
| 1.9.0 | 2026-10-29 | main session | PERF row: plan v9.4 (fix only), DL-092, whole-call route mapping, bounded stop, one build order, run order M-09 first with A/A for M-18 and TTFT-800, N-04 verdict, hardware-test model location, totals 3.3 h (3.8 h) and 5.7 h (6.25 h) | round-7 reviews G1-G4 resolved | 8cdf045 |
| 1.10.0 | 2026-10-29 | main session | PERF row: plan v9.5 (fix only), DL-093, refused queued streams, the stop limit as run, a pre-merge block before the renumbered run list M-09, M-01, M-17, M-18, M-19, M-10, M-05, M-04, N-04 first-request TTFT, `--evaluate` file lists | round-8 reviews G1-G4 resolved | a312ee1 |
| 1.11.0 | 2026-10-30 | main session | PERF row: plan v9.6 (fix only), DL-094, worker stop-versus-start ordering, `engine_key` and the tests it breaks, join constants in `core/constants.py`, `--evaluate SPEC`, N-02 numbers, the M-09 tier, N-04 per device, totals 3.4 h and 5.9 h with `m18_a` | round-9 reviews G1-G4 resolved | 1a4ccfe |
| 1.12.0 | 2026-10-30 | main session | PERF row: plan v9.7 (fix only), DL-095, the adoption rule across tiers and lengths (medium tier decides a GPU decode arm, both lengths decide an NPU arm, NPU decode no-harm cell), the M-09 bytes interval with the tie-embedding premise UNVERIFIED, `unload_path` and the hub delete call, `--evaluate` cell rule with confirmation calls and K, M-07 with `--out`, the bounded stop as run | round-10 reviews G1-G4 resolved | 2abe58f |
| 1.13.0 | 2026-10-30 | main session | PERF row: plan v9.8 (fix only), DL-096, the adoption procedure AD-1..AD-6 (one adoption per device and key, a second GPU winner bracketed against the first, CPU and NPU one per device, one 30-round repeat), the code baseline 1a4ccfe versus c3b69cb..1d0eb64 with done items marked, the measured u8 KV rejection (`m17_e` blocked), the owner's new LLM and SD-1.5 result files | round-11 final checks G1 and G4 resolved | 35b2dc3 |
| 1.14.0 | 2026-10-30 | main session | added 'Code since the plan', 'Measured on the maintainer's machine' and 'Handoff for the next (CLI) session'; PERF row says partly implemented; maintainer list updated | the maintainer continues in the CLI on real hardware | next revision |
| 1.15.0 | 2026-10-31 | CLI session | Add commits 28101d6 + e2730ce; docs sync in progress | track Windows fix commits | 28101d6, e2730ce |
| 1.17.0 | 2026-10-31 | CLI session | Add Pending Items Tracker (PT-01..PT-09): benchmark inconsistencies, missing hardware tests, unverified gates, WP-03 not implemented | surfaced during session review so future sessions can track without re-deriving | — |
| 1.18.0 | 2026-10-31 | CLI session | Mark PT-01 (WP-03) done; link to stages/PERF-WP03/STAGE.md | WP-03 serial inference worker delivered | pending |
| 1.19.0 | 2026-10-31 | CLI session | Mark WP-04 done; link to stages/PERF-WP04/STAGE.md | WP-04 continuous batching scheduler delivered | pending |
| 1.20.0 | 2026-10-31 | CLI session | Mark WP-06 done; link to stages/PERF-WP06/STAGE.md | WP-06 pybind11 native binding ABI v4 delivered | pending |
| 1.21.0 | 2026-10-31 | CLI session | Mark WP-05 done; link to stages/PERF-WP05/STAGE.md | WP-05 speculative decode engine delivered | pending |
| 1.22.0 | 2026-10-31 | CLI session | Mark WP-07 done; link to stages/PERF-WP07/STAGE.md | WP-07 thermal monitor and throttle policy delivered | pending |
| 1.23.0 | 2026-10-31 | CLI session | Mark WP-CONC & WP-PERF done; link to stages/PERF-WP08/STAGE.md | CCC-1..CCC-10 & PCC-1..PCC-8 concurrency correctness & perf optimization verified | pending |
| 1.24.0 | 2026-11-07 | technical-writer-agent | Add release 0.2.7 section; link to stages/NPU-0.2.7/STAGE.md | release 0.2.7 documentation | pending |
| 1.25.0 | 2026-12-02 | CLI session | Session 2026-12-02 section: four environment defects (DriverStore ze_loader shadowing, dropped loader handle, logs on stdout, OpenVINO wheel skew), perf-gate and stale-test fixes, `arc-runner doctor`, community files, honest README benchmark table, generated test matrix; suite 2719 passed / 4 skipped | record the fixes and the re-measured counts | pending |
| 1.26.0 | 2026-12-02 | CLI session | Session 2026-12-02 part 2: repository restructure (scratch dissolved, package merges, generated output ignored) | keep git limited to useful files and give each directory one meaning | pending |
| 1.27.0 | 2026-12-03 | CLI session | Session 2026-12-03: issue #94 (doctor runtime-vs-dist-info WARN, compact `tts --json` metadata, F841 sweep, `rng_seed` wired to `CppStdGenerator`), Kokoro GPU timing diagnostic | record the fixes, the measured doctor/TTS values and the GPU-versus-CPU Kokoro finding | pending |
| 1.28.0 | 2026-12-14 | CLI session | Session 2026-12-14: issue #95 landed the studio shell refactor (shell/chrome CSS + JS split, derived type and contrast scale in `scripts/ui_math.py`, `devices/telemetry.py`, studio routes and orchestrator updates) and removed the duplicate `ui_router` import plus five unused imports | record the feature commit, its four new test modules and the browser verification | pending |
| 1.29.0 | 2026-12-15 | CLI session | Session 2026-12-15: issue #97 backend verification (GPU memory now measured in /api/devices, unique OpenAPI operation ids; live sweep of 45 operations, hostile GGUF/traversal probes, serial-worker FIFO) | record the two defects fixed and the backend evidence gathered | pending |
| 1.30.0 | 2026-12-15 | CLI session | Session 2026-12-15 part 2: issue #98 permanent API contract guards (auth, malformed bodies, path/traceback leaks) plus the api-contract-pipeline AC.5 gates (C_api=1.000) and two debt ratchets | turn the one-off backend sweep into a regression gate | pending |
| 1.31.0 | 2026-12-16 | CLI session | Session 2026-12-16: issue #99 model-agnostic chat rendering (each model's own template), local eval harness + 22 tests, measured speed/quality for llama-3.2-3b, phi-3.5-mini, qwen-2.5-coder-3b and qwen3-1.7b on Arc GPU, model store moved to D: | prove the framework works for more than one model family with numbers instead of claims | pending |
| 1.32.0 | 2026-12-16 | CLI session | Session 2026-12-16 part 2: issue #100 transcription 500 (missing language field) and empty transcripts (silence gate read only the first 512 samples); speech round trip now word_recall 1.0; embeddings measured; NPU embedding compile failure reported | turn README multimodal claims into measured results | pending |
| 1.33.0 | 2026-12-16 | CLI session | Session 2026-12-16 part 3: issue #101 /api/generate now templates (raw:true escapes it), harness gained --route and real device routing, NPU and 4B measured (qwen3-4b 5/5 at 21.63 tok/s; NPU-certified 0.6B 14.87 tok/s 4/5) | prove the completion path and the NPU with numbers | pending |
| 1.34.0 | 2026-12-16 | CLI session | Session 2026-12-16 part 4: text-to-image measured (LCM DreamShaper, 512x512, 3.97 s pipeline, 40,426 unique colours); semantic quality unverified because the vision check returned 403 | close the last measurable README feature with a result file | pending |
| 1.35.0 | 2026-12-15 | CLI session | Claude Code session entry, measured request sizes | tools never reached the model; SSE tool calls fixed | pending |
| 1.36.0 | 2026-12-17 | CLI session | Session 2026-12-17: video generation measured on the Arc iGPU, per-component video devices wired, video model fallback, compile cache helper shared; MEDIA_RUNS and HANDOFF corrected | close the open video task with measured numbers and fix the ignored device config | pending |
| 1.37.0 | 2026-12-17 | CLI session | Session 2026-12-17 part 2: video quality measured with a local VLM inspection script, card defaults and 8n+1 frame options, route engine reuse | the first clips were mush; make the pane produce a usable clip | pending |
| 1.38.0 | 2026-12-17 | CLI session | Session 2026-12-17 part 3: ARC_THINKING governs plain chat (34-36x wall-time cut on qwen3), compile and pip caches moved to D | thinking blocks burned the answer budget on plain chat | pending |
| 1.39.0 | 2026-12-17 | CLI session | Session 2026-12-17 part 3 revision history row added | delivery checks require a row per version | pending |
| 1.40.0 | 2026-12-17 | CLI session | Session 2026-12-17 part 4: Claude Code end-to-end verified on qwen3-4b, Anthropic no-tool path templated | Claude Code against the runner was the biggest unknown | pending |
| 1.41.0 | 2026-12-17 | CLI session | Session 2026-12-17 part 5: measured token log on the Anthropic route, multi-turn tools verified | token counts were invisible at the boundary | pending |
| 1.42.0 | 2026-12-17 | CLI session | Session 2026-12-17 part 6: library-agent bridge, effort matrix, multi-agent quality verdict | global library agents had no local path | pending |
| 1.43.0 | 2026-12-18 | CLI session | Session 2026-12-18 part 7: ARC_DRAFT_MODEL wired, speculative pair measured 0/5, model matrix completed | heterogeneous speedup was unreachable from any route | pending |
| 1.44.0 | 2026-12-18 | CLI session | Session 2026-12-18 part 8: speculative corruption root-caused (state leak + factory fall-through), ARC_SPEC_MODE wired | the draft models were never at fault | pending |
| 1.45.0 | 2026-12-18 | CLI session | Session 2026-12-18 part 9: agentic tool-call harness, first battery 6/6 | tool-call quality had no measurement | pending |
| 1.46.0 | 2026-12-18 | CLI session | Session 2026-12-18 part 10: GenAI greedy EOS-trim fix, speculative 5/5 restored | the defect was in the GenAI build, not the runner | pending |
| 1.47.0 | 2026-12-18 | CLI session | Session 2026-12-18 part 11: speculative speed matrix - plain GPU wins, NPU draft slower than target | speed claims needed numbers, not hopes | pending |
| 1.48.0 | 2026-12-18 | CLI session | Session 2026-12-18 part 12: two GenAI property fixes, CB speculative reached, NPU draft wall measured | crash repro narrowed to the NPU draft compile | pending |
| 1.49.0 | 2026-12-18 | CLI session | Session 2026-12-18 part 13: NPU audit closed, CB spec metrics sentinel fixed upstream, telemetry TTFT guard | calc_mean_and_std returns -1 for empty vectors | pending |
| 1.50.0 | 2026-12-18 | CLI session | Session 2026-12-18 part 14: ov_change_harness shipped, baseline recorded, self-check within noise | route path bug and noise threshold tuned from measurements | pending |
| 1.51.0 | 2026-12-18 | CLI session | Session 2026-12-18 part 15: NPU power telemetry ruled unavailable on this driver; gamma sweep inconclusive | NOT_READY persists during active inference | pending |
| 1.52.0 | 2026-12-20 | CLI session | Session 2026-12-20 part 16: speed audit, disk root cause (D: USB HDD 31 MB/s), hot models moved to C: NVMe, GAP-01 verified fused at runtime, baseline recorded | measurements only, no src change | pending |
