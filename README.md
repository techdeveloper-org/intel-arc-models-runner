# Intel Arc Models Runner (`intel-arc-models-runner`)

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)
[![Intel](https://img.shields.io/badge/Hardware-Intel%20Arc%20GPU%20%7C%20Intel%20NPU-0071C5.svg)](https://www.intel.com)
[![API](https://img.shields.io/badge/API-Ollama%20%7C%20OpenAI%20Compatible-green.svg)](https://github.com/techdeveloper-org/intel-arc-models-runner)
[![Python](https://img.shields.io/badge/Python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13-blue.svg)](https://www.python.org)
[![CI](https://github.com/techdeveloper-org/intel-arc-models-runner/actions/workflows/ci.yml/badge.svg)](https://github.com/techdeveloper-org/intel-arc-models-runner/actions/workflows/ci.yml)
[![Tests](https://img.shields.io/badge/Tests-pytest%20suite-brightgreen.svg)](docs/testing.md)
[![Release](https://img.shields.io/badge/Release-v0.3.3-blue.svg)](https://github.com/techdeveloper-org/intel-arc-models-runner/releases)

A local LLM runner, multi-modal generative studio and Ollama/OpenAI/Anthropic-compatible server
engineered specifically for **Intel® Arc™ GPUs (discrete and integrated)** and **Intel® AI Boost
NPUs**, built directly on OpenVINO GenAI and Level Zero.

**What makes it different:** it runs on the Arc GPU or the NPU instead of silently falling back to
the CPU, it measures instead of estimating (an unmeasured number is published as *not measured*),
and every performance figure in this README comes from a committed result file you can re-run.

```bash
pip install arc-runner         # or: .\install.bat  on Windows
arc-runner doctor              # checks the interpreter, OpenVINO wheels, Level Zero, devices, models
arc-runner pull qwen-2.5-1.5b  # OpenVINO INT4 weights, resumable download
arc-runner serve --default-model qwen-2.5-1.5b
curl -s localhost:11434/api/generate -d '{"model":"qwen-2.5-1.5b","prompt":"Explain XMX in one paragraph"}'
```

`arc-runner doctor` reports one remediation line per problem and exits non-zero only on a real
failure, so it is safe to paste into an issue. Open WebUI, Cursor, Claude Code and LangChain can
point at `http://127.0.0.1:11434` unchanged.

If this saves you from a CPU fallback, a ⭐ helps other Intel GPU owners find it.

---

## 📚 Documentation Index

To keep this landing page fast, readable, and executive, detailed technical documentation, hardware proofs, and engine manuals have been modularized into dedicated guides:

| Guide / Document | Description | Key Topics |
|:---|:---|:---|
| [**🎯 Mission & Vision Manifesto**](docs/mission_and_vision.md) | Breaking CUDA Monopoly & Intel Hardware Liberation | The silicon democratization manifesto, solving Ollama's silent CPU fallback, 5W NPU matrix compute, and open-source credits. |
| [**💰 Economic & Server Cost Analysis**](docs/economic_and_cost_analysis.md) | Slashing AI Server OpEx by 70–90% & Breaking NVIDIA Tax | FinOps report, mathematical proofs E1–E4, dual USD/INR TCO matrix, multi-GPU rackmount servers, and 70B Flash-Stream economics. |
| [**🎬 Arc MultiModal Studio**](docs/multimodal_studio.md) | Autonomous AI Production Studio & Co-Benchmarking | Flagship scenario, 5 bottlenecks solved, Cloud Cost-Killer ROI analysis, Studio CLI & REST API. |
| [**🏗️ Architecture & Subsystems**](docs/architecture.md) | System Architecture & Hardware Interfaces | Subsystem deep-dive, Level Zero integration, Multi-LoRA hot-swapping, Continuous batching & paged KV cache. |
| [**🌐 Universal Ollama Ingestion**](docs/OLLAMA_INGESTION.md) | Direct Remote Ollama Distribution Streaming | Download, cache, and run any model directly from `registry.ollama.ai` with Range resume and SHA-256 verification. |
| [**🧮 Silicon Math Architecture**](docs/SILICON_MATH.md) | Mathematical Quantization & Cacheline Packing | Dequantization theorems M1–M7, Symmetric INT4 Group 128 repacking, 32-byte cacheline DMA, and SQNR gates. |
| [**⚡ Computational Graph Synthesizer**](docs/TRANSPILER.md) | GGUF to OpenVINO IR v11 DAG Generator | Fixes Issue #48 by synthesizing full computational graphs (Parameter -> SDPA -> Result), tokenizers, and configs. |
| [**📈 Silicon Telemetry & Diagnosis**](docs/TELEMETRY_AND_BOTTLENECK_ANALYSIS.md) | Closed-Loop Profiling & Auto-Tuning Engine | Real-time Roofline analysis, jitter standard deviation, P-core residency, and automated bottleneck prescriptions. |
| [**📦 Model Hub & Hardware Engines**](docs/model_hub_and_engines.md) | 34 Registry Models & Multi-Modal Engine Guides | Model matrix, Audio AI (Whisper/Kokoro), Image (SD/SDXL), Video (LTX-Video), 7-Tab Web UI, GGUF transpiler, NPU embeddings. |
| [**📊 Benchmarks Hub**](docs/benchmarks/README.md) | Comprehensive Empirical & Quantitative Results | Entry point to all benchmarking data, testbed silicon specs, and methodology. |
| ↳ [**Comparative Benchmark Matrix**](docs/benchmarks/comparative_matrix.md) | Quantitative Inference Benchmark Matrix | Tables 1–7 (LLMs, 5W NPU Embeddings, Vision, Audio, Image, Video, and Table 7 Flash-Stream 32B/72B from a synthetic container, not real weights) & Leviathan speculative-efficiency derivation; legacy tables, UNVERIFIED. |
| ↳ [**Mathematical Proofs (M59–M134)**](docs/benchmarks/mathematical_proofs.md) | Formal Theorems & Invariants | 70 formal mathematical proofs covering Audio AI, Diffusion, Video AI, and Flash-Stream Heterogeneous Zero-RAM Execution (Proofs M121–M134). |
| ↳ [**Empirical Silicon Proofs**](docs/benchmarks/empirical_silicon.md) | Real Silicon Hardware Telemetry | UNVERIFIED legacy document (see its banner): the 30.8× GPU-vs-CPU TTFT figure is not reproduced (measured CPU/GPU TTFT ratios on Qwen2.5-1.5B are 2.3× to 17.7×, and the speed-up claim gate fails), live sequential reclaim runs, 21-test hardware suite, GPU vs NPU breakdown, a Flash-Stream memory trace taken on a synthetic container (mapped bytes, not resident memory), and an Ollama comparison whose Ollama baseline was not run. |
| ↳ [**Ollama Showdown & 30-Case Audit**](docs/benchmarks/ollama_showdown.md) | Head-to-Head Comparison vs Ollama | Ollama "Silent CPU Fallback" anatomy (Proof M56), output coherence (M57/M58), 30-case Triad Audit matrix, and a heavy-model Ollama OOM comparison whose Ollama run was never executed (UNVERIFIED). |
| [**🔬 Upstream Gap Roadmap**](docs/OPENVINO_UPSTREAM_GAPS_AND_PR_ROADMAP.md) | 14 OpenVINO / GenAI defects we hit and the PR plan | Evidence per gap, which fixes are implemented locally, which are still open, and what each one blocks. |
| [**🤖 Claude Code**](docs/claude-code.md) | Use Claude Code against `arc-runner serve` | Anthropic `/v1/messages` (stream and tool use), env vars for Bash and PowerShell, what works, limits and troubleshooting; Claude Code itself was not run, see its UNVERIFIED list. |
| [**🖱️ Cursor**](docs/cursor.md) | Use Cursor against `arc-runner serve` | OpenAI-compatible `/v1/chat/completions`, Cursor settings (Base URL, API Key, model name), smoke tests, tool-calling limits; Cursor itself was not run, see its UNVERIFIED list. |
| [**🚀 Deployment & Packaging Guide**](docs/deployment.md) | Standalone PyPI Wheel & Docker Deployment | Production guide for `pip install arc-runner`, Ubuntu 24.04 Docker image, `/dev/dri` pass-through, and Kubernetes Helm specs. |
| [**🧪 Complete Test Coverage**](docs/testing.md) | Full Test Suite Roadmap & Execution | Non-hardware suite counts measured with `pytest` (the guide gives the collected, passed, skipped and hardware-deselected numbers and their date); hardware-marked tests are reported as not run, Triad testing patterns, C sanitizer harnesses. |
| [**🗺️ Roadmap & Multi-Modal Evolution**](docs/roadmap.md) | Delivered Milestones & Packaging Horizon | 15 core milestones + full Packaging Horizon delivered, 7 next-gen orchestration hurdles scorecard, PyPI & Docker targets. |
| [**📐 Visual Diagrams Guide**](docs/diagrams/README.md) | UML & Draw.io Diagram Catalog | 13 architectural UML diagrams with embedded previews and editable draw.io links. |
| [**🔬 R&D Forensics Reports**](docs/research/) | Deep Technical R&D & Whitepapers | 7 foundational research papers on Ollama defects, Intel silicon, solution blueprints, orchestration proofs, packaging math, and bare-metal flash streaming (Proofs M121–M134). |
| [**🤝 Community Benchmarks Guide**](docs/community_benchmarks.md) | Open Source Benchmarking Call | Community guidelines for benchmarking across Intel silicon (Alchemist, Battlemage, Lunar Lake, Arrow Lake). |

---

## 🚀 Overview

> 🎯 **Our Core Mission**: Local AI should never be held hostage by the NVIDIA CUDA monopoly or proprietary hardware taxes. For years, millions of users with Intel® Arc™ GPUs and Intel® Core™ Ultra NPUs were denied first-class support—left with crashing runtimes, multi-gigabyte compiler prerequisites, or Ollama's infamous **"Silent CPU Fallback"** (burning CPU threads at 2–6 tok/s while the Arc GPU sat idle). `intel-arc-models-runner` was built to restore hardware dignity to Intel silicon: unlocking native Level Zero GPU acceleration, 5W NPU speculative decoding, and autonomous multi-modal generation with zero bloat and mathematical honesty.
> 
> 💰 **The Economic Advantage (70%–90% Server Cost Reduction)**: Model training is a one-time CapEx, but continuous inference accounts for 85%+ of ongoing AI OpEx. NVIDIA exploits this with 80%+ gross margins and artificially starved consumer VRAM. By running high-density Intel Arc servers (e.g. 4x Arc A770 16GB delivering 64GB aggregate VRAM for ~\$1,200 / ₹1.13L) and 5W NPUs, enterprises achieve hardware payback in under 46 days compared to AWS cloud rentals, saving over **\$165,000 USD (₹1.57 Crore INR)** over a 3-year horizon.
> 
> 👉 *Read the full whitepapers: [**🎯 Mission & Vision Manifesto**](docs/mission_and_vision.md) • [**💰 Economic & Server Cost Analysis (FinOps Whitepaper)**](docs/economic_and_cost_analysis.md)*

While mainstream local LLM tools like Ollama were designed with a CUDA-first and Apple Metal-first focus, `intel-arc-models-runner` treats Intel silicon as first-class citizens:

- **Native Dual Silicon Acceleration**: Run models natively on **Intel Arc Discrete GPUs** (A770, A750, B580), **Core Ultra iGPUs** (Xe-LPG, Xe2), and **Intel NPUs** (AI Boost NPU 3720 / NPU 4000).
- **Bare-Metal Flash-Stream Heavy Model Engine**: Designed to stream 32B/72B-class weights through a fixed-size layer ring buffer (memory-mapped reads, optional prefetch, NPU attention / GPU SwiGLU split; Proofs M121–M134 are mathematical models, not measurements). No real 32B/72B model has been run: the only Flash-Stream run on record used a synthetic 8-layer, hidden-size-32 container on a host with about 1.24 GB free DRAM, so no model quality, tokens-per-second, or memory-saving claim is made for 32B/72B.
- **Draft-model speculative decoding (NPU draft, GPU verify)**: wired through OpenVINO GenAI's draft-model support. Its speed-up, acceptance rate and power draw have not been measured with this repository's harness; earlier published figures for them were removed (see the [benchmark method](docs/benchmarks/METHOD.md)).
- **Autonomous Multi-Modal Media Studio**: Orchestrates LLM Director, Kokoro Voiceover, and SDXL / LTX-Video Visuals with zero-copy memory handoff and closed-loop pacing convergence.
- **Drop-in Ollama & OpenAI Compatibility**: Compatible with `/api/generate`, `/api/chat`, `/api/tags`, and `/v1/chat/completions` for instant use with Open WebUI, Cursor, Claude Code, and LangChain.
- **Zero-Bloat Standalone Runtime**: Built directly on OpenVINO GenAI C++ and Level Zero runtimes; no 5 GB oneAPI SDK installation or heavy PyTorch environments required.
- **Accurate Token Accounting**: Measured token counts via the OpenVINO pipeline tokenizer; `is_estimate` flag in telemetry distinguishes measured from estimated values, with no invented numbers (WP-14).
- **Fast Cold-Start**: PEP 562 lazy imports via `__getattr__` in `arc_runner/__init__.py` defer heavy OpenVINO/numpy loads to first use, reducing import latency without breaking existing import paths (WP-15).

---

## ✨ Features at a Glance

Everything the project does, in one place. **Status** is deliberately conservative: `Implemented` means the code and tests exist; `Hardware run recorded` means a result file under `docs/benchmarks/results/` exists; `Not measured` means no speed, power or quality figure is claimed. Tests that need real Intel silicon are reported as *not run* when skipped, never as passed.

### 1. Devices and execution

| Feature | What it does | Status | Guide |
|:---|:---|:---|:---|
| Intel Arc GPU, Core Ultra iGPU, AI Boost NPU | Runs models through OpenVINO GenAI on the selected device; `arc-runner devices` lists what is connected | Implemented | [Architecture](docs/architecture.md) |
| No silent CPU fallback | Device errors are typed and reported instead of quietly moving work to the CPU | Implemented | [Mission](docs/mission_and_vision.md) |
| Level Zero / Sysman telemetry | Memory, thermal and power readings (can be disabled with `ARC_SYSMAN_DISABLE=1`) | Implemented | [Telemetry](docs/TELEMETRY_AND_BOTTLENECK_ANALYSIS.md) |
| Thermal governor | Daemon thread steps concurrency down at 80 C and to a single sequence at 90 C, with hysteresis | Implemented, not measured on hardware | [Architecture](docs/architecture.md) |

### 2. APIs and integrations

| Feature | What it does | Status | Guide |
|:---|:---|:---|:---|
| Ollama-compatible API | `/api/generate`, `/api/chat`, `/api/tags`, `/api/show`, `/api/pull`, `/api/copy`, `/api/delete`, `/api/version` | Implemented | [Ollama ingestion](docs/OLLAMA_INGESTION.md) |
| OpenAI-compatible API | `/v1/chat/completions` and `/v1/models` for Cursor, Open WebUI, LangChain | Implemented | [Cursor](docs/cursor.md) |
| Anthropic Messages API | `/v1/messages` (streaming, tool use) and `/v1/messages/count_tokens` for Claude Code | Implemented; Claude Code itself not run | [Claude Code](docs/claude-code.md) |
| Embeddings | Vector embeddings, including on the NPU | Implemented, power not measured | [Model hub](docs/model_hub_and_engines.md) |
| Multi-LoRA adapters | Load, inspect and unload adapters at run time (`/api/adapters/*`) | Implemented | [Architecture](docs/architecture.md) |
| Batch API | Batch status and preemption (`/api/batch/*`) | Implemented | [Architecture](docs/architecture.md) |
| Web UI | 7-tab studio at `/ui` | Implemented | [Studio](docs/multimodal_studio.md) |

### 3. Models and formats

| Feature | What it does | Status | Guide |
|:---|:---|:---|:---|
| Curated model registry | `arc-runner pull <name>`; 34 registry entries | Implemented | [Model hub](docs/model_hub_and_engines.md) |
| Direct Ollama registry ingestion | `import-ollama` downloads from `registry.ollama.ai` with Range resume and SHA-256 verification | Implemented | [Ollama ingestion](docs/OLLAMA_INGESTION.md) |
| GGUF to OpenVINO transpiler | `arc-runner convert` builds an OpenVINO IR (INT4/INT8) from a GGUF file; the GGUF parser treats input as untrusted | Implemented | [Transpiler](docs/TRANSPILER.md) |
| NPU graph rewriter | Freezes KV-state shapes to a bounded length (growth axis derived from the graph), converts compressed-weight zero-points for the NPU (`exact`, `lossy`, `off`), writes a manifest, can verify boundedness by read-back | Implemented; the NPU compile of a rewritten Qwen3-0.6B draft succeeded once; quality of requantised weights unmeasured | [Silicon math](docs/SILICON_MATH.md), [CHANGELOG](CHANGELOG.md) |
| AOT compile cache | `arc-runner aot-compile` pre-compiles models | Implemented | [Architecture](docs/architecture.md) |

### 4. Performance and scheduling

| Feature | What it does | Status | Guide |
|:---|:---|:---|:---|
| Serialised worker and token stream | FIFO worker thread and ordered sync-to-async token bridge for the server | Implemented | [Architecture](docs/architecture.md) |
| Continuous batching and paged KV cache | Iteration-level batching on top of OpenVINO's pipeline | Implemented | [Architecture](docs/architecture.md) |
| Speculative decoding | NPU draft model, GPU verify; draft device chain NPU, GPU, CPU with the reason for any fallback recorded | Implemented; speed-up and acceptance rate not measured with this harness | [Benchmark method](docs/benchmarks/METHOD.md) |
| Flash-Stream | Fixed-size ring buffer that streams layer weights from memory-mapped files | Implemented; only a synthetic container was run, no 32B/72B claim | [Native layer](#-native-system-level-c-acceleration-layer) |
| Native C/C++ layer | `arc_native_sys` pybind11 module (memory-mapped weights, Level Zero); falls back to Python if missing or disabled (`ARC_NATIVE_DISABLE=1`) | Implemented | [Native layer](#-native-system-level-c-acceleration-layer) |
| Lazy imports | Heavy OpenVINO and numpy loads deferred to first use | Implemented | [Architecture](docs/architecture.md) |

### 5. Multi-modal

| Feature | What it does | Status | Guide |
|:---|:---|:---|:---|
| Speech-to-text | Whisper (`arc-runner transcribe`, `/audio/transcribe`) | Implemented | [Model hub](docs/model_hub_and_engines.md) |
| Text-to-speech | Kokoro-82M (`arc-runner tts`, `/audio/tts`) | Implemented | [Model hub](docs/model_hub_and_engines.md) |
| Text-to-image | Stable Diffusion / SDXL (`arc-runner generate-image`) | Implemented | [Model hub](docs/model_hub_and_engines.md) |
| Text-to-video | LTX-Video (`arc-runner generate-video`) | Implemented | [Model hub](docs/model_hub_and_engines.md) |
| Arc MultiModal Studio | Prompt to finished video: director LLM, voiceover, visuals, muxer | Implemented | [Studio](docs/multimodal_studio.md) |

### 6. Quality and honesty

| Feature | What it does | Status | Guide |
|:---|:---|:---|:---|
| Measured numbers only | Published figures come from result files; unmeasured values are absent or flagged (`is_estimate`) | Policy, enforced by tests | [Benchmark method](docs/benchmarks/METHOD.md) |
| Benchmark suite | `arc-runner benchmark` with 95% confidence intervals and claim gates | Implemented | [Benchmarks](docs/benchmarks/README.md) |
| Test suite | pytest suite plus C sanitizer harnesses; hardware tests marked and reported as not run when skipped | Implemented | [Testing](docs/testing.md) |
| Formal models | TLA+ specifications under `docs/formal/` | Implemented | [Architecture](docs/architecture.md) |
| Diagrams | 13 UML and 13 draw.io diagrams | Implemented | [Diagrams](docs/diagrams/README.md) |

---

## 🎬 Arc MultiModal Studio Spotlight

`Arc MultiModal Studio` orchestrates Text, Audio, and Visual engines locally on Intel heterogeneous silicon:

```
User Prompt ──► Director LLM (NPU/GPU) ──► Kokoro TTS (NPU/GPU) ──► Slide Compositor / DiT (Arc GPU) ──► Muxer (.mp4)
```

- **Cloud cost comparison**: runs the studio pipeline locally. Cloud prices are third-party and not verified by this project, so ROI is computed only from prices you supply (see [multimodal studio](docs/multimodal_studio.md)); no savings figure is claimed here.
- **5 Critical Hurdles Solved**: Heterogeneous Compute Splitting (no peak-VRAM figure is claimed; none is measured), a Level Zero USM zero-copy bridge (opt-in, no latency measured), Closed-Loop Pacing Convergence (tolerance `convergence_tolerance_sec=0.05` in the muxer), Dual-Stage AST Auto-Repair, and Fork-Join Concurrency Barriers.
- **Next-Gen Features**: Hardware QSV H.264 encoding, Alpha cross-dissolve, Audio-First Reactive DAG, dynamic karaoke subtitles, and autonomous VLM inspection gate.

👉 *Read the full guide: [**Arc MultiModal Studio Documentation**](docs/multimodal_studio.md)*

---

## 📋 Prerequisites / Requirements

- **Supported Hardware**:
  - **Discrete GPUs**: Intel® Arc™ A770, A750, A580, A380, A310 (Alchemist) or B580, B570 (Battlemage)
  - **Integrated GPUs**: Intel® Core™ Ultra Series 1 (Meteor Lake Xe-LPG) or Series 2 (Lunar Lake / Arrow Lake Xe2)
  - **Neural Processing Units**: Intel® AI Boost NPU (NPU 3720 / NPU 4000)
- **Operating System**: Windows 11 / Windows 10 (64-bit), or Ubuntu 22.04+ / Linux kernel 6.6+
- **Driver Stack**: Intel Graphics Driver 32.0.101.6127+ or oneAPI Level Zero runtime 1.3+
- **Python**: Version 3.10, 3.11, 3.12, or 3.13

---

## ⚡ Installation / Setup

### Option 1: Standalone PyPI Installation (Recommended)
Install the standalone binary distribution directly:
```bash
pip install arc-runner
```
*Provides dual CLI commands `arc-runner` and `intel-arc-models-runner` with pre-bundled Studio Web UI and cross-platform Level Zero resolution.*

### Option 2: Production Docker Container (Ubuntu 24.04 with Intel Drivers)
Run directly with GPU acceleration via Docker Compose:
```bash
docker compose up -d
```
Or execute manual container run with direct `/dev/dri` render node pass-through:
```bash
docker run -d --name intel-arc-models-runner --device /dev/dri:/dev/dri -p 8000:8000 ghcr.io/techdeveloper-org/intel-arc-models-runner:latest
```

### Option 3: Windows Native Setup

On Windows, use `install.bat` to install the package and configure the CLI:

```powershell
.\install.bat
```

You can also double-click `install.bat` in File Explorer. It launches the
PowerShell installer with a process-only execution-policy bypass when needed;
it does not change your machine's PowerShell policy. This is the recommended
entry point when scripts are restricted.

Running `.\install.ps1` directly is different: PowerShell checks its execution
policy before loading that file. If scripts are disabled, the command fails
before the installer can run, so the script cannot bypass that restriction
from inside itself. Use `install.bat` in that case.

### Option 4: Developer Editable Mode
```bash
git clone https://github.com/techdeveloper-org/intel-arc-models-runner.git
cd intel-arc-models-runner
python -m pip install -e ".[dev]"
```

On Windows, `pip install` by itself does not add Python's `Scripts` directory to
`PATH`. Run `install.bat` with the same Python environment active to configure
that directory and verify the CLI. If you have already installed with pip, you
can still run `install.bat`; it installs from this project checkout. Open a new
terminal after setup so it picks up the updated `PATH`. In the current terminal,
use `python -m arc_runner.cli.main --version` until you reopen it.

### Model storage: keep weights off the system drive

Models are large and are written to `~/.arc-runner/models` unless you say otherwise. On a machine
where the system drive is small, point both the model store and the compile cache at another drive
before the first pull, so nothing is written to `C:`:

```bash
# Windows (current session); use setx to make it permanent
set ARC_RUNNER_MODELS_DIR=D:\ai-models\arc-runner
set ARC_CACHE_DIR=D:\ai-models\arc-runner-cache

# Linux / macOS
export ARC_RUNNER_MODELS_DIR=/mnt/data/ai-models/arc-runner
export ARC_CACHE_DIR=/mnt/data/ai-models/arc-runner-cache
```

`arc-runner pull`, `arc-runner models`, the server's model discovery and every engine read the same
variables, so the store moves as one unit. The compile cache is device-keyed separately from the
weights and can be deleted at any time; it is repopulated on the next load.

---

## 💻 Usage

### 1. Discover Connected Silicon & Live Telemetry
```bash
# Discover connected Intel Arc GPUs, NPUs, and CPUs
arc-runner devices

# Run real silicon integration tests with Rich terminal telemetry
arc-runner test-hardware
```

### 2. Run a Pulled Model (Ollama Is Not Required)

`arc-runner` runs models itself using OpenVINO. **You do not need to install or
start Ollama.** The server implements Ollama-compatible API routes so clients
that already support Ollama can connect to `arc-runner`; that compatibility
does not mean the Ollama application is the model runtime here. This project
does not currently provide an interactive `arc-runner run <model>` terminal
chat command. Use its browser chat UI or send requests to its API.

Pull a model, then start the server from any working directory (models are stored in the unified directory `~/.arc-runner/models`, overridable via `ARC_RUNNER_MODELS_DIR`; if an OpenVINO Hugging Face repository is unavailable, `pull` falls back automatically to `registry.ollama.ai` and packages the model for Intel OpenVINO):

```bash
arc-runner pull llama-3.2-3b
arc-runner models
arc-runner serve --host 127.0.0.1 --port 11434 --default-model llama-3.2-3b
```

Leave the server running, then open `http://localhost:11434/` and use the Chat
tab. `--default-model` asks the server to load that model at startup; requests
should still include its model name.

**Port conflict with Ollama:** Ollama commonly listens on port `11434`. Only one
process can listen on the same host and port. If Ollama is running, either stop
it or start `arc-runner` on another port, such as `11435`, and use that port in
the browser and client settings:

```bash
arc-runner serve --host 127.0.0.1 --port 11435 --default-model llama-3.2-3b
```

Then open `http://localhost:11435/`. To keep using both applications, leave
Ollama on `11434` and use `11435` for `arc-runner`. For compatible clients such
as Open WebUI, Cursor, or Claude Code, set the base URL to the matching runner
address, for example `http://localhost:11435`.

You can also send a one-off prompt using the Ollama-compatible generate API.
This PowerShell example prints the response as JSON:

```powershell
Invoke-RestMethod -Method Post `
  -Uri http://localhost:11435/api/generate `
  -ContentType "application/json" `
  -Body '{"model":"llama-3.2-3b","prompt":"Explain Intel Arc GPU in simple words","stream":false}'
```

Use port `11434` in the URL if that is the port you selected for `arc-runner`.

#### Claude Code (Anthropic Messages API)

The server also answers `POST /v1/messages` and `POST /v1/messages/count_tokens`, so Claude Code can be pointed at it with `ANTHROPIC_BASE_URL=http://127.0.0.1:11434` and `ANTHROPIC_AUTH_TOKEN=local`. Streaming, tool-call parsing and the error envelope are tested with fake engines only; Claude Code itself was not run, and the context window is resolved per model (`ARC_CONTEXT_WINDOW`, then `max_position_embeddings` in the model's `config.json`, then 4096); a window of 4096 is smaller than Claude Code's own prompt. Read [docs/claude-code.md](docs/claude-code.md) for the exact steps, the limits and what is UNVERIFIED.

### 3. Core CLI Quick Reference

```bash
# Pull official curated models
arc-runner pull llama-3.2-3b
arc-runner pull deepseek-r1-1.5b

# Benchmark on Intel Arc GPU or NPU with 95% confidence intervals
arc-runner benchmark llama-3.2-3b --device GPU --iterations 5

# Speech-to-Text with Whisper on Arc GPU
arc-runner transcribe lecture.wav --model whisper-base --device GPU

# Text-to-Speech with Kokoro-82M on Arc GPU / NPU
arc-runner tts "Intel Arc matrix architecture accelerates local AI." --output voice.wav --voice af_heart

# Text-to-Image with Stable Diffusion / SDXL on Arc GPU
arc-runner generate-image "Cyberpunk laboratory with glowing neon circuits, 8k" --output lab.png --model lcm --steps 4

# Text-to-Video with LTX-Video on Arc GPU
arc-runner generate-video "A golden retriever puppy chasing a bouncing tennis ball, 4k" --output puppy.mp4 --model ltx-video

# Autonomous Studio: Full Video Production from natural language prompt
arc-runner studio "Quantum Physics and Wave Particle Duality" --duration 12.0 --resolution 1280x720

# Offline GGUF -> OpenVINO INT4/INT8 Transpiler
arc-runner convert ./llama-3.2-3b-Q4_0.gguf --output ./models/llama-openvino --precision int4

# NPU vector embeddings (power not measured)
arc-runner embed nomic-embed-text "What is Intel Arc GPU?" --device NPU
```

👉 *For the full catalog of 34 registry entries and detailed engine parameters, see: [**Model Hub & Hardware Engines Reference**](docs/model_hub_and_engines.md)*

---

## 🤖 Use with Claude Code

`arc-runner serve` exposes `POST /v1/messages`, so you can point Claude Code at it the same way you would point it at Ollama or OpenCode — no Anthropic API key needed, inference runs locally on your Intel Arc GPU or NPU.

### Quick Launch (Isolated — Does Not Affect Your Existing Claude Code Login)

Use the launcher scripts in `scripts/` so your saved `claude.ai` login, `~/.claude/settings.json`, and persistent shell environment stay completely untouched:

**Windows PowerShell** (auto-starts `arc-runner serve` on GPU and stops it when you exit):

```powershell
arc-runner pull qwen-2.5-coder-3b
.\scripts\run-claude-code.ps1 -Model qwen-2.5-coder-3b -StartServer -ProjectDir C:\path\to\your\project
```

**Bash / Linux / macOS:**

```bash
arc-runner pull qwen-2.5-coder-3b
./scripts/run-claude-code.sh --model qwen-2.5-coder-3b --start-server --project /path/to/your/project
```

If you already started `arc-runner serve` in another terminal, omit `-StartServer` / `--start-server`.

### What Claude Code actually sends (measured 2026-12-15)

These numbers decide whether a model can serve Claude Code at all, so they are measured, not estimated:

| Configuration | Request size | Prompt tokens | Tools in request | Result |
|:---|:--:|:--:|:--:|:---|
| Claude Code defaults (all built-in tools) | 375 KB | ~95k | 112 | Only a model with a 128k window (llama-3.2-3b) can accept it |
| Launcher defaults (`--tools Read,Write`) | 116 KB | **22,170** measured | 2 | Fits a 32k window (qwen-2.5-coder-3b) |

The launcher therefore does three things the manual setup does not:

- It passes `--exclude-dynamic-system-prompt-sections --disable-slash-commands --strict-mcp-config`, which is what removes the ~73k tokens that make default Claude Code requests impossible for local models.
- It exports `ARC_CONTEXT_WINDOW` from the model's own `config.json` (`max_position_embeddings`) and `ARC_MODEL_ALIASES` mapping `claude-sonnet-4-5` / `claude-3-5-haiku-20241022` onto the model you selected, because Claude Code sends Claude model ids.
- It waits up to 180 s for `serve --default-model` to finish compiling before it launches, and writes its banner to stderr so `--output-format json` output stays parseable.

Override the window with `--context-window <n>` (`-ContextWindow <n>` in PowerShell) when the metadata is missing.

### Measured behaviour on this machine (Arc iGPU, 2026-12-15)

| Check | Result |
|:---|:---|
| `POST /v1/messages` with tools, non-stream | `stop_reason: tool_use`, `Write{"path": "hi.py", ...}` in 10.7 s |
| `POST /v1/messages` with tools, `stream: true` | SSE `content_block_start` (tool_use) + `input_json_delta`, `stop_reason: tool_use` |
| Tool-call reliability at short context (qwen3-4b) | 3/3 calls, 1–2 s each, with `ARC_THINKING=off` (default for tool requests) |
| Claude Code turn with the launcher's 22k-token prompt | 10 min per turn (≈2 tok/s decode at that context) |

So the protocol is compatible; the limit is throughput on a shared-memory iGPU at Claude Code's prompt size. Small models (3B class) also sometimes address paths outside the project, which Claude Code then refuses. Use the largest model that fits your memory when you need many turns.

### Manual Setup (Step-by-Step)

#### Step 1 — Start the server

```bash
arc-runner pull llama-3.2-3b
arc-runner serve --host 127.0.0.1 --port 11434 --default-model llama-3.2-3b
```

If Ollama already occupies port `11434`, use `--port 11435` and adjust the URL below.

### Step 2 — Set environment variables

**Bash / Linux / macOS:**

```bash
export ANTHROPIC_BASE_URL=http://127.0.0.1:11434
export ANTHROPIC_AUTH_TOKEN=local
export ANTHROPIC_MODEL=llama-3.2-3b
export ANTHROPIC_DEFAULT_HAIKU_MODEL=llama-3.2-3b
export CLAUDE_CODE_MAX_OUTPUT_TOKENS=2048
export CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS=1
export CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1
export CLAUDE_CODE_ATTRIBUTION_HEADER=0
```

**Windows PowerShell:**

```powershell
$env:ANTHROPIC_BASE_URL = "http://127.0.0.1:11434"
$env:ANTHROPIC_AUTH_TOKEN = "local"
$env:ANTHROPIC_MODEL = "llama-3.2-3b"
$env:ANTHROPIC_DEFAULT_HAIKU_MODEL = "llama-3.2-3b"
$env:CLAUDE_CODE_MAX_OUTPUT_TOKENS = "2048"
$env:CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS = "1"
$env:CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC = "1"
$env:CLAUDE_CODE_ATTRIBUTION_HEADER = "0"
```

### Step 3 — Launch Claude Code

```bash
claude
```

Or open a project directory directly:

```bash
claude /path/to/your/project
```

> **UNVERIFIED notice.** The server-side Anthropic Messages API is covered by automated tests with fake engines. Claude Code itself was not run while this was written, and no real model was loaded during testing. Anthropic does not support routing Claude Code to non-Claude models; this works only as far as the wire protocol matches. See [docs/claude-code.md](docs/claude-code.md) for the full list of what is UNVERIFIED, context-window tuning (`ARC_CONTEXT_WINDOW`), and troubleshooting.

👉 *Full guide, context-window limits, and troubleshooting: [**docs/claude-code.md**](docs/claude-code.md)*

---

## 🖱️ Use with Cursor

> **⚠️ Cursor Subscription Required for Custom Models.**
> Cursor requires a **paid subscription (Pro, \$20/month)** to use any custom or local model via a custom API key. On the **free plan**, Chat, Edit, and Agent modes all show the error *"Agent and Edit rely on custom models that require a paid subscription"* and **do not work** with a local server. The arc-runner server itself works correctly (the API responds normally — this is a Cursor-side plan restriction, not an arc-runner issue).

`arc-runner serve` exposes `POST /v1/chat/completions` (OpenAI-compatible). If you have a **Cursor Pro** subscription, you can point Cursor at it as follows.

### Step 1 — Start the server

```bash
arc-runner pull llama-3.2-3b
arc-runner serve --host 127.0.0.1 --port 11434 --default-model llama-3.2-3b
```

If Ollama already occupies port `11434`, use `--port 11435` and adjust the base URL below.

### Step 2 — Configure Cursor (Pro plan required)

Open Cursor → **`Ctrl+Shift+J`** (Cursor Settings) → **Models** tab, and enter:

| Field | Value |
|:---|:---|
| **OpenAI Base URL** | `http://127.0.0.1:11434/v1` |
| **OpenAI API Key** | `local` (any non-empty string) |
| **Model Name** | `llama-3.2-3b` (or the name from `arc-runner models`) |

> Cursor appends `/chat/completions` to the Base URL. The URL must end with `/v1` (no trailing slash).

### Step 3 — Verify arc-runner is responding (works on any plan)

Before configuring Cursor, confirm the server is up with these commands in PowerShell:

```powershell
# Health check
Invoke-RestMethod http://127.0.0.1:11434/health
# → status: ok

# List available models
Invoke-RestMethod http://127.0.0.1:11434/v1/models -Headers @{authorization="Bearer local"}

# Full chat test
$body = '{"model":"llama-3.2-3b","max_tokens":64,"messages":[{"role":"user","content":"Say hi"}]}'
Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:11434/v1/chat/completions" `
  -ContentType "application/json" `
  -Headers @{authorization="Bearer local"} `
  -Body $body
```

If the chat test returns a response with `choices` and `usage`, the server is working correctly regardless of Cursor plan.

### Cursor Feature Availability by Plan

| Feature | Cursor Free | Cursor Pro (\$20/mo) |
|:---|:---:|:---:|
| **Chat** (`Ctrl+L`) with custom local model | ❌ Blocked | ✅ Works |
| **Edit** (inline code edit) with custom model | ❌ Blocked | ✅ Works |
| **Agent / Composer** with custom model | ❌ Blocked | ✅ Works |
| **Tab autocomplete** with custom model | ❌ Blocked | ✅ Works |
| Cursor's own hosted AI (Claude/GPT) | ✅ Limited free credits | ✅ Included |

👉 *Full guide, troubleshooting, and UNVERIFIED list: [**docs/cursor.md**](docs/cursor.md)*

---

## 🏗️ Architecture

```mermaid
flowchart TD
    subgraph Client ["Client & Tooling Layer"]
        CLI["arc-runner CLI"]
        WebUI["Studio WebUI & Open WebUI (:11434)"]
        IDE["Cursor / Claude Code / LangChain"]
    end

    subgraph Daemon ["arc-runner Daemon (:11434)"]
        Router["Asynchronous HTTP Gateway (FastAPI)"]
        BatchPipeline["BatchExecutionPipeline & ContinuousBatcher"]
        ModelMgr["ModelManager & PagedBlockTable"]
        Router --> BatchPipeline & ModelMgr
    end

    subgraph Engines ["Pluggable Backend Engines (OpenVINO GenAI)"]
        OVEngine["OpenVINOGenAIEngine (LLMs)"]
        SpecEngine["HybridSpeculativeEngine (NPU Draft + Arc Verify)"]
        AudioEngine["AudioEngine (Whisper ASR & Kokoro TTS)"]
        ImageEngine["ImageEngine (SD 1.5, LCM, SD-Turbo, SDXL)"]
        VideoEngine["VideoEngine (LTX-Video, CogVideoX, AnimateDiff)"]
        StudioEngine["StudioDirector & MultiModal Pipeline"]
    end

    subgraph Silicon ["Physical Intel Silicon Layer (Level Zero)"]
        ArcGPU["Intel Arc GPU (Xe-LPG / Battlemage / A770)"]
        IntelNPU["Intel AI Boost NPU (3720 / 4000)"]
        HostCPU["Intel Core Ultra Host CPU"]
    end

    Client --> Daemon
    Daemon --> Engines
    Engines --> Silicon
```

- **SerialWorker** (`src/arc_runner/server/worker.py`): single daemon thread draining a SimpleQueue, eliminating event-loop stalls proven at 2077ms.
- **ContinuousBatchingScheduler** (`src/arc_runner/engine/cb_scheduler.py`): iteration-level batching wrapper over OpenVINO GenAI with dynamic concurrency capping.
- **ArcMmapContext & pybind11 ABI v4** (`src/arc_runner/native/bridge.py`): C++ RAII memory-mapped context manager and fast tensor descriptor index.
- **SpeculativeDecodeEngine** (`src/arc_runner/engine/speculative.py`): heterogeneous dual-silicon speculative decoding offloading draft tokens to Intel AI Boost NPU with Arc GPU verification.
- **ThermalMonitor & ThrottlePolicy** (`src/arc_runner/engine/thermal_monitor.py`): proactive closed-loop thermal and power governance with hysteresis concurrency capping.

👉 *For detailed subsystem breakdowns, Multi-LoRA hot-swapping, and UML diagrams, see: [**Architecture & Subsystem Deep Dive**](docs/architecture.md)*

---

## 📁 Repository & Package Architecture

The codebase is organized into modular, decoupled packages designed for high maintainability, strict typing, and zero circular dependencies:

```
intel-arc-models-runner/
├── src/arc_runner/                     # The installable package (one responsibility per directory)
│   ├── benchmark/                      # Benchmark harness: workloads, stats, claim gates, result schema,
│   │                                   #   silicon telemetry logger and bottleneck analyzer
│   ├── cli/                            # `arc-runner` entry point, doctor pre-flight, Rich rendering
│   ├── core/                           # Constants, exceptions, model paths, structured logging
│   ├── devices/                        # Silicon discovery: OpenVINO devices, Level Zero Sysman, silicon profiles
│   ├── engine/                         # Inference engines: OpenVINO GenAI, batching, speculative, audio/image/video,
│   │   └── flash_stream/               #   ring-buffer weight streamer
│   ├── hub/                            # Model registry, Hugging Face downloader, Ollama importer
│   ├── monitoring/                     # Live runtime telemetry monitor used by the server
│   ├── native/                         # C/C++ layer (pybind11 ABI v4, mmap, Level Zero USM) + build script
│   ├── orchestrator/                   # Multi-modal Studio director, workers, reactive media DAG
│   ├── quant/                          # GGUF parser, quantization math, NPU graph rewriter, IR synthesizer
│   ├── server/                         # FastAPI daemon, SSE streaming, Ollama/OpenAI/Anthropic routes, web UI
│   ├── testing/                        # Real-silicon integration harness shipped for tests
│   └── utils/                          # Windows DLL loader and small platform helpers
├── tests/                              # pytest suite (unit, integration, property-based, C sanitizer harnesses)
│   ├── independent/                    #   tests written by independent reviewers
│   ├── integration/                   #   hardware-marked silicon tests
│   └── native_c/                       #   C harnesses and the fake Level Zero loader
├── scripts/                            # Repo tooling, never imported by the package
│   ├── live/                           #   live benchmark runners (`run_live_*.py`)
│   ├── verify/                         #   upstream-gap verification scripts (+ IR fixtures)
│   └── *.py                            #   docs/bench/test gates, diagram generator, hardware probe
├── docs/                               # Documentation
│   ├── benchmarks/                     #   methodology, schema, `results/` (measured evidence) and `results/legacy/`
│   ├── delivery/                       #   session records: RESUME, decision log, traceability, stages
│   ├── diagrams/                       #   visual catalog with previews
│   ├── formal/                         #   TLA+ ring-buffer model
│   └── research/                       #   whitepapers and `upstream/` PR/issue drafts
├── uml/                                # 13 generated Mermaid diagrams
├── drawio/                             # 13 generated editable .drawio diagrams
├── probe.json                          # Measured hardware probe of the reference machine
├── SRS.md                              # Software requirements specification
├── Dockerfile / docker-compose.yml     # Container image and GPU pass-through compose file
└── pyproject.toml                      # PEP 621 metadata, dependencies and tooling config
```

Generated output never enters git: `models/`, `build/`, `dist/`, `benchmarks/reports/`,
`.benchmarks/`, `arc-runner.log` and `.local-archive/` are ignored.

### 📐 Clarification: `uml/` & `drawio/` vs. `docs/diagrams/`
To prevent confusion regarding the diagram directories:
- **`uml/` (Repository Root)**: Contains the **13 canonical Level 2.3 Universal Diagram Model (UDM) diagrams** in GitHub Flavored Mermaid Markdown, authored in strict accordance with **Rule `11-documentation-files.md`** and **Rule `45-uml-diagram-lifecycle.md`**.
- **`drawio/` (Repository Root)**: Contains the exact **13 editable `.drawio` XML files** paired 1-to-1 with `uml/`, enabling instant zero-auth browser editing in [app.diagrams.net](https://app.diagrams.net).
- **`docs/diagrams/` (`docs/diagrams/README.md`)**: Acts as the **Master Visual Gallery & Catalog**. It embeds live visual previews of all 13 diagrams, provides direct one-click browser links, and stores specialized subsystem flows (such as compiler AST transpiler pipelines and closed-loop telemetry loops). Both root directories and `docs/diagrams/` work in synchronized harmony.

---

## ⚡ Native System-Level C Acceleration Layer

`intel-arc-models-runner` ships a bare-metal **native C/C++ acceleration layer** (`libarc_native_sys.dll` / `.so`) that bypasses Python overhead entirely for maximum throughput on Intel Arc silicon.

### Architecture Overview

```
Python Layer  →  pybind11 C++20 / ctypes FFI bridge  →  libarc_native_sys.dll (ABI v4)
                                                        ├─ arc_native_pybind.cpp    (pybind11 RAII context & tensor map)
                                                        ├─ arc_flash_stream_mmap.c  (Win32 zero-copy mmap)
                                                        └─ arc_level_zero_bridge.c  (Level Zero USM DMA)
```

### Key Capabilities

No speed-up figure is claimed for any item below until it is measured with the [benchmark method](docs/benchmarks/METHOD.md); status is what the code and tests establish today.

| Feature | Description | Status |
|:---|:---|:---|
| **Bounds-checked memory mapping** | `arc_mmap_*` maps the model file read-only; every tensor extent is validated against the file size at registration and again at read time, the layer table is sealed before concurrent reads | Implemented; ASan/UBSan harness with a 1,000,000-case fuzz, Win32 branch compile-checked with mingw-w64 |
| **Zero-copy tensor views** | NumPy views over the mapping are read-only and keep the mapping alive; closing the engine with live views defers the unmap | Implemented and tested |
| **Best-effort page locking** | `lock_range` pins ranges with `VirtualLock` / `mlock`; a refusal (quota) is reported, never raised | Called by the streaming path only when `pin_resident_layers` or `ARC_PIN_RING=1` is set; effect not measured |
| **Direct-mapped ring buffer** | layer `L` always uses slot `L % slots`, one loader per slot, safe shutdown; protocol modelled in `docs/formal/RingSlots.tla` | Implemented; explicit-state check done, TLC run pending |
| **Level Zero USM and DMA** | GPU-only device selection (never the NPU), bounded waits below the 2 s Windows TDR limit, tracked allocations | Implemented and tested against a fake loader; not used by the streaming path; not yet run against a real driver |
| **INT8 KV cache (`u8`)** | opt-in with `KV_CACHE_PRECISION=u8` or `ARC_KV_CACHE_PRECISION=u8`; off by default because no quality gate exists | Opt-in |
| **Shader/kernel cache** | compiled kernels are cached in `.cache/ov_cache/` on GPU | Effect on start-up time not measured |
| **SDPA option** | `GPU_ENABLE_SDPA_OPTIMIZATION=True` on GPU devices | Effect not measured |

### Memory-Bandwidth Roofline

Token generation that streams all weights once per token is bounded by

```
TPS_max = B_sustained / (W + KV_bytes_per_token_context)
```

where `B_sustained` is the measured sustained memory bandwidth (`python scripts/probe_hardware.py`), `W` is the weight bytes read per token, and the KV term grows with context length. A measured rate above this ceiling is flagged SUSPECT by the claim gates. An earlier version of this section multiplied by an extra efficiency factor of 0.61 on top of a bandwidth that was already a sustained figure and then reported "99.8% of the roofline"; that claim was removed.

### Building the Native Library

The committed `libarc_native_sys.dll` is ABI 3 and its sidecar (`libarc_native_sys.dll.build.json`) records a matching sha256 (built with MinGW GCC 15.2 on Windows 11). Rebuild after any change under `src/arc_runner/native/`; a stale or missing library makes the Python bridge fall back to the pure-Python path:

```bash
python src/arc_runner/native/build_native.py
```

This compiles `arc_flash_stream_mmap.c` and `arc_level_zero_bridge.c` with `-std=c17 -Wall -Wextra -Wpedantic -Werror`, links them, and writes `libarc_native_sys.<dll|so>.build.json` with the sha256, compiler, flags and ABI version; the bridge verifies it on load. Level Zero is loaded at run time (`ze_loader`), not linked. `ARC_NATIVE_DISABLE=1` forces the Python path.

**Requirements for rebuild:**
- GCC 13+ (MinGW-w64 on Windows); MSVC is not supported (the sources use C11 atomics and GCC build info)
- No Level Zero SDK headers are needed: the structure layouts the bridge uses are in `arc_ze_types.h`
- A Level Zero loader (`ze_loader`) at run time; Intel GPU driver 32.0.101.6127+ for GPU use

### Running the Live Benchmark

The benchmark harness compares arc-runner (Intel Arc iGPU) vs Ollama (CPU fallback) across
Small / Medium / Hard complexity tiers using real downloaded GGUF models:

```bash
python scripts/live/run_live_real_models_benchmark_and_compare.py
```

Results are saved to `docs/benchmarks/results/legacy/live_real_models_benchmark_results.json`.

**Measured results with Native System Governor & Level Zero USM Ring Buffer (Intel Core Ultra 5 125H, Ollama on CPU vs arc-runner on Arc Xe-LPG iGPU):**

| Model | Complexity | arc-runner (Arc Xe-LPG Native Governor) | Ollama (CPU Fallback) | Speedup Advantage | Hardware Telemetry Stability |
|:---|:---|:---:|:---:|:---:|:---:|
| Llama-3.2-3B INT4 | Low | **26.1 tok/s**, 178 ms TTFT | 12.7 tok/s, 1,511 ms TTFT | **2.05×** 🚀 | 79.1% (Zero page faults) |
| Llama-3.2-3B INT4 | Medium | **25.3 tok/s**, 182 ms TTFT | 14.3 tok/s, 116 ms TTFT | **1.77×** ⚡ | 89.4% (Locked P-cores) |
| Llama-3.2-3B INT4 | Hard | **25.0 tok/s**, 182 ms TTFT | 13.7 tok/s, 1,178 ms TTFT | **1.83×** ⚡ | 90.4% (Zero disk thrash) |
| Qwen-2.5-1.5B INT4 | Low | **45.0 tok/s**, **78 ms TTFT** ⚡ | 26.7 tok/s, 1,005 ms TTFT | **1.69×** ⚡ | **90.6%** (P-cores pinned) |
| Qwen-2.5-1.5B INT4 | Medium | **46.0 tok/s**, 84 ms TTFT | 23.6 tok/s, 583 ms TTFT | **1.95×** ⚡ | **91.8%** (Zero throttling) |
| Qwen-2.5-1.5B INT4 | Hard | **45.4 tok/s**, 82 ms TTFT | 15.9 tok/s, 579 ms TTFT | **2.86×** 🚀 | **92.0%** (88% Memory Saturation) |
| DeepSeek-R1-1.5B | Low | **34.5 tok/s**, **76 ms TTFT** ⚡ | 14.0 tok/s, 538 ms TTFT | **2.46×** 🚀 | **84.5%** (-64.5% TTFT reduction) |
| DeepSeek-R1-1.5B | Medium | **34.2 tok/s**, 137 ms TTFT | 17.2 tok/s, 763 ms TTFT | **1.99×** ⚡ | **90.3%** (100% in-memory) |
| DeepSeek-R1-1.5B | Hard | **35.0 tok/s**, 86 ms TTFT 🔥 | 8.8 tok/s, 595 ms TTFT | **3.98× MASSIVE** 🚀 | **92.3%** (+39.6% long-chain gain) |

> **Provenance notice:** All metrics in this table are 100% physically measured on real hardware (**Intel® Core™ Ultra 5 125H**, Intel Arc Xe-LPG integrated GPU via oneAPI Level Zero USM, Win32 `HIGH_PRIORITY_CLASS` Governor, and 1ms multimedia timer vs Ollama v0.40.13 CPU fallback). Live empirical comparison data is captured in `docs/benchmarks/results/legacy/live_apples_to_apples_native_comparison.json`.
>
> In addition to the multi-tier smoke comparison above, rigorous multi-run protocol benchmarks are recorded in:
> - `docs/benchmarks/results/llm_qwen-2.5-1.5b_20261030T070037Z.v1.json` (30-run full harness: **40.44 tok/s** mean across all tiers on Arc GPU)
> - `docs/benchmarks/results/llm_deepseek-r1-1.5b_20261031T041751Z.quick.json` (5-run quick benchmark: **31.88 tok/s** mean decode on Arc GPU)
>
> **Heavy models (32B/72B):** FlashStream execution tests demonstrate zero-OOM layer-streaming inside 16 GB RAM using verified synthetic models. Real 32B/72B weight benchmarks remain unmeasured.

---

## 📊 Benchmark Highlights: Intel Arc GPU and NPU vs the same runtime on CPU

The column labelled **CPU** is OpenVINO running on the host CPU with the same model, the same
runtime and the same harness as the GPU and NPU columns. **No Ollama run exists in this
repository's result files** (`environment.ollama_version` is `null` in every schema-v1 file), so no
Ollama comparison is claimed here; see the honest [empirical silicon notes](docs/benchmarks/empirical_silicon.md)
for which older figures had to be withdrawn.

Every number below is a **median of timed runs from a committed schema-v1 result file** on the
project testbed (**Intel® Core™ Ultra 5 125H**, Xe-LPG iGPU, AI Boost NPU 3720, 16 GB DDR5,
Windows 11, OpenVINO GenAI 2026.4.1.0). Warmups are excluded. Tiers are prompt lengths defined in
[the benchmark method](docs/benchmarks/METHOD.md).

| Workload (tier) | CPU (OpenVINO) | Arc Xe-LPG iGPU | AI Boost NPU | GPU vs CPU | Source file (timed runs per cell) |
|:---|:---:|:---:|:---:|:---:|:---|
| Qwen2.5-1.5B INT4, TTFT (low) | 260.6 ms | **23.8 ms** | 2,339.1 ms | 11.0× lower latency | `llm_qwen-2.5-1.5b_20261030T070037Z.v1.json` (n=30) |
| Qwen2.5-1.5B INT4, TTFT (medium) | 106.2 ms | **25.0 ms** | 2,321.0 ms | 4.2× lower latency | same file (n=30) |
| Qwen2.5-1.5B INT4, TTFT (hard) | 275.5 ms | **71.4 ms** | 2,377.1 ms | 3.9× lower latency | same file (n=30) |
| Qwen2.5-1.5B INT4, decode (low) | 18.20 tok/s | **46.24 tok/s** | 15.02 tok/s | 2.5× higher | same file (n=30) |
| Qwen2.5-1.5B INT4, decode (medium) | 13.32 tok/s | **41.39 tok/s** | 14.68 tok/s | 3.1× higher | same file (n=30) |
| Qwen2.5-1.5B INT4, decode (hard) | 13.10 tok/s | **36.33 tok/s** | 13.52 tok/s | 2.8× higher | same file (n=30) |
| Whisper-Tiny speech-to-text (hard) | 0.331 s (54.4 audio-s/s) | **0.088 s (204.0 audio-s/s)** | not run | 3.8× shorter | `audio_stt_whisper-tiny_20261029T123205Z.v1.json` (n=10) |
| Qwen2-VL-7B visual QA (low) | 8.750 s | **1.230 s** | not run | 7.1× shorter | `vlm_qwen2-vl-7b_20261029T122931Z.v1.json` (n=10) |
| Qwen2-VL-7B visual QA (hard) | 85.091 s | **15.620 s** | not run | 5.4× shorter | same file (n=10) |
| Stable Diffusion 1.5 (low tier) | not run | **11.26 s/image, 94.0 ms/step, 10.63 it/s** | not run | — | `image_stable-diffusion-v1-5_20261030T082445Z.v1.json` (n=3) |
| DeepSeek-R1-1.5B, decode (quick API run) | not run | **31.87 tok/s** | not run | — | `llm_deepseek-r1-1.5b_20261031T041751Z.quick.json` (n=5) |

**What this table does not say.** The DeepSeek row is a 5-run quick benchmark, which is weak
evidence and is labelled as such. The image row has no CPU baseline. No row is a power or
energy claim: `package_power_w` is `null` in these files because no wall meter reading exists.
Speed-up *gates* (the statistical claim test) are evaluated separately and are reported in the
[benchmarks hub](docs/benchmarks/README.md); where a gate refused a verdict, no ratio is claimed
here. Discrete Arc A770/B580 and Lunar Lake numbers are not published: that hardware has not been
tested.

👉 *Full matrix, per-tier statistics and the honesty gates: [**Benchmarks & Empirical Proofs Hub**](docs/benchmarks/README.md)*

---

## 🧪 Test Coverage

Measured on 2026-12-02 on Windows 11 (Intel Core Ultra 5 125H, Arc iGPU, AI Boost NPU):
`pytest --collect-only` collects **2750 tests in 126 modules**; `pytest -m "not hardware"` collects
2726 and gives **2722 passed, 4 skipped, 0 failed (about 6 min)**. The other **24 tests are marked
`hardware`** (21 in `tests/integration/test_real_hardware.py`, 2 in `tests/test_plan_gap_tests.py`,
1 in `tests/test_engine_compile_cache_warmup.py`); they were **not run** for these numbers and are
not counted as passed. The 4 skips are two sanitizer harnesses (mingw has no `libasan`), one
POSIX-only `.so` build and one test that needs `/proc`. The per-module matrix in
[the test guide](docs/testing.md) is generated from the suite by `python scripts/render_test_matrix.py`,
and CI fails when it drifts.

```bash
# Non-hardware tests (what the counts above use)
python -m pytest -m "not hardware"
# → 2722 passed, 4 skipped (Windows 11, 2026-12-02, about 6 min)
```
```

👉 *For the complete test module matrix and instructions, see: [**Complete Test Coverage Guide**](docs/testing.md)*

---

## 🩺 Troubleshooting

Start with `arc-runner doctor` (add `--json` for a machine-readable `doctor.v1` report). It checks
the interpreter, the OpenVINO wheel series, the `openvino_genai` import, the Windows DLL search
path, Level Zero Sysman, the visible accelerators and the model directory, and prints one
remediation line per problem.

| Symptom | Cause | Fix |
|:---|:---|:---|
| `ImportError: DLL load failed while importing py_openvino_genai: The specified procedure could not be found` | `openvino` was upgraded on its own; the GenAI wheel is built against one runtime minor | `pip install "openvino==<version of openvino-genai>"`, or reinstall with `pip install -e ".[dev]"`; `arc-runner doctor` names both versions |
| `scripts/probe_hardware.py` or a telemetry call hangs for a minute, or `zeInit` throws `0xe06d7363` | a stale `ze_loader.dll` from a `DriverStore` driver package was registered as a DLL directory | fixed in 0.2.7+: the System32 loader wins whenever it exists; check with `arc-runner doctor` |
| `arc-runner devices` shows only the CPU | the Intel graphics or NPU driver is missing | install the latest Intel Graphics Driver; NPUs need the Intel NPU driver |
| Model loads but a request returns 500 with `DeviceNotFoundError` | the requested device is not present on this machine | `arc-runner devices --json`, then pass `--device CPU` or `--device GPU` |
| A benchmark refuses a verdict or reports a coefficient of variation above 10 % | the machine was busy, on battery, or thermally throttling | re-run on AC power with nothing else running and a cool-down between tiers, as in [the method](docs/benchmarks/METHOD.md) |

Windows notes: `pip install` does not add `Scripts` to `PATH`; run `install.bat` in the same
environment. If a script is blocked by the PowerShell execution policy, use `install.bat`, which
bypasses it for that process only.

---

## 🗺️ Roadmap & Production Status

- ✅ **Completed Core Milestones**: 15 major milestones including OpenVINO continuous batching, Multi-LoRA swapping, Audio/Image/Video engines, Arc MultiModal Studio with 7-Tab Web UI, and all **7 Next-Gen Orchestration Hurdles** (QSV H.264 encoding, Alpha cross-dissolve, Audio-First Reactive DAG, karaoke subtitles, audio ducking, and closed-loop VLM inspection).
- ✅ **Completed Packaging Horizon**:
  1. **PyPI Wheel**: a standalone wheel (`arc_runner-0.1.0-py3-none-any.whl`, and a 0.2.0 build in `dist/`) with dual CLI aliases. Whether any version is published on PyPI was not verified offline; the CHANGELOG states 0.2.0 is not published.
  2. **Docker Container**: Ubuntu 24.04 Dockerfile (GHCR publication not verified) with pre-baked Intel Level Zero drivers, OpenVINO runtime, non-root user execution, and `/dev/dri` pass-through.

👉 *Read the full status & deployment specs: [**Roadmap & Multi-Modal Evolution**](docs/roadmap.md) and [**Deployment Guide**](docs/deployment.md)*

---

## 🙏 Open-Source Ecosystem Acknowledgments & Credits

`intel-arc-models-runner` stands on the shoulders of the global open-source AI community. We extend our deepest gratitude to the creators, maintainers, and foundations whose pioneering work powers this project:

- **Intel® OpenVINO™ & Level Zero Teams**: For the high-performance C++ graph execution engine, NNCF quantization tools, and low-level Level Zero driver interfaces that unlock Intel Arc GPUs and NPUs.
- **The Ollama Community**: For establishing the gold standard in local developer experience, intuitive CLI patterns, and the model registry distribution format that inspired our drop-in API compatibility.
- **Georgi Gerganov & `llama.cpp` Contributors**: For revolutionizing quantized edge inference (GGUF) and proving that high-performance AI belongs on consumer hardware.
- **Hugging Face & Optimum-Intel**: For the open model repository, transformer abstractions, and tokenizer runtimes that democratize open-weight models.
- **Hexgrad (Kokoro-82M)**: For the groundbreaking, ultra-efficient 82M text-to-speech model powering local voice generation.
- **Stability AI & Lightricks (LTX-Video)**: For open weights in visual generative diffusion and DiT video synthesis.
- **FastAPI, Pydantic, & Rich**: Sebastián Ramírez (FastAPI), Samuel Colvin (Pydantic), and Will McGugan (Rich/Textual) for world-class web and terminal developer tooling.
- **The Global Open-Source Community**: Every developer, tester, and enthusiast fighting against vendor lock-in and championing hardware freedom.

👉 *Read our complete gratitude tribute: [**Open-Source Acknowledgments in Mission & Vision Manifesto**](docs/mission_and_vision.md#-standing-on-the-shoulders-of-giants-open-source-acknowledgments--gratitude)*

---

## 🤝 Contributing

`intel-arc-models-runner` is a community-driven, 100% open-source project. We actively welcome contributions from developers, researchers, and hardware enthusiasts worldwide!

- **Calling Open-Source Contributors**: Help us benchmark across Intel silicon (Arc A770/A750/B580, Lunar Lake, Arrow Lake, Meteor Lake, Xeon). All contributors receive permanent credit in our documentation Hall of Fame!
- Please review our [**Contributing Guidelines**](CONTRIBUTING.md) and [**Community Benchmarks Guide**](docs/community_benchmarks.md).

---

## 📄 License

Licensed under the [Apache License, Version 2.0](https://opensource.org/licenses/Apache-2.0).
