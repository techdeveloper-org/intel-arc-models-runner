# Security policy

## Supported versions

| Version | Supported |
|:--|:--|
| `0.2.x` | yes |
| `< 0.2` | no |

The runner binds to `127.0.0.1` by default and ships without an API key for local use. Set
`ARC_API_KEY` before exposing it to any other host; the server logs a warning when it is asked to
bind a non-loopback address without one.

## Reporting a vulnerability

Do not open a public issue for a security problem. Use GitHub's private reporting flow:
[Report a vulnerability](https://github.com/techdeveloper-org/intel-arc-models-runner/security/advisories/new).

Please include:

- the affected version (`arc-runner --version`), OS and Python version;
- the smallest request or command that reproduces the problem;
- what an attacker gains, and whether a non-loopback bind or a shared machine is required;
- the output of `arc-runner doctor --json` (it contains no model content or prompts).

Expect an acknowledgement within 7 days. A fix is prepared privately and released with an advisory;
credit is given unless you ask otherwise.

## Scope

In scope: the HTTP API (Ollama, OpenAI and Anthropic compatible routes), model and GGUF parsing,
the native layer, path handling, and the auth, host and CSRF guards.

Out of scope: vulnerabilities in OpenVINO, the Intel graphics and NPU driver stacks, or the models
themselves. Report those upstream; this project will still record the impact and pin affected
versions.

## What the runner never does

- It does not send prompts, model files or telemetry to any server. Downloads happen only when you
  run `arc-runner pull` or open the web UI's Hugging Face box.
- It does not run model-supplied code. GGUF input is parsed as hostile data.
