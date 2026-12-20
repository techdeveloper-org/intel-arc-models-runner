"""Tests for the isolated Claude Code launcher scripts."""

from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Iterator

import pytest


REPO_ROOT = Path(__file__).resolve().parent.parent
PS1_SCRIPT = REPO_ROOT / "scripts" / "run-claude-code.ps1"
SH_SCRIPT = REPO_ROOT / "scripts" / "run-claude-code.sh"


@pytest.mark.skipif(sys.platform != "win32", reason="Windows launcher lifecycle")
@pytest.mark.parametrize("selected", ["gemma-test", "qwen3-test"])
def test_windows_picker_starts_and_cleans_up_server(tmp_path: Path, selected: str) -> None:
    """Exercise selection, child environment, CMD startup and process-tree cleanup."""
    ps_exe = _find_powershell()
    if not ps_exe:
        pytest.skip("PowerShell not available")
    models = tmp_path / "models"
    for name in ("gemma-test", "qwen3-test"):
        folder = models / name
        folder.mkdir(parents=True)
        (folder / "config.json").write_text(json.dumps({
            "architectures": ["Gemma3ForConditionalGeneration" if name.startswith("gemma") else "Qwen3ForCausalLM"],
            "text_config": {"max_position_embeddings": 8192},
        }))
        (folder / "openvino_model.xml").write_text("<test/>")
    server_record = tmp_path / "server.json"
    client_record = tmp_path / "client.json"
    server = tmp_path / "server.py"
    server.write_text(
        "import os, json, sys\nfrom http.server import BaseHTTPRequestHandler, HTTPServer\n"
        f"open({str(server_record)!r}, 'w').write(json.dumps(dict(os.environ)))\n"
        "class Handler(BaseHTTPRequestHandler):\n"
        " def do_GET(self):\n"
        "  data = json.dumps({'data': [{'id':'gemma-test'}, {'id':'qwen3-test'}]}).encode()\n"
        "  self.send_response(200); self.send_header('Content-Type','application/json'); self.end_headers(); self.wfile.write(data)\n"
        "HTTPServer(('127.0.0.1', int(sys.argv[sys.argv.index('--port')+1])), Handler).serve_forever()\n"
    )
    client = tmp_path / "client.py"
    client.write_text(
        "import os, json, sys\n"
        f"open({str(client_record)!r}, 'w').write(json.dumps({{'env':dict(os.environ),'args':sys.argv[1:]}}))\n"
    )
    for name, target in (("arc-runner", server), ("claude", client)):
        (tmp_path / f"{name}.cmd").write_text(f'@echo off\n"{sys.executable}" "{target}" %*\n')
    env = dict(os.environ)
    env["PATH"] = str(tmp_path) + os.pathsep + env["PATH"]
    port = _unused_port()
    # A host stub supplies interactive input without bypassing the picker itself.
    command = (
        f"function Read-Host {{ '{selected}' }}; "
        f"& '{PS1_SCRIPT}' -ModelsDir '{models}' -Port {port}"
    )
    proc = subprocess.run([ps_exe, "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", command],
                          env=env, capture_output=True, text=True, timeout=50)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "Installed models:" in proc.stdout
    server_env = json.loads(server_record.read_text())
    assert server_env["ARC_RUNNER_MODELS_DIR"] == str(models)
    assert server_env["ARC_CONTEXT_WINDOW"] == "8192"
    assert f"claude-sonnet-4-5={selected}" in server_env["ARC_MODEL_ALIASES"]
    client_data = json.loads(client_record.read_text())
    assert client_data["env"]["ANTHROPIC_MODEL"] == "claude-sonnet-4-5"
    assert "--model" in client_data["args"]
    for _ in range(20):
        with socket.socket() as sock:
            if sock.connect_ex(("127.0.0.1", port)) != 0:
                break
        time.sleep(0.1)
    else:
        pytest.fail("Managed server still listening after Claude exited")


class _MockRunnerHandler(BaseHTTPRequestHandler):
    """Minimal HTTP handler mimicking arc-runner /health and /v1/models."""

    def do_GET(self) -> None:
        """Serve mock health and models JSON responses."""
        if self.path == "/health":
            payload = json.dumps({"status": "ok"}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            return

        if self.path == "/v1/models":
            payload = json.dumps({"data": [{"id": "qwen-2.5-3b"}]}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            return

        self.send_response(404)
        self.end_headers()

    def log_message(self, format: str, *args: object) -> None:
        """Silence HTTP request logs during pytest runs."""
        return


@pytest.fixture()
def mock_runner_url() -> Iterator[str]:
    """Start a local mock arc-runner HTTP server and yield its base URL."""
    server = ThreadingHTTPServer(("127.0.0.1", 0), _MockRunnerHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        host, port = server.server_address
        yield f"http://{host}:{port}"
    finally:
        server.shutdown()
        server.server_close()


def _find_powershell() -> str | None:
    """Locate an available PowerShell executable on the host."""
    return shutil.which("powershell") or shutil.which("pwsh")


def _unused_port() -> int:
    """Reserve and immediately release an unused localhost TCP port."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


@pytest.mark.skipif(sys.platform != "win32", reason="Windows PowerShell test")
@pytest.mark.parametrize("status", [200, 503])
@pytest.mark.parametrize("model", ["qwen3-4b", "gemma-3-12b-it-int4-ov"])
def test_powershell_falls_back_to_disk_when_model_listing_unavailable(
    tmp_path: Path, status: int, model: str,
) -> None:
    """Healthy local servers with empty/failing listings must not hide disk models."""
    ps_exe = _find_powershell()
    if not ps_exe:
        pytest.skip("PowerShell not available")

    class EmptyModelsHandler(_MockRunnerHandler):
        def do_GET(self) -> None:
            if self.path != "/v1/models":
                return super().do_GET()
            payload = b'{"data":[]}'
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    folder = tmp_path / model
    folder.mkdir()
    architecture = "Gemma3ForConditionalGeneration" if model.startswith("gemma") else "Qwen3ForCausalLM"
    (folder / "config.json").write_text(json.dumps({"architectures": [architecture]}))
    (folder / "openvino_model.xml").write_text("<test/>")
    server = ThreadingHTTPServer(("127.0.0.1", 0), EmptyModelsHandler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        proc = subprocess.run([
            ps_exe, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(PS1_SCRIPT),
            "-BaseUrl", f"http://127.0.0.1:{server.server_port}",
            "-ModelsDir", str(tmp_path), "-DryRun",
        ], capture_output=True, text=True, timeout=30)
        assert proc.returncode == 0, proc.stdout + proc.stderr
        assert f"MODEL={model}" in proc.stdout
        assert "using installed models" in proc.stdout
    finally:
        server.shutdown()
        server.server_close()


def test_launcher_scripts_are_utf8_without_bom() -> None:
    """Verify launcher scripts exist, decode as UTF-8, and contain no BOM."""
    for script_path in (PS1_SCRIPT, SH_SCRIPT):
        assert script_path.is_file(), f"Missing launcher script: {script_path}"
        raw = script_path.read_bytes()
        assert not raw.startswith(b"\xef\xbb\xbf"), f"Unexpected UTF-8 BOM in {script_path}"
        raw.decode("utf-8")


@pytest.mark.skipif(sys.platform != "win32", reason="Windows PowerShell test")
def test_powershell_dry_run_isolates_and_restores_caller_env(
    mock_runner_url: str,
    tmp_path: Path,
) -> None:
    """Verify -DryRun succeeds and restores pre-existing caller environment variables."""
    ps_exe = _find_powershell()
    if ps_exe is None:
        pytest.skip("PowerShell executable not available")

    command = (
        "$env:ANTHROPIC_API_KEY = 'existing-api-key'; "
        "$env:ANTHROPIC_BASE_URL = 'https://api.anthropic.com'; "
        "$env:ANTHROPIC_MODEL = 'claude-sonnet-4'; "
        f"& '{PS1_SCRIPT}' -BaseUrl '{mock_runner_url}' -Model 'qwen-2.5-3b' "
        f"-ProjectDir '{tmp_path}' -DryRun; "
        "$code = $LASTEXITCODE; "
        "Write-Output \"AFTER_EXIT=$code\"; "
        "Write-Output \"AFTER_API_KEY=$env:ANTHROPIC_API_KEY\"; "
        "Write-Output \"AFTER_BASE_URL=$env:ANTHROPIC_BASE_URL\"; "
        "Write-Output \"AFTER_MODEL=$env:ANTHROPIC_MODEL\""
    )
    proc = subprocess.run(
        [ps_exe, "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", command],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=20,
    )

    assert proc.returncode == 0, proc.stderr
    stdout = proc.stdout
    assert "DRY_RUN=true" in stdout
    assert f"BASE_URL={mock_runner_url}" in stdout
    assert "MODEL=qwen-2.5-3b" in stdout
    assert "TOOLS=Read,Edit,Write,Bash,Glob,Grep" in stdout
    assert "EFFORT=low" in stdout
    assert "STRICT_MCP_CONFIG=true" in stdout
    assert "GLOBAL_CLAUDE_CONFIG_UNTOUCHED=true" in stdout
    assert "AFTER_EXIT=0" in stdout
    assert "AFTER_API_KEY=existing-api-key" in stdout
    assert "AFTER_BASE_URL=https://api.anthropic.com" in stdout
    assert "AFTER_MODEL=claude-sonnet-4" in stdout

    temp_line = next(
        line.split("=", 1)[1].strip()
        for line in stdout.splitlines()
        if line.startswith("TEMP_SETTINGS=")
    )
    assert not Path(temp_line).exists(), "Temporary settings file was not cleaned up"


@pytest.mark.skipif(sys.platform != "win32", reason="Windows PowerShell test")
def test_powershell_fails_cleanly_when_server_unreachable() -> None:
    """Verify launcher exits non-zero with guidance when server is not running."""
    ps_exe = _find_powershell()
    if ps_exe is None:
        pytest.skip("PowerShell executable not available")

    unreachable_url = f"http://127.0.0.1:{_unused_port()}"
    proc = subprocess.run(
        [
            ps_exe,
            "-NoProfile",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            str(PS1_SCRIPT),
            "-BaseUrl",
            unreachable_url,
            "-DryRun",
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=20,
    )

    assert proc.returncode != 0
    combined = proc.stdout + proc.stderr
    assert "not reachable" in combined.lower()
    assert "-StartServer" in combined


@pytest.mark.skipif(sys.platform != "win32", reason="Windows PowerShell test")
def test_powershell_rejects_missing_project_dir(mock_runner_url: str, tmp_path: Path) -> None:
    """Verify launcher fails early when -ProjectDir points to a missing path."""
    ps_exe = _find_powershell()
    if ps_exe is None:
        pytest.skip("PowerShell executable not available")

    missing_dir = tmp_path / "does-not-exist"
    proc = subprocess.run(
        [
            ps_exe,
            "-NoProfile",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            str(PS1_SCRIPT),
            "-BaseUrl",
            mock_runner_url,
            "-ProjectDir",
            str(missing_dir),
            "-DryRun",
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=20,
    )

    assert proc.returncode != 0
    assert "does not exist" in (proc.stdout + proc.stderr).lower()


def _find_usable_bash() -> Path | None:
    """Locate a working Bash binary, skipping Windows System32 WSL stubs."""
    candidates: list[Path] = []
    which_bash = shutil.which("bash")
    if which_bash:
        candidates.append(Path(which_bash))
    if sys.platform == "win32":
        candidates.extend(
            [
                Path(r"C:\Program Files\Git\bin\bash.exe"),
                Path(r"C:\Program Files\Git\usr\bin\bash.exe"),
            ]
        )

    for candidate in candidates:
        if not candidate.is_file():
            continue
        if sys.platform == "win32" and "system32" in str(candidate).lower():
            continue
        return candidate
    return None


def test_bash_launcher_uses_lf_and_isolation_flags() -> None:
    """Verify scripts/run-claude-code.sh uses LF endings and isolated env launch."""
    raw = SH_SCRIPT.read_bytes()
    assert b"\r\n" not in raw, "Bash launcher must use LF line endings, not CRLF"
    text = raw.decode("utf-8")
    assert "env -u ANTHROPIC_API_KEY" in text
    assert '--settings "$TEMP_SETTINGS"' in text
    assert "trap cleanup EXIT INT TERM" in text
    assert "--strict-mcp-config" in text
    assert '--tools "$TOOLS"' in text
    assert '--effort "$EFFORT"' in text


def test_powershell_launcher_passes_prompt_trimming_flags() -> None:
    """The launcher must not let user MCP servers and unused tools bloat a small local model."""
    text = PS1_SCRIPT.read_text(encoding="utf-8")
    assert '"--strict-mcp-config"' in text
    assert '"--tools", $Tools' in text
    assert '"--effort", $Effort' in text
    assert '"--mcp-config", $McpConfig' in text


def test_launchers_shouldPassTheDeviceThroughTheEnvironmentNotAServeFlag() -> None:
    """``arc-runner serve`` has no --device option; the device travels as ARC_DEFAULT_DEVICE."""
    ps_text = PS1_SCRIPT.read_text(encoding="utf-8")
    sh_text = SH_SCRIPT.read_text(encoding="utf-8")
    assert '"--device", $Device' not in ps_text
    assert 'serve --host "$HOST_ADDR" --port "$PORT" --default-model "$MODEL" --device' not in sh_text
    assert 'ARC_DEFAULT_DEVICE="$RESOLVED_DEVICE"' in sh_text
    assert '$env:ARC_DEFAULT_DEVICE = "$Device"' in ps_text


def test_bash_launcher_syntax_valid() -> None:
    """Verify scripts/run-claude-code.sh passes bash -n syntax validation when bash works."""
    bash_exe = _find_usable_bash()
    if bash_exe is None:
        pytest.skip("Usable bash executable not available")

    check = subprocess.run(
        [str(bash_exe), "-n", str(SH_SCRIPT)],
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert check.returncode == 0, check.stderr


def test_launchers_prewarm_default_model_and_trim_settings() -> None:
    """Launchers must pre-load the selected model on -StartServer and trim global settings/slash-commands."""
    ps_text = PS1_SCRIPT.read_text(encoding="utf-8")
    sh_text = SH_SCRIPT.read_text(encoding="utf-8")
    assert '"--default-model", $Model' in ps_text
    assert '--default-model "$MODEL"' in sh_text
    assert '"--setting-sources", $SettingSources' in ps_text
    assert '--setting-sources "$SETTING_SOURCES"' in sh_text
    assert '"--disable-slash-commands"' in ps_text
    assert "--disable-slash-commands" in sh_text
    assert '"--exclude-dynamic-system-prompt-sections"' in ps_text
    assert "--exclude-dynamic-system-prompt-sections" in sh_text


def _dry_run(model: str, *extra: str) -> dict[str, str]:
    """Run the bash launcher in dry-run mode and parse its KEY=VALUE lines.

    Args:
        model: Model name to pass to ``--model``.
        *extra: Additional launcher arguments.

    Returns:
        dict[str, str]: Parsed dry-run fields.
    """
    bash_exe = _find_usable_bash()
    if bash_exe is None:
        pytest.skip("Usable bash executable not available")
    proc = subprocess.run(
        [str(bash_exe), str(SH_SCRIPT), "--dry-run", "--model", model, "--port", "9", *extra],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, proc.stderr
    fields: dict[str, str] = {}
    for line in proc.stdout.splitlines():
        if "=" in line:
            key, _, value = line.partition("=")
            fields[key.strip()] = value.strip()
    return fields


def test_bash_launcher_shouldDefaultToAStartupTimeoutThatSurvivesModelPreload() -> None:
    """``serve --default-model`` compiles before it binds, which takes minutes for INT4 weights."""
    text = SH_SCRIPT.read_text(encoding="utf-8")
    assert 'STARTUP_TIMEOUT="30"' not in text
    assert 'STARTUP_TIMEOUT="180"' in text


def test_bash_launcher_shouldExposeAContextWindowToTheServer() -> None:
    """Claude Code sends ~30k prompt tokens, so the server must be told the model's real window."""
    fields = _dry_run("qwen3-4b", "--context-window", "40960")

    assert fields.get("CONTEXT_WINDOW") == "40960"


def test_bash_launcher_shouldAliasClaudeModelNamesToTheSelectedModel() -> None:
    """Claude Code sends Claude model ids; the server must map them onto the local model."""
    fields = _dry_run("qwen3-4b")

    aliases = fields.get("MODEL_ALIASES", "")
    assert "claude-sonnet-4-5=qwen3-4b" in aliases
    assert "claude-3-5-haiku-20241022=qwen3-4b" in aliases


def test_bash_launcher_shouldKeepStdoutParseable_whenJsonOutputIsRequested() -> None:
    """A banner on stdout corrupts ``--output-format json`` output for scripts and CI."""
    bash_exe = _find_usable_bash()
    if bash_exe is None:
        pytest.skip("Usable bash executable not available")
    proc = subprocess.run(
        [str(bash_exe), str(SH_SCRIPT), "--dry-run", "--model", "qwen3-4b", "--port", "9",
         "--", "-p", "hi", "--output-format", "json"],
        capture_output=True,
        text=True,
        timeout=30,
    )

    assert proc.returncode == 0, proc.stderr
    assert "Launching Claude Code" not in proc.stdout


def test_powershell_launcher_shouldExposeContextWindowAndAliases() -> None:
    """Both launchers must hand the server the model's window and Claude-shaped aliases."""
    text = PS1_SCRIPT.read_text(encoding="utf-8")

    assert "$resolvedContextWindow = $ContextWindow" in text
    assert '$env:ARC_CONTEXT_WINDOW = "$resolvedContextWindow"' in text
    assert "claude-sonnet-4-5=$Model" in text
    assert "[int]$StartupTimeoutSeconds = 0," in text
    assert "-Environment @{" not in text, "PS 5.1 has no -Environment parameter"


def test_bash_launcher_shouldDefaultToTheComposedGpuCpuDevice() -> None:
    """Prefill is the bottleneck; GPU+CPU measured 3.3x the GPU alone on an 8.4k prompt."""
    assert _dry_run("qwen-2.5-coder-3b").get("DEVICE") == "HETERO:GPU,CPU"


def test_bash_launcher_shouldAcceptADeviceOverride() -> None:
    """A user with an NPU can ask for a different composition without editing the script."""
    assert _dry_run("qwen-2.5-coder-3b", "--device", "MULTI:GPU,NPU").get("DEVICE") == "MULTI:GPU,NPU"


def test_powershell_launcher_shouldExposeTheComposedDevice() -> None:
    """The Windows launcher carries the same default and the same override."""
    text = PS1_SCRIPT.read_text(encoding="utf-8")

    assert '[string]$Device = "HETERO:GPU,CPU",' in text
    assert '$env:ARC_DEFAULT_DEVICE = "$Device"' in text


def test_bash_launcher_shouldSendAClaudeModelIdToTheClient() -> None:
    """Claude Code refuses an unknown model id, so the client id must be Claude-shaped.

    The local model is selected by the alias the launcher exports, not by the id in ``--model``.
    """
    fields = _dry_run("qwen-2.5-coder-3b")

    assert fields.get("CLAUDE_MODEL") == "claude-sonnet-4-5"
    assert "claude-sonnet-4-5=qwen-2.5-coder-3b" in fields.get("MODEL_ALIASES", "")


LIBRARY_AGENT_SCRIPT = REPO_ROOT / "scripts" / "run-library-agent.sh"


def test_library_agent_script_is_clean_sh() -> None:
    """Verify the library-agent bridge exists, decodes as UTF-8 without BOM, and parses as POSIX sh."""
    assert LIBRARY_AGENT_SCRIPT.is_file(), "Missing library agent bridge script"
    raw = LIBRARY_AGENT_SCRIPT.read_bytes()
    assert not raw.startswith(b"\xef\xbb\xbf"), "Unexpected UTF-8 BOM in the bridge script"
    raw.decode("utf-8")
    result = subprocess.run(["sh", "-n", str(LIBRARY_AGENT_SCRIPT)], capture_output=True, text=True)
    assert result.returncode == 0, f"sh -n failed: {result.stderr}"


def test_library_agent_shouldFlattenFrontMatterAndDropWebTools(tmp_path: Path) -> None:
    """The bridge must turn one agent.md into a flattened session: tools minus web tools, body as system prompt."""
    lib = tmp_path / "library"
    agent_dir = lib / "agents" / "demo-agent"
    agent_dir.mkdir(parents=True)
    (agent_dir / "agent.md").write_text(
        "---\n"
        "name: demo-agent\n"
        'description: "demo"\n'
        "tools: [Read, Glob, Grep, Write, WebFetch, WebSearch]\n"
        "model: sonnet\n"
        "---\n"
        "\n"
        "# Demo Agent\n\nBODY-MARKER-CONTENT\n",
        encoding="utf-8",
    )

    out_dir = tmp_path / "fake_out"
    out_dir.mkdir()
    fake_bin = tmp_path / "fake_bin"
    fake_bin.mkdir()
    fake_claude = fake_bin / "claude"
    fake_claude.write_text(
        '#!/bin/sh\npwd > "$FAKE_OUT_DIR/cwd.txt"\nprintf \'%s\n\' "$@" > "$FAKE_OUT_DIR/args.txt"\n',
        encoding="utf-8",
    )
    fake_claude.chmod(0o755)

    env = dict(os.environ)
    env["PATH"] = str(fake_bin) + os.pathsep + env.get("PATH", "")
    env["FAKE_OUT_DIR"] = str(out_dir)

    result = subprocess.run(
        ["sh", str(LIBRARY_AGENT_SCRIPT), "--agent", "demo-agent", "--library", str(lib),
         "--", "-p", "hello"],
        capture_output=True, text=True, env=env, timeout=60,
    )
    assert result.returncode == 0, f"bridge failed: {result.stderr}"

    lines = (out_dir / "args.txt").read_text(encoding="utf-8").splitlines()
    assert "--tools" in lines and "Read,Glob,Grep,Write" in lines, f"tools missing or web tools kept: {lines}"
    assert "WebFetch" not in lines and "WebSearch" not in lines
    assert "--append-system-prompt" in lines
    assert "BODY-MARKER-CONTENT" in "\n".join(lines), "agent body did not reach the system prompt"

    cwd = (out_dir / "cwd.txt").read_text(encoding="utf-8").strip()
    # sh prints its pwd in the shell's own path style, so compare the final directory name
    assert Path(cwd.replace("\\", "/")).name == "library", f"session must start inside the library, saw {cwd}"

    assert "dropped 2 internet-dependent tool(s)" in result.stderr


def _dry_run_with_models(tmp_path: Path, window: int, *extra: str) -> dict[str, str]:
    """Dry-run the bash launcher against a temporary model whose config states the context window.

    Args:
        tmp_path: Directory that becomes ARC_RUNNER_MODELS_DIR.
        window: Value written to max_position_embeddings in the model config.json.
        *extra: Additional launcher arguments.

    Returns:
        dict[str, str]: Parsed dry-run fields.
    """
    model = "qwen-window-test"
    model_dir = tmp_path / model
    model_dir.mkdir(parents=True, exist_ok=True)
    (model_dir / "config.json").write_text(
        json.dumps({"max_position_embeddings": window}), encoding="utf-8"
    )
    bash_exe = _find_usable_bash()
    if bash_exe is None:
        pytest.skip("Usable bash executable not available")
    env = dict(os.environ)
    env["ARC_RUNNER_MODELS_DIR"] = str(tmp_path)
    proc = subprocess.run(
        [str(bash_exe), str(SH_SCRIPT), "--dry-run", "--model", model, "--port", "9", *extra],
        capture_output=True,
        text=True,
        timeout=30,
        env=env,
    )
    assert proc.returncode == 0, proc.stderr
    fields: dict[str, str] = {}
    for line in proc.stdout.splitlines():
        if "=" in line:
            key, _, value = line.partition("=")
            fields[key.strip()] = value.strip()
    return fields


def test_bash_launcher_keeps_default_max_tokens_for_a_32768_window(tmp_path: Path) -> None:
    """A clean project prompt is ~12.2k tokens, so a 32768 window still leaves room for 2048 output tokens."""
    fields = _dry_run_with_models(tmp_path, 32768)
    assert fields.get("MAX_TOKENS") == "2048"


def test_bash_launcher_caps_max_tokens_for_a_small_context_window(tmp_path: Path) -> None:
    """A window smaller than the reserved prompt plus the default must lower max_tokens."""
    fields = _dry_run_with_models(tmp_path, 13312)
    assert fields.get("MAX_TOKENS") == "1024"


def test_bash_launcher_keeps_default_max_tokens_for_large_context_window(tmp_path: Path) -> None:
    """A 40960 window keeps the 2048 default because the prompt still fits with room to spare."""
    fields = _dry_run_with_models(tmp_path, 40960)
    assert fields.get("MAX_TOKENS") == "2048"


def test_bash_launcher_keeps_smaller_explicit_max_tokens(tmp_path: Path) -> None:
    """An explicit --max-tokens below the cap is never raised."""
    fields = _dry_run_with_models(tmp_path, 13312, "--max-tokens", "512")
    assert fields.get("MAX_TOKENS") == "512"
