"""Public API contract tests: the served OpenAPI document and the connection probe.

A generated client is only as good as the schema it reads. Two operations that carry the same
`operationId` make `/openapi.json` ambiguous: openapi-generator and orval either drop one of the
methods or refuse to build the client. The probe route is also the one path Claude Code calls
before it has a key, so both its methods must answer without one.
"""

from __future__ import annotations

import collections
from pathlib import Path
from typing import Any, Dict, List

import pytest
from fastapi.testclient import TestClient

from tests.anthropic_support import ScriptedEngine, make_app


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    """Real app over a scripted engine, with no API key configured.

    Args:
        tmp_path: Directory the fake model is written to.
        monkeypatch: Fixture used to clear the key so open paths are exercised.

    Returns:
        TestClient: Client over the real application.
    """
    monkeypatch.delenv("ARC_API_KEY", raising=False)
    monkeypatch.delenv("ARC_ALLOWED_HOSTS", raising=False)
    return TestClient(make_app(tmp_path, ScriptedEngine()), base_url="http://localhost")


def _operations(schema: Dict[str, Any]) -> List[tuple]:
    """Collect every (operationId, "METHOD path") pair the schema declares.

    Args:
        schema: The OpenAPI document.

    Returns:
        List[tuple]: One entry per operation.
    """
    pairs = []
    for path, methods in schema["paths"].items():
        for method, operation in methods.items():
            pairs.append((operation.get("operationId"), f"{method.upper()} {path}"))
    return pairs


def test_openapi_operationIds_shouldBeUnique_acrossEveryRoute(client: TestClient) -> None:
    """No two operations may share an operationId, or generated clients cannot tell them apart."""
    schema = client.get("/openapi.json").json()
    pairs = _operations(schema)
    duplicates = [operation_id for operation_id, count in collections.Counter(pair[0] for pair in pairs).items() if count > 1]

    assert pairs, "the schema declares no operations"
    assert duplicates == [], f"duplicate operationId(s): {duplicates}"


def test_openapi_shouldDocumentBothProbeMethods(client: TestClient) -> None:
    """GET and HEAD /api/hello are both part of the contract Claude Code relies on."""
    schema = client.get("/openapi.json").json()

    assert "get" in schema["paths"]["/api/hello"]
    assert "head" in schema["paths"]["/api/hello"]


def test_hello_probe_shouldAnswerHeadWithoutApiKey(client: TestClient) -> None:
    """The startup probe is open without a key and returns no body for HEAD."""
    response = client.head("/api/hello")

    assert response.status_code == 200
    assert response.content == b""


def test_hello_probe_shouldAnswerGetWithoutApiKey(client: TestClient) -> None:
    """GET answers the probe with a small status document, still without a key."""
    response = client.get("/api/hello")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_probe_route_shouldStayOpen_whenApiKeyIsRequired(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Configuring a key must not close the probe, or Claude Code fails at startup."""
    monkeypatch.setenv("ARC_API_KEY", "secret-key")
    monkeypatch.delenv("ARC_ALLOWED_HOSTS", raising=False)
    keyed = TestClient(make_app(tmp_path, ScriptedEngine()), base_url="http://localhost")

    assert keyed.head("/api/hello").status_code == 200
    assert keyed.get("/api/hello").status_code == 200
    assert keyed.get("/api/tags").status_code == 401


OPEN_PATHS = frozenset({"/", "/health", "/docs", "/openapi.json"})
STATIC_PREFIX = "/static/"
PROBE_PATH = "/api/hello"
KNOWN_PATH_LEAK_ROUTES = frozenset({"/api/ollama/local"})
PATH_MARKERS = ("C:\\", "Users\\", "Users/", "Traceback (most recent call last)")
CONCRETE = "probe"


@pytest.fixture
def keyed_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    """Real app with an API key configured, over a scripted engine.

    Args:
        tmp_path: Directory the fake model is written to.
        monkeypatch: Fixture used to set the key.

    Returns:
        TestClient: Client over the real application.
    """
    monkeypatch.setenv("ARC_API_KEY", "contract-key")
    monkeypatch.delenv("ARC_ALLOWED_HOSTS", raising=False)
    return TestClient(make_app(tmp_path, ScriptedEngine()), base_url="http://localhost")


def _concrete(path: str) -> str:
    """Replace every path parameter with a literal so the route can be called.

    Args:
        path: Documented path such as "/v1/models/{model}".

    Returns:
        str: A callable path.
    """
    while "{" in path:
        start = path.index("{")
        end = path.index("}", start)
        path = path[:start] + CONCRETE + path[end + 1:]
    return path


def _is_open(method: str, path: str) -> bool:
    """Report whether the middleware lets this request through without a key.

    Args:
        method: Upper-case HTTP method.
        path: Documented path.

    Returns:
        bool: True when the path is on the open list.
    """
    return (
        path in OPEN_PATHS
        or path.startswith(STATIC_PREFIX)
        or (path == PROBE_PATH and method in ("GET", "HEAD"))
        or method == "OPTIONS"
    )


def test_every_nonOpenRoute_shouldRequireApiKey(keyed_client: TestClient) -> None:
    """Nothing outside the documented open list may answer without a key."""
    headers = {"Host": "localhost"}
    schema = keyed_client.get("/openapi.json", headers=headers).json()
    unauthorised: List[str] = []
    reachable: List[str] = []

    for path, methods in schema["paths"].items():
        for method in methods:
            upper = method.upper()
            if _is_open(upper, path):
                continue
            response = keyed_client.request(upper, _concrete(path), headers=headers)
            (unauthorised if response.status_code == 401 else reachable).append(f"{upper} {path} -> {response.status_code}")

    assert unauthorised, "the schema declares no protected route"
    assert reachable == [], f"protected routes answered without a key: {reachable}"


def test_malformedBodies_shouldNeverProduce5xx(keyed_client: TestClient) -> None:
    """An unparsable body is a client mistake: 4xx, never 500 and never a stack trace."""
    headers = {"Host": "localhost", "Authorization": "Bearer contract-key", "Content-Type": "application/json"}
    schema = keyed_client.get("/openapi.json", headers=headers).json()
    broken: List[str] = []

    for path, methods in schema["paths"].items():
        if "post" not in methods:
            continue
        for payload in (b"", b"{not json"):
            response = keyed_client.post(_concrete(path), content=payload, headers=headers)
            if response.status_code >= 500 or PATH_MARKERS[3] in response.text:
                broken.append(f"POST {path} body={payload!r} -> {response.status_code}")

    assert broken == [], f"malformed bodies reached the server: {broken}"


def test_noFilesystemPathOrTraceback_inAnyResponse(keyed_client: TestClient) -> None:
    """No response body may echo an absolute path or a Python traceback."""
    headers = {"Host": "localhost", "Authorization": "Bearer contract-key"}
    schema = keyed_client.get("/openapi.json", headers=headers).json()
    leaking: List[str] = []

    for path, methods in schema["paths"].items():
        if path in KNOWN_PATH_LEAK_ROUTES:
            continue
        for method in methods:
            if method.lower() not in ("get", "head"):
                continue
            body = keyed_client.request(method.upper(), _concrete(path), headers=headers).text
            hits = [marker for marker in PATH_MARKERS if marker in body]
            if hits:
                leaking.append(f"{method.upper()} {path} leaks {hits}")

    assert leaking == [], f"response bodies leak host paths or tracebacks: {leaking}"


@pytest.mark.xfail(strict=False, reason="documented open item: /api/ollama/local returns absolute manifest paths")
def test_ollamaLocal_shouldNotReturnAbsoluteManifestPaths(keyed_client: TestClient) -> None:
    """The local Ollama inventory should name models, not the manifest file each one lives in."""
    body = keyed_client.get("/api/ollama/local", headers={"Host": "localhost", "Authorization": "Bearer contract-key"}).text

    assert "C:\\" not in body


AUTO_OPERATION_ID_CEILING = 29
UNDOCUMENTED_ERROR_CEILING = 15
C_API_GATE = 0.85


def _operations_with_schema(schema: Dict[str, Any]) -> List[tuple]:
    """Return (path, method, operation) for every documented operation.

    Args:
        schema: The OpenAPI document.

    Returns:
        List[tuple]: One entry per operation.
    """
    return [(path, method, operation) for path, methods in schema["paths"].items() for method, operation in methods.items()]


def _declares_content(response: Dict[str, Any]) -> bool:
    """Report whether a response declares a body schema.

    Args:
        response: One entry from an operation's `responses` map.

    Returns:
        bool: True when a schema (inline or referenced) is declared.
    """
    return bool(response.get("content") or response.get("$ref"))


def test_openapiDesignCoverage_shouldMeetTheAc05Gate(keyed_client: TestClient) -> None:
    """The api-contract-pipeline AC.5 proxy C_api = C_path x C_method x C_status must reach 0.85."""
    schema = keyed_client.get("/openapi.json", headers={"Host": "localhost", "Authorization": "Bearer contract-key"}).json()
    operations = _operations_with_schema(schema)
    statuses = [response for _, _, operation in operations for response in (operation.get("responses") or {}).values()]

    assert operations, "the schema declares no operation"
    c_path = sum(1 for _, _, operation in operations if any(_declares_content(r) for r in (operation.get("responses") or {}).values())) / len(operations)
    c_method = sum(1 for _, method, _ in operations if method) / len(operations)
    c_status = sum(1 for response in statuses if _declares_content(response) or response.get("description")) / max(1, len(statuses))
    c_api = c_path * c_method * c_status

    assert c_api >= C_API_GATE, f"C_api={c_api:.3f} is below the {C_API_GATE} gate (C_path={c_path:.3f}, C_status={c_status:.3f})"


def test_autoGeneratedOperationIdDebt_shouldNotIncrease(keyed_client: TestClient) -> None:
    """Operation ids must be stable names; the auto-generated ones are a ratchet, never a new normal."""
    schema = keyed_client.get("/openapi.json", headers={"Host": "localhost", "Authorization": "Bearer contract-key"}).json()
    auto = sorted(
        f"{method.upper()} {path} -> {operation.get('operationId')}"
        for path, method, operation in _operations_with_schema(schema)
        if "_api_" in str(operation.get("operationId"))
    )

    assert len(auto) <= AUTO_OPERATION_ID_CEILING, f"{len(auto)} auto-generated operationId(s), ceiling {AUTO_OPERATION_ID_CEILING}: {auto}"


def test_undocumentedErrorResponseDebt_shouldNotIncrease(keyed_client: TestClient) -> None:
    """Every operation should document the 4xx it can answer; the current shortfall is a ratchet."""
    schema = keyed_client.get("/openapi.json", headers={"Host": "localhost", "Authorization": "Bearer contract-key"}).json()
    undocumented = sorted(
        f"{method.upper()} {path}"
        for path, method, operation in _operations_with_schema(schema)
        if not any(code.startswith(("4", "5")) for code in (operation.get("responses") or {}))
    )

    assert len(undocumented) <= UNDOCUMENTED_ERROR_CEILING, f"{len(undocumented)} operation(s) document no 4xx/5xx, ceiling {UNDOCUMENTED_ERROR_CEILING}: {undocumented}"


def test_modelAliases_shouldMapAClientNameOntoALocalModel(monkeypatch: pytest.MonkeyPatch) -> None:
    """Claude Code sends its own model names, so the runner must answer to them via an alias."""
    from arc_runner.server.model_manager import MODEL_ALIASES_ENV, resolve_model_alias

    monkeypatch.setenv(MODEL_ALIASES_ENV, "claude-sonnet-4-5=qwen3-4b, claude-3-5-haiku=qwen3-0.6b-int4-ov")

    assert resolve_model_alias("claude-sonnet-4-5") == "qwen3-4b"
    assert resolve_model_alias("claude-3-5-haiku") == "qwen3-0.6b-int4-ov"
    assert resolve_model_alias("qwen3-4b") == "qwen3-4b"


def test_modelAliases_shouldBeIgnored_whenTheVariableIsUnset(monkeypatch: pytest.MonkeyPatch) -> None:
    """Without the variable every name passes through untouched."""
    from arc_runner.server.model_manager import MODEL_ALIASES_ENV, resolve_model_alias

    monkeypatch.delenv(MODEL_ALIASES_ENV, raising=False)

    assert resolve_model_alias("claude-sonnet-4-5") == "claude-sonnet-4-5"
