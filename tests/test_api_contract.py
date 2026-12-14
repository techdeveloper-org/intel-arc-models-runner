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
