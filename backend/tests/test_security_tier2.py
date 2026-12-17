"""Regression tests for Tier-2 security hardening (S4 WS constant-time auth, S5 hide prod docs)."""

from __future__ import annotations

import importlib

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect


def test_operator_ws_uses_constant_time_token_comparison(
    test_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """S4: operator_ws должен проверять operator_token через hmac.compare_digest."""

    import app.routes.ws as ws_module

    calls: list[tuple[object, object]] = []
    real_compare_digest = ws_module.hmac.compare_digest if hasattr(ws_module, "hmac") else None

    def tracked_compare_digest(left: object, right: object) -> bool:
        calls.append((left, right))
        assert real_compare_digest is not None
        return real_compare_digest(left, right)

    assert hasattr(ws_module, "hmac"), "ws.py must import hmac for constant-time token comparison"
    monkeypatch.setattr(ws_module.hmac, "compare_digest", tracked_compare_digest)

    with pytest.raises(WebSocketDisconnect) as exc_info:
        with test_client.websocket_connect("/ws/operator?token=wrong-token&session_id=s1"):
            pass
    assert exc_info.value.code == 4403
    assert len(calls) == 1

    with pytest.raises(WebSocketDisconnect) as missing_exc:
        with test_client.websocket_connect("/ws/operator?session_id=s1"):
            pass
    assert missing_exc.value.code == 4403


def test_prod_mode_disables_openapi_and_docs_endpoints(
    monkeypatch: pytest.MonkeyPatch,
    managed_env,
) -> None:
    """S5: при DEV_MODE=false FastAPI отключает /docs, /redoc и /openapi.json."""

    import app.main as main_module
    from app.config import get_settings

    try:
        monkeypatch.setenv("DEV_MODE", "false")
        monkeypatch.setenv("OPERATOR_TOKEN", "prod-real-operator-token-xyz")
        get_settings.cache_clear()
        reloaded_prod = importlib.reload(main_module)

        assert reloaded_prod.app.docs_url is None
        assert reloaded_prod.app.redoc_url is None
        assert reloaded_prod.app.openapi_url is None

        with TestClient(reloaded_prod.app) as client:
            assert client.get("/docs").status_code == 404
            assert client.get("/redoc").status_code == 404
            assert client.get("/openapi.json").status_code == 404
    finally:
        monkeypatch.setenv("DEV_MODE", "true")
        monkeypatch.setenv("OPERATOR_TOKEN", "demo-operator-token")
        get_settings.cache_clear()
        reloaded_dev = importlib.reload(main_module)
        assert reloaded_dev.app.docs_url == "/docs"
        assert reloaded_dev.app.redoc_url == "/redoc"
        assert reloaded_dev.app.openapi_url == "/openapi.json"
