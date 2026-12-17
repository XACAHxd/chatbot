"""Unit tests for native GigaChat LLM provider and settings defaults."""

from __future__ import annotations

import asyncio
import time
from typing import Any
from uuid import UUID

import httpx
import pytest

from app.config import Settings, _apply_llm_provider_defaults
from app.llm import GigaChatClient, MockLLMClient, build_llm_client


def _chat_ok_response(url: str, content: str = "Готово") -> httpx.Response:
    return httpx.Response(
        200,
        json={"choices": [{"message": {"content": content}}]},
        request=httpx.Request("POST", url),
    )


def _error_response(url: str, status_code: int, headers: dict[str, str] | None = None) -> httpx.Response:
    return httpx.Response(
        status_code,
        json={"error": f"status-{status_code}"},
        headers=headers or {},
        request=httpx.Request("POST", url),
    )


def _oauth_response(
    url: str,
    token: str = "tok-1",
    *,
    expires_at_ms: int | None = None,
) -> httpx.Response:
    if expires_at_ms is None:
        expires_at_ms = int((time.time() + 1800) * 1000)
    return httpx.Response(
        200,
        json={"access_token": token, "expires_at": expires_at_ms},
        request=httpx.Request("POST", url),
    )


def _install_mock_async_client(
    monkeypatch: pytest.MonkeyPatch,
    handler: Any,
    verify_calls: list[Any] | None = None,
) -> None:
    class FakeAsyncClient:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            if verify_calls is not None:
                verify_calls.append(kwargs.get("verify"))

        async def __aenter__(self) -> FakeAsyncClient:
            return self

        async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
            return None

        async def post(
            self,
            url: str,
            *,
            data: dict[str, Any] | None = None,
            json: dict[str, Any] | None = None,
            headers: dict[str, str] | None = None,
        ) -> httpx.Response:
            return await handler(url, data=data, json=json, headers=headers or {})

    monkeypatch.setattr("app.llm.gigachat.httpx.AsyncClient", FakeAsyncClient)


def test_gigachat_oauth_request_format_and_token_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    oauth_calls: list[dict[str, Any]] = []
    chat_calls: list[dict[str, Any]] = []

    async def handler(url: str, *, data: Any, json: Any, headers: dict[str, str]) -> httpx.Response:
        if url.endswith("/oauth"):
            oauth_calls.append({"url": url, "data": data, "headers": headers})
            return _oauth_response(url, token=f"tok-{len(oauth_calls)}")
        chat_calls.append({"url": url, "json": json, "headers": headers})
        return _chat_ok_response(url, content=f"reply-{len(chat_calls)}")

    _install_mock_async_client(monkeypatch, handler)

    async def scenario() -> None:
        client = GigaChatClient(
            api_key="my-b64-key",
            model="GigaChat-2-Pro",
            scope="GIGACHAT_API_CORP",
        )
        first = await client.complete("sys", {}, "hi", [])
        second = await client.complete("sys", {}, "again", [])
        assert first == "reply-1"
        assert second == "reply-2"
        assert len(oauth_calls) == 1
        assert oauth_calls[0]["data"] == {"scope": "GIGACHAT_API_CORP"}
        assert oauth_calls[0]["headers"]["Authorization"] == "Basic my-b64-key"
        UUID(oauth_calls[0]["headers"]["RqUID"])
        assert chat_calls[0]["headers"]["Authorization"] == "Bearer tok-1"
        assert chat_calls[1]["headers"]["Authorization"] == "Bearer tok-1"

        # Истекший кэш должен запросить новый OAuth-токен.
        client._token_expires_at = 0.0
        third = await client.complete("sys", {}, "expired", [])
        assert third == "reply-3"
        assert len(oauth_calls) == 2
        assert chat_calls[2]["headers"]["Authorization"] == "Bearer tok-2"

        prefixed = GigaChatClient(api_key="Basic already-b64")
        assert prefixed._basic_auth_header() == "Basic already-b64"

    asyncio.run(scenario())


def test_gigachat_401_refreshes_token_once_and_retries(monkeypatch: pytest.MonkeyPatch) -> None:
    oauth_count = 0
    chat_tokens: list[str] = []

    async def handler(url: str, *, data: Any, json: Any, headers: dict[str, str]) -> httpx.Response:
        nonlocal oauth_count
        if url.endswith("/oauth"):
            oauth_count += 1
            return _oauth_response(url, token=f"tok-{oauth_count}")
        auth = headers["Authorization"]
        chat_tokens.append(auth)
        if auth == "Bearer tok-1":
            return _error_response(url, 401)
        return _chat_ok_response(url, content="recovered")

    _install_mock_async_client(monkeypatch, handler)

    async def scenario() -> None:
        client = GigaChatClient(api_key="secret")
        result = await client.complete("sys", {}, "hello", [])
        assert result == "recovered"
        assert oauth_count == 2
        assert chat_tokens == ["Bearer tok-1", "Bearer tok-2"]

    asyncio.run(scenario())


def test_gigachat_401_twice_raises_without_infinite_loop(monkeypatch: pytest.MonkeyPatch) -> None:
    oauth_count = 0
    chat_count = 0

    async def handler(url: str, *, data: Any, json: Any, headers: dict[str, str]) -> httpx.Response:
        nonlocal oauth_count, chat_count
        if url.endswith("/oauth"):
            oauth_count += 1
            return _oauth_response(url, token=f"tok-{oauth_count}")
        chat_count += 1
        return _error_response(url, 401)

    _install_mock_async_client(monkeypatch, handler)

    async def scenario() -> None:
        client = GigaChatClient(api_key="secret")
        with pytest.raises(httpx.HTTPStatusError):
            await client.complete("sys", {}, "hello", [])
        assert oauth_count == 2
        assert chat_count == 2

    asyncio.run(scenario())


def test_gigachat_429_retries_and_exhaustion(monkeypatch: pytest.MonkeyPatch) -> None:
    attempts = 0

    async def handler(url: str, *, data: Any, json: Any, headers: dict[str, str]) -> httpx.Response:
        nonlocal attempts
        if url.endswith("/oauth"):
            return _oauth_response(url, token="tok-1")
        attempts += 1
        if attempts == 1:
            return _error_response(url, 429, headers={"Retry-After": "0"})
        if attempts == 2:
            return _error_response(url, 429)
        return _chat_ok_response(url, content="after-429")

    _install_mock_async_client(monkeypatch, handler)

    async def scenario() -> None:
        nonlocal attempts
        client = GigaChatClient(api_key="secret", max_429_retries=2, retry_delay_seconds=0.0)
        assert await client.complete("sys", {}, "hello", []) == "after-429"
        assert attempts == 3

        attempts = 0
        strict_client = GigaChatClient(api_key="secret", max_429_retries=1, retry_delay_seconds=0.0)
        with pytest.raises(httpx.HTTPStatusError):
            await strict_client.complete("sys", {}, "fail", [])
        assert attempts == 2

    asyncio.run(scenario())


def test_gigachat_concurrency_limit_serializes_requests(monkeypatch: pytest.MonkeyPatch) -> None:
    oauth_count = 0
    in_flight = 0
    max_in_flight = 0

    async def handler(url: str, *, data: Any, json: Any, headers: dict[str, str]) -> httpx.Response:
        nonlocal oauth_count, in_flight, max_in_flight
        if url.endswith("/oauth"):
            oauth_count += 1
            await asyncio.sleep(0.01)
            return _oauth_response(url, token="tok-shared")
        in_flight += 1
        max_in_flight = max(max_in_flight, in_flight)
        try:
            await asyncio.sleep(0.01)
            return _chat_ok_response(url, content="ok")
        finally:
            in_flight -= 1

    _install_mock_async_client(monkeypatch, handler)

    async def scenario() -> None:
        client = GigaChatClient(api_key="secret", max_concurrency=1)
        results = await asyncio.gather(
            client.complete("sys", {}, "1", []),
            client.complete("sys", {}, "2", []),
            client.complete("sys", {}, "3", []),
        )
        assert results == ["ok", "ok", "ok"]
        assert max_in_flight == 1
        assert oauth_count == 1

    asyncio.run(scenario())


def test_gigachat_verify_ssl_passed_to_httpx(monkeypatch: pytest.MonkeyPatch) -> None:
    verify_calls: list[Any] = []

    async def handler(url: str, *, data: Any, json: Any, headers: dict[str, str]) -> httpx.Response:
        if url.endswith("/oauth"):
            return _oauth_response(url, token="tok-1")
        return _chat_ok_response(url, content="ok")

    _install_mock_async_client(monkeypatch, handler, verify_calls=verify_calls)

    async def scenario() -> None:
        insecure = GigaChatClient(api_key="secret", verify_ssl=False)
        await insecure.complete("sys", {}, "1", [])
        with_cert = GigaChatClient(api_key="secret", verify_ssl="/tmp/mincifry.pem")
        await with_cert.complete("sys", {}, "2", [])
        assert verify_calls == [False, False, "/tmp/mincifry.pem", "/tmp/mincifry.pem"]

    asyncio.run(scenario())


def test_gigachat_settings_defaults_and_factory() -> None:
    settings = _apply_llm_provider_defaults(
        Settings(
            llm_provider="gigachat",
            llm_api_key="",
            llm_model="gpt-4o-mini",
            llm_base_url="https://api.openai.com/v1",
            gigachat_auth_key="gc-secret",
            gigachat_scope="GIGACHAT_API_B2B",
            gigachat_model="GigaChat-2-Max",
            gigachat_base_url="https://gigachat.devices.sberbank.ru/api/v1",
            gigachat_verify_ssl="false",
            gigachat_max_concurrency=2,
        )
    )
    assert settings.llm_api_key == "gc-secret"
    assert settings.llm_model == "GigaChat-2-Max"
    assert settings.llm_base_url == "https://gigachat.devices.sberbank.ru/api/v1"
    assert settings.gigachat_verify_ssl is False
    assert settings.gigachat_max_concurrency == 2

    cert_settings = Settings(
        llm_provider="gigachat",
        gigachat_verify_ssl="/etc/ssl/russian_trusted_root_ca.cer",
    )
    assert cert_settings.gigachat_verify_ssl == "/etc/ssl/russian_trusted_root_ca.cer"

    built = build_llm_client(
        provider="gigachat",
        api_key=settings.llm_api_key,
        model=settings.llm_model,
        base_url=settings.llm_base_url,
        gigachat_scope=settings.gigachat_scope,
        gigachat_oauth_url=settings.gigachat_oauth_url,
        gigachat_verify_ssl=settings.gigachat_verify_ssl,
        gigachat_max_concurrency=settings.gigachat_max_concurrency,
    )
    assert isinstance(built, GigaChatClient)
    assert built.scope == "GIGACHAT_API_B2B"
    assert built.verify_ssl is False
    assert built.max_concurrency == 2

    fallback = build_llm_client(
        provider="gigachat",
        api_key="",
        model="GigaChat-2-Pro",
        base_url="https://gigachat.devices.sberbank.ru/api/v1",
    )
    assert isinstance(fallback, MockLLMClient)


def test_gigachat_skips_json_schema_without_400(monkeypatch: pytest.MonkeyPatch) -> None:
    chat_payloads: list[dict[str, Any]] = []

    async def handler(url: str, *, data: Any, json: Any, headers: dict[str, str]) -> httpx.Response:
        if url.endswith("/oauth"):
            return _oauth_response(url, token="tok-1")
        chat_payloads.append(dict(json or {}))
        return _chat_ok_response(
            url,
            content='{"intent":"price_question","service_id":"clean","service_match_type":"exact","confidence":0.95,"risk":"safe"}',
        )

    _install_mock_async_client(monkeypatch, handler)

    async def scenario() -> None:
        client = GigaChatClient(api_key="secret", model="GigaChat-2-Pro")
        result = await client.classify_structured(
            "Сколько стоит чистка?",
            [{"id": "clean", "name": "Чистка"}],
        )
        assert result is not None
        assert result.intent == "price_question"
        assert result.service_id == "clean"
        assert len(chat_payloads) == 1
        assert "response_format" not in chat_payloads[0]

    asyncio.run(scenario())


def test_gigachat_fast_model_routing_for_classification(monkeypatch: pytest.MonkeyPatch) -> None:
    sent_models: list[str] = []

    async def handler(url: str, *, data: Any, json: Any, headers: dict[str, str]) -> httpx.Response:
        if url.endswith("/oauth"):
            return _oauth_response(url, token="tok-1")
        sent_models.append(str((json or {}).get("model") or ""))
        if len(sent_models) in {1, 2, 4, 5}:
            return _chat_ok_response(
                url,
                content='{"intent":"faq_question","service_id":"clean","service_match_type":"exact","confidence":0.9,"risk":"safe"}',
            )
        return _chat_ok_response(url, content="Основной ответ")

    _install_mock_async_client(monkeypatch, handler)

    async def scenario() -> None:
        services = [{"id": "clean", "name": "Чистка"}]
        with_fast = GigaChatClient(
            api_key="secret",
            model="GigaChat-2-Max",
            fast_model="GigaChat-2-Lite",
        )
        await with_fast.classify_structured("Как проходит?", services)
        await with_fast.classify_and_extract("Как проходит?", services)
        answer_with_fast = await with_fast.complete("sys", {}, "Привет", [])
        assert answer_with_fast == "Основной ответ"

        without_fast = GigaChatClient(
            api_key="secret",
            model="GigaChat-2-Max",
            fast_model="",
        )
        await without_fast.classify_structured("Как проходит?", services)
        await without_fast.classify_and_extract("Как проходит?", services)
        await without_fast.complete("sys", {}, "Привет", [])

        assert sent_models == [
            "GigaChat-2-Lite",
            "GigaChat-2-Lite",
            "GigaChat-2-Max",
            "GigaChat-2-Max",
            "GigaChat-2-Max",
            "GigaChat-2-Max",
        ]

    asyncio.run(scenario())

    settings = _apply_llm_provider_defaults(
        Settings(
            llm_provider="gigachat",
            llm_api_key="",
            llm_model="gpt-4o-mini",
            llm_base_url="https://api.openai.com/v1",
            gigachat_auth_key="gc-secret",
            gigachat_model="GigaChat-2-Max",
            gigachat_fast_model="GigaChat-2",
        )
    )
    built = build_llm_client(
        provider=settings.llm_provider,
        api_key=settings.llm_api_key,
        model=settings.llm_model,
        base_url=settings.llm_base_url,
        gigachat_fast_model=settings.gigachat_fast_model,
        gigachat_scope=settings.gigachat_scope,
        gigachat_oauth_url=settings.gigachat_oauth_url,
        gigachat_verify_ssl=settings.gigachat_verify_ssl,
        gigachat_max_concurrency=settings.gigachat_max_concurrency,
    )
    assert isinstance(built, GigaChatClient)
    assert built.model == "GigaChat-2-Max"
    assert built.fast_model == "GigaChat-2"
