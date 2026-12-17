"""Нативный GigaChat-клиент поверх OpenAIClient с OAuth2-кэшем и лимитом потоков."""

from __future__ import annotations

import asyncio
import time
from typing import Any
from uuid import uuid4

import httpx

from .openai_compatible import OpenAIClient

DEFAULT_TOKEN_TTL_SECONDS = 25 * 60


class GigaChatClient(OpenAIClient):
    """Нативный клиент GigaChat REST API (/api/v2/oauth + /api/v1/chat/completions)."""

    supports_json_schema: bool = False

    def __init__(
        self,
        api_key: str,
        model: str = "GigaChat-2-Pro",
        base_url: str = "https://gigachat.devices.sberbank.ru/api/v1",
        *,
        fast_model: str = "",
        scope: str = "GIGACHAT_API_PERS",
        oauth_url: str = "https://ngw.devices.sberbank.ru:9443/api/v2/oauth",
        verify_ssl: bool | str = True,
        max_concurrency: int = 1,
        timeout: float = 30.0,
        max_429_retries: int = 2,
        retry_delay_seconds: float = 0.25,
    ) -> None:
        super().__init__(
            api_key=api_key,
            model=model,
            base_url=base_url,
            timeout=timeout,
            disable_thinking=False,
        )
        self.fast_model = fast_model.strip()
        self.scope = scope
        self.oauth_url = oauth_url
        self.verify_ssl = verify_ssl
        self.max_concurrency = max(1, int(max_concurrency))
        self.max_429_retries = max(0, int(max_429_retries))
        self.retry_delay_seconds = max(0.0, float(retry_delay_seconds))
        self._token_lock = asyncio.Lock()
        self._semaphore = asyncio.Semaphore(self.max_concurrency)
        self._access_token: str | None = None
        self._token_expires_at: float = 0.0

    def _classification_model(self) -> str:
        return self.fast_model or self.model

    def _basic_auth_header(self) -> str:
        raw = self.api_key.strip()
        return raw if raw.lower().startswith("basic ") else f"Basic {raw}"

    def _compute_token_ttl(self, payload: dict[str, Any]) -> float:
        raw_expires_at = payload.get("expires_at")
        raw_expires_in = payload.get("expires_in")
        if isinstance(raw_expires_at, (int, float)) and raw_expires_at > 0:
            expires_epoch_s = float(raw_expires_at) / 1000.0 if raw_expires_at > 1e12 else float(raw_expires_at)
            ttl = expires_epoch_s - time.time() - 60.0
            return max(0.0, min(ttl, float(DEFAULT_TOKEN_TTL_SECONDS)))
        if isinstance(raw_expires_in, (int, float)) and raw_expires_in > 0:
            ttl = float(raw_expires_in) - 60.0
            return max(0.0, min(ttl, float(DEFAULT_TOKEN_TTL_SECONDS)))
        return float(DEFAULT_TOKEN_TTL_SECONDS)

    async def _fetch_access_token(self) -> str:
        headers = {
            "Authorization": self._basic_auth_header(),
            "RqUID": str(uuid4()),
            "Accept": "application/json",
            "Content-Type": "application/x-www-form-urlencoded",
        }
        async with httpx.AsyncClient(timeout=self.timeout, verify=self.verify_ssl) as client:
            response = await client.post(
                self.oauth_url,
                data={"scope": self.scope},
                headers=headers,
            )
            response.raise_for_status()
        data = response.json()
        access_token = str(data.get("access_token") or "").strip()
        if not access_token:
            raise ValueError("GigaChat OAuth response missing access_token")
        ttl = self._compute_token_ttl(data)
        self._access_token = access_token
        self._token_expires_at = time.monotonic() + ttl
        return access_token

    async def _get_access_token(self) -> str:
        if self._access_token and time.monotonic() < self._token_expires_at:
            return self._access_token
        async with self._token_lock:
            if self._access_token and time.monotonic() < self._token_expires_at:
                return self._access_token
            return await self._fetch_access_token()

    async def _refresh_access_token(self, failed_token: str) -> str:
        async with self._token_lock:
            if self._access_token and self._access_token != failed_token and time.monotonic() < self._token_expires_at:
                return self._access_token
            self._access_token = None
            self._token_expires_at = 0.0
            return await self._fetch_access_token()

    def _retry_429_delay(self, response: httpx.Response, attempt: int) -> float:
        retry_after = response.headers.get("Retry-After")
        if retry_after is not None:
            try:
                return min(max(float(retry_after), 0.0), 2.0)
            except ValueError:
                pass
        return self.retry_delay_seconds * attempt

    async def _post_chat_completions(self, payload: dict[str, Any], headers: dict[str, str]) -> httpx.Response:
        async with self._semaphore:
            refreshed_on_401 = False
            retries_429 = 0
            token = await self._get_access_token()

            while True:
                request_headers = {**headers, "Authorization": f"Bearer {token}"}
                async with httpx.AsyncClient(timeout=self.timeout, verify=self.verify_ssl) as client:
                    response = await client.post(
                        f"{self.base_url}/chat/completions",
                        json=payload,
                        headers=request_headers,
                    )

                if response.status_code == 401 and not refreshed_on_401:
                    refreshed_on_401 = True
                    token = await self._refresh_access_token(token)
                    continue

                if response.status_code == 429 and retries_429 < self.max_429_retries:
                    retries_429 += 1
                    await asyncio.sleep(self._retry_429_delay(response, retries_429))
                    continue

                response.raise_for_status()
                return response
