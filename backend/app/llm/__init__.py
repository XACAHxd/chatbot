"""абстракция llm-провайдера."""

from .base import BaseLLMClient
from .classification import (
    IntentClassification,
    classification_to_legacy_result,
    normalize_intent_classification,
    safe_normalize_intent_classification,
)
from .gigachat import GigaChatClient
from .mock import MockLLMClient
from .openai_compatible import (
    OpenAIClient,
    enforce_required_disclaimers,
    enforce_small_talk_pivot,
)
from .parsing import normalize_classification_result, tolerant_json_parse
from .prompts import (
    DEFAULT_FALLBACK,
    INTENT_CLASSIFICATION_PROMPT,
    PRICE_DISCLAIMER,
    SMALL_TALK_PROMPT,
    SYSTEM_PROMPT,
    build_system_prompt,
)


def build_llm_client(
    provider: str,
    api_key: str,
    model: str,
    base_url: str,
    *,
    gigachat_fast_model: str = "",
    gigachat_scope: str = "GIGACHAT_API_PERS",
    gigachat_oauth_url: str = "https://ngw.devices.sberbank.ru:9443/api/v2/oauth",
    gigachat_verify_ssl: bool | str = True,
    gigachat_max_concurrency: int = 1,
) -> BaseLLMClient:
    """выбирает llm-провайдера по умолчанию."""

    normalized_provider = provider.lower().strip()
    if normalized_provider == "mock" or not api_key:
        return MockLLMClient()

    if normalized_provider == "gigachat":
        return GigaChatClient(
            api_key=api_key,
            model=model or "GigaChat-2-Pro",
            base_url=base_url or "https://gigachat.devices.sberbank.ru/api/v1",
            fast_model=gigachat_fast_model,
            scope=gigachat_scope,
            oauth_url=gigachat_oauth_url,
            verify_ssl=gigachat_verify_ssl,
            max_concurrency=gigachat_max_concurrency,
        )

    if normalized_provider in {"openai", "gemini", "openai_compatible", "yandex"}:
        return OpenAIClient(
            api_key=api_key,
            model=model,
            base_url=base_url,
            # disable_thinking — костыль под chat_template_kwargs для локальных thinking-моделей
            # (Ollama/qwen), не под реальные хостед-провайдеры типа Yandex — им это не нужно и
            # может сломать запрос лишним полем.
            disable_thinking=normalized_provider == "openai_compatible",
        )

    return MockLLMClient()


def get_system_prompt() -> str:
    """возвращает фиксированный system prompt."""

    return build_system_prompt()
