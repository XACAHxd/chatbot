"""переиспользуемые вспомогательные функции для правил политики."""

from __future__ import annotations

import re
from typing import Any, Optional

from ..knowledge import (
    KnowledgeBase,
    _token_prefix_match,
    is_consultation_only_service,
    normalize_text,
    phrasebook_value_to_text,
)
from ..models import PolicyAction, PolicyReason, PolicyResult
from .constants import BOOKING_TIME_MENTION_PATTERN, EXPLANATION_KEYWORDS, GENERIC_PRICE_MESSAGES, PHONE_PATTERN
from .extractors import inflect_city_prepositional
from .quick_actions import services_summary
from .variants import service_named_in


def similar_services_result(
    message: str,
    knowledge_base: KnowledgeBase,
    confidence: float,
) -> Optional[PolicyResult]:
    similar_services = knowledge_base.find_similar_services(message)
    if not similar_services:
        return None
    unique_services: list[Any] = []
    seen_names: set[str] = set()
    for service in similar_services:
        service_name = normalize_text(service.name)
        if not service_name or service_name in seen_names:
            continue
        unique_services.append(service)
        seen_names.add(service_name)
    similar_services = unique_services

    service_names = ", ".join(service.name for service in similar_services)
    # если совпадение ровно одно — запоминаем услугу как контекст, чтобы follow-up
    # («давай», «расскажи подробнее», «цена») резолвился, а не падал в общий clarify.
    single_service_id = similar_services[0].id if len(similar_services) == 1 else None
    return PolicyResult(
        action=PolicyAction.CLARIFY,
        reason=PolicyReason.SIMILAR_SERVICES_FOUND,
        service_id=single_service_id,
        confidence=confidence,
        safe_context={
            "similar": services_summary(similar_services),
            "message_to_user": (
                f"В доступных мне данных нет подтверждения по этой услуге, "
                f"но есть похожие варианты: {service_names}. Показать?"
            ),
        },
        quick_actions=[
            {"label": service.name, "type": "message", "value": service.name}
            for service in similar_services
        ],
    )


def cosmetic_concern_services(message: str, knowledge_base: KnowledgeBase) -> list[Any]:
    normalized_message = normalize_text(message)
    service_ids: list[str] = []
    for keyword, mapped_service_ids in knowledge_base.symptom_service_map.items():
        if keyword in normalized_message:
            service_ids.extend(mapped_service_ids)

    services = [
        service
        for service_id in service_ids
        if (service := knowledge_base.find_service_by_id(service_id)) is not None
    ]
    if not services:
        services = knowledge_base.find_similar_services(message, threshold=0.45)

    unique_services: list[Any] = []
    seen_ids: set[str] = set()
    for service in services:
        if service.id not in seen_ids:
            unique_services.append(service)
            seen_ids.add(service.id)
    return unique_services[:3]


def mentions_unknown_service(normalized_message: str) -> bool:
    if normalized_message in GENERIC_PRICE_MESSAGES:
        return False
    service_noise = {
        "сколько",
        "стоит",
        "цена",
        "стоимость",
        "прайс",
        "хочу",
        "уточнить",
        "услуга",
        "услугу",
        "процедура",
        "процедуру",
        # Живой баг (аудит §2026-08-22, F-06): "прайс есть какой" — после вычитания "прайс"
        # оставались "есть"/"какой", которые не называют никакую услугу, но делали список
        # непустым — общий вопрос о прайсе уходил в шаблон "не нашёл по этой услуге" (звучит
        # как "у нас нет такой услуги"), вместо честного "какая услуга вас интересует?".
        # Общие вопросительные слова сами по себе не являются названием услуги.
        "есть",
        "какой",
        "какая",
        "какие",
        "какое",
        "ли",
    }
    tokens = [token for token in normalized_message.split() if token not in service_noise]
    return bool(tokens)


_CITY_PREPOSITIONAL_FORMS = {
    "Москва": "Москве",
    "Санкт-Петербург": "Санкт-Петербурге",
}


def city_prepositional(city: str) -> str:
    """Предложный падеж города для текста ответа ('Очный приём только в {city_prepositional}').
    Словарь оставлен как быстрый путь без обращения к pymorphy2 для двух самых частых городов;
    для остальных — общее склонение через pymorphy2 (см. inflect_city_prepositional), с
    фолбэком на именительный, если pymorphy2 не загрузился."""

    known_form = _CITY_PREPOSITIONAL_FORMS.get(city)
    if known_form:
        return known_form
    return inflect_city_prepositional(city)


def discount_result(message_to_user: str) -> PolicyResult:
    """«а скидки есть?» — к администратору: условия он знает, бот их не обещает."""

    return PolicyResult(
        action=PolicyAction.CLARIFY,
        reason=PolicyReason.FAQ_QUESTION,
        confidence=0.9,
        safe_context={"force_direct_answer": True, "question_type": "discount", "message_to_user": message_to_user},
        quick_actions=["Позвать менеджера", {"label": "Записаться", "type": "message", "value": "Хочу записаться"}],
    )


def closed_session_result() -> PolicyResult:
    return PolicyResult(
        action=PolicyAction.REJECT,
        reason=PolicyReason.OUT_OF_SCOPE,
        confidence=1.0,
        safe_context={"message_to_user": "Сейчас чат недоступен."},
    )


def looks_like_answer_ignoring_booking(result: PolicyResult, booking_requested: bool) -> bool:
    if not booking_requested or result.action not in (PolicyAction.ANSWER, PolicyAction.CLARIFY):
        return False
    if not result.safe_context.get("force_direct_answer"):
        return False
    if result.safe_context.get("booking_request"):
        return False
    message_to_user = str(result.safe_context.get("message_to_user") or "")
    if not message_to_user:
        return False
    lower = message_to_user.lower()
    return "запис" not in lower and "заявк" not in lower


_EXPLANATION_FILLER_WORDS = {
    "он", "она", "оно", "они", "этот", "эта", "это", "эти", "тот", "та", "то", "те",
    "такое", "такой", "такая", "такие", "туда", "там", "тут", "здесь", "вообще",
    "пожалуйста", "можно", "подробнее", "расскажи", "расскажите", "услуга", "услугу",
    "услуги", "услуге", "процедура", "процедуру", "процедуры", "процедуре", "него",
    "нее", "неё", "ней", "нем", "нём", "этой", "этом", "эту", "этих",
    "про", "для", "при", "после", "что", "как", "где", "когда", "чем", "кем", "или",
    "если", "еще", "ещё", "тоже", "просто", "весь", "вся", "все", "всё", "ваш", "ваша",
    "ваши", "вашей", "вашу", "вас", "вам", "мне", "меня", "нам", "нас", "очень",
    "лучше", "более", "будет", "быть", "может", "нужно", "надо", "давай", "давайте",
    "хорошо", "хочу", "узнать", "понять", "можете", "подсказать", "подскажи",
}


def has_explicit_explanation_subject(message: str, contextual_service: Any = None) -> bool:
    """True, если в вопросе с EXPLANATION_KEYWORDS назван новый предмет, не сводящийся к
    текущей услуге из контекста и не являющийся анафорой («а как проходит?» / «что это?»)."""

    normalized_message = normalize_text(message)
    if not normalized_message:
        return False
    if contextual_service is not None and service_named_in(normalized_message, contextual_service):
        return False
    remainder = normalized_message
    for keyword in sorted(EXPLANATION_KEYWORDS, key=len, reverse=True):
        if keyword in remainder:
            remainder = remainder.replace(keyword, " ")
    return any(len(token) >= 3 and token not in _EXPLANATION_FILLER_WORDS for token in remainder.split())


def faq_article_result(
    article_matches: list[dict[str, object]],
    knowledge_base: KnowledgeBase,
    confidence: float,
    quick_actions: list[Any],
) -> PolicyResult:
    return PolicyResult(
        action=PolicyAction.ANSWER,
        reason=PolicyReason.FAQ_QUESTION,
        confidence=confidence,
        safe_context={
            "article_context": article_matches,
            "question_type": "faq_question",
            "domain_profile": knowledge_base.domain_profile,
            "phrasebook": getattr(knowledge_base, "phrasebook", {}),
        },
        quick_actions=quick_actions,
    )


_IDIOMATIC_BY_ADDRESS_RE = re.compile(r"\b(?:не\s+)?по\s+адресу\b")
_PHYSICAL_BY_ADDRESS_RE = re.compile(
    r"\bпо\s+адресу\s+(?:клиник\w*|центр\w*|филиал\w*|офис\w*|салон\w*|вы|располож\w*|наход\w*)\b"
)


def strip_idiomatic_address_phrases(normalized_message: str) -> str:
    """Убирает идиому «(не) по адресу» (в смысле «туда ли пишу»), не трогая вопросы о физическом адресе."""

    if not _IDIOMATIC_BY_ADDRESS_RE.search(normalized_message) or _PHYSICAL_BY_ADDRESS_RE.search(normalized_message):
        return normalized_message
    return re.sub(r"\s+", " ", _IDIOMATIC_BY_ADDRESS_RE.sub(" ", normalized_message)).strip()


def extract_booking_time_mention(message: str, phone: str | None = None) -> str:
    """Извлекает дату/время записи из текста сообщения, предварительно вырезая номер телефона."""

    cleaned = PHONE_PATTERN.sub(" ", str(message or ""))
    if phone:
        cleaned = cleaned.replace(phone, " ").replace(phone.removeprefix("+"), " ")
    time_mentions = BOOKING_TIME_MENTION_PATTERN.findall(normalize_text(cleaned))
    if not time_mentions:
        return ""
    return re.sub(r"(\d{1,2}) (\d{2})\b", r"\1:\2", " ".join(time_mentions)).strip()


def _match_term_indices(term_tokens: list[str], query_tokens: list[str], used: list[bool]) -> list[int] | None:
    matched: list[int] = []
    temp_used = list(used)
    for term_token in term_tokens:
        found_idx = None
        for idx, query_token in enumerate(query_tokens):
            if temp_used[idx]:
                continue
            is_match = query_token == term_token if len(term_token) <= 3 else _token_prefix_match(term_token, query_token)
            if is_match:
                found_idx = idx
                break
        if found_idx is None:
            return None
        temp_used[found_idx] = True
        matched.append(found_idx)
    return matched


def find_matched_services(message: str, knowledge_base: KnowledgeBase) -> list[Any]:
    """Находит все непересекающиеся услуги из каталога, явно упомянутые в сообщении."""

    query_tokens = [token for token in normalize_text(message).split() if token]
    if not query_tokens:
        return []
    candidates: list[tuple[int, int, Any, list[str]]] = []
    for service in knowledge_base.services:
        for raw_term in [service.name, *(getattr(service, "synonyms", None) or [])]:
            normalized_term = normalize_text(str(raw_term or ""))
            term_tokens = [token for token in normalized_term.split() if token]
            if term_tokens:
                candidates.append((len(term_tokens), len(normalized_term), service, term_tokens))
    candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)

    used = [False] * len(query_tokens)
    seen_ids: set[str] = set()
    found: list[tuple[int, Any]] = []
    for _, _, service, term_tokens in candidates:
        if service.id in seen_ids:
            continue
        indices = _match_term_indices(term_tokens, query_tokens, used)
        if indices is None:
            continue
        for idx in indices:
            used[idx] = True
        seen_ids.add(service.id)
        found.append((min(indices), service))
    found.sort(key=lambda item: item[0])
    return [service for _, service in found]


def multi_service_price_result(
    services: list[Any], knowledge_base: KnowledgeBase, confidence: float
) -> PolicyResult:
    """Формирует ответ с ценами сразу по нескольким услугам, упомянутым в одном вопросе."""

    lines: list[str] = []
    for service in services:
        price = knowledge_base.find_price_by_service_id(service.id)
        price_text = price.price_text.replace(" ₽", "\u00a0₽") if price and price.price_text else "стоимость уточнит менеджер"
        lines.append(f"• {service.name} — {price_text}")
    body = "Стоимость интересующих услуг:\n" + "\n".join(lines)
    if not all(is_consultation_only_service(service) for service in services):
        disclaimer = phrasebook_value_to_text(knowledge_base.phrasebook.get("price_disclaimer"), "")
        if disclaimer:
            body = f"{body}\n\n{disclaimer}"
    return PolicyResult(
        action=PolicyAction.ANSWER,
        reason=PolicyReason.PRICE_QUESTION,
        service_id=None,
        confidence=confidence,
        safe_context={
            "force_direct_answer": True,
            "question_type": "price_overview",
            "message_to_user": body,
        },
        quick_actions=["Записаться", "Позвать менеджера"],
    )
