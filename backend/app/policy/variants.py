"""контекстный поиск вариантов внутри уже выбранной услуги."""

from __future__ import annotations

import re
from os.path import commonprefix
from typing import Any

from ..knowledge import _token_prefix_match, normalize_text


VARIANT_LIST_KEYWORDS = {
    "какие зоны",
    "какие есть зоны",
    "зоны",
    "зона",
    "варианты",
    "какие варианты",
    "позиции",
    "какие позиции",
    "области",
    "какие области",
}
VARIANT_LIST_PHRASE_KEYWORDS = {keyword for keyword in VARIANT_LIST_KEYWORDS if " " in keyword}
VARIANT_LIST_TOKEN_KEYWORDS = {keyword for keyword in VARIANT_LIST_KEYWORDS if " " not in keyword}

QUERY_STOP_TOKENS = {
    "а",
    "и",
    "или",
    "по",
    "про",
    "на",
    "в",
    "во",
    "к",
    "о",
    "с",
    "у",
    "я",
    "для",
    "есть",
    "можно",
    "какие",
    "какая",
    "какой",
    "какое",
    "вариант",
    "варианты",
    "зона",
    "зоны",
    "позиция",
    "позиции",
}

STEM_ENDINGS = (
    "ами",
    "ями",
    "ого",
    "ему",
    "ыми",
    "ими",
    "ах",
    "ях",
    "ов",
    "ев",
    "ей",
    "ой",
    "ом",
    "ем",
    "ая",
    "яя",
    "ое",
    "ее",
    "ые",
    "ие",
    "а",
    "я",
    "ы",
    "и",
    "е",
    "у",
    "ю",
    # Живой баг (нагрузочный тест, 2026-08-25): "о" тут не хватало — "лицо" (им.п., окончание
    # ни на одну из перечисленных букв) не сводилось к тому же стему, что "лица"/"лицу"/"лицом"
    # (все режутся до "лиц"), хотя это одно и то же слово. Частое окончание существительных
    # ср. рода (лицо, плечо, ухо, молоко) — без него "MicroLaserPeel - лицо" (вариант) и
    # "хочу лица" (запрос) никогда не пересекались как одно слово.
    "о",
)

# Живой баг (нагрузочный тест, 2026-08-25): визуально неотличимые Т/T встречаются как коды
# зон в РАЗНЫХ услугах каталога с РАЗНЫМ алфавитом (Лазерный пилинг — кириллица "Т", Forever
# Clear — латиница "T") — естественный кириллический ввод не матчил услуги с латинской "T" в
# каталоге, и наоборот. Однобуквенный токен почти наверняка код зоны, не настоящее слово —
# безопасно сворачивать в канонический (кириллический) вид. Отдельная, узкая таблица, НЕ
# общая с knowledge.py — та секьюрити-критичная (self-harm keyword evasion) и намеренно не
# трогает чистые латинские токены целиком, это другой, более узкий случай (только 1 буква).
_SINGLE_LETTER_LATIN_TO_CYRILLIC = str.maketrans({"t": "т"})


def is_variant_list_question(message: str) -> bool:
    normalized = normalize_text(message)
    if any(keyword in normalized for keyword in VARIANT_LIST_PHRASE_KEYWORDS):
        return True
    return bool(set(_tokens(message)) & VARIANT_LIST_TOKEN_KEYWORDS)


def variant_label(service, variant: dict[str, Any]) -> str:
    name = str(variant.get("name") or "").strip()
    if not name:
        return ""

    service_name = str(getattr(service, "name", "") or "").strip()
    if service_name and name.casefold().startswith(service_name.casefold()):
        label = name[len(service_name) :].strip(" -–—:()")
        if label:
            return label

    parts = re.split(r"\s[-–—]\s", name, maxsplit=1)
    if len(parts) == 2 and parts[1].strip():
        return parts[1].strip()
    return name


def variant_price_line(service, variant: dict[str, Any]) -> str:
    label = variant_label(service, variant)
    price_text = str(variant.get("price_text") or "").strip().replace(" ₽", "\u00a0₽")
    return f"{label} — {price_text}" if price_text else label


def variant_list_labels(service, *, limit: int = 8) -> list[str]:
    labels: list[str] = []
    for variant in getattr(service, "variants", []) or []:
        if not isinstance(variant, dict):
            continue
        label = variant_label(service, variant)
        if label:
            labels.append(label)
        if len(labels) >= limit:
            break
    return labels


def _stem(token: str) -> str:
    if len(token) == 1:
        return token.translate(_SINGLE_LETTER_LATIN_TO_CYRILLIC)
    if len(token) <= 3:
        return token
    for ending in STEM_ENDINGS:
        if token.endswith(ending) and len(token) - len(ending) >= 3:
            return token[: -len(ending)]
    return token


def _tokens(value: str) -> list[str]:
    return [token for token in normalize_text(value).split() if token]


def _service_stems(service) -> set[str]:
    values = [getattr(service, "name", ""), getattr(service, "category", "")]
    values.extend(getattr(service, "synonyms", []) or [])
    return {_stem(token) for value in values for token in _tokens(str(value))}


def _is_significant_token(token: str) -> bool:
    # Живой баг (нагрузочный тест, 2026-08-25): "Т зона"/"Т-зона" — реальный, часто
    # встречающийся косметологический термин (9 вариантов в каталоге разных услуг), но
    # однобуквенный код зоны ("Т"/"T") раньше отсекался порогом len>=3 целиком, оставляя
    # query_stems пустым ("зона" и так в стоп-словах). Разрешаем ИМЕННО однобуквенные токены
    # (не двухбуквенные — "до"/"от"/"не" и т.п. остаются отфильтрованы длиной, как раньше),
    # раз QUERY_STOP_TOKENS теперь покрывает все однобуквенные русские предлоги/частицы
    # (а/и/в/к/о/с/у/я) — без этого "т" из "Т зона" было бы неотличимо от них.
    return len(token) >= 3 or len(token) == 1


def _query_stems(message: str) -> set[str]:
    return {
        _stem(token)
        for token in _tokens(message)
        if _is_significant_token(token) and token not in QUERY_STOP_TOKENS
    }


def _variant_raw_stems(service, variant: dict[str, Any]) -> set[str]:
    label = variant_label(service, variant)
    name = str(variant.get("name") or "")
    return {
        _stem(token)
        for token in _tokens(f"{label} {name}")
        if _is_significant_token(token) and token not in QUERY_STOP_TOKENS
    }


def _common_variant_stems(service, variants: list[dict[str, Any]]) -> set[str]:
    """Стемы, встречающиеся у БОЛЬШИНСТВА вариантов услуги — не несут различительной силы
    между ними. Живой баг (нагрузочный тест, 2026-08-25): "MicroLaserPeel" — бренд ВНУТРИ
    имени каждого варианта Лазерного пилинга, не самой услуги, поэтому _service_stems его не
    ловил. Запрос "microlaserpeel внешняя сторона плеча" из-за этого матчил ВСЕ варианты
    (бренд пересекался с каждым), а не сужал до конкретных — без бренда та же фраза сужала
    правильно. Порог именно "больше половины", не строгое пересечение по ВСЕМ вариантам —
    у Лазерного пилинга реально 12 из 13 вариантов "MicroLaserPeel", один "NanoLaserPeel"
    (другой бренд той же услуги), так что 100%-е пересечение его вообще не находило. Тут не
    важно, откуда взялось общее слово (бренд, аппарат, что угодно повторяющееся) — если оно
    есть почти у каждого варианта, оно не помогает различить их."""

    variant_dicts = [variant for variant in variants if isinstance(variant, dict)]
    if len(variant_dicts) < 2:
        return set()
    counts: dict[str, int] = {}
    for variant in variant_dicts:
        for stem in _variant_raw_stems(service, variant):
            counts[stem] = counts.get(stem, 0) + 1
    threshold = len(variant_dicts) / 2
    return {stem for stem, count in counts.items() if count > threshold}


def _same_word(left: str, right: str) -> bool:
    """одно слово в другой форме: «подмышек» ~ «подмышечные», «кислотный» ~ «кислот».
    Шести общих букв мало: «подбор» — начало «подбородка», но это другое слово."""

    if left == right:
        return True
    short, long = sorted((left, right), key=len)
    if long.startswith(short) and len(short) >= 6 and len(long) - len(short) <= 3:
        return True
    return len(commonprefix((left, right))) >= 7


def _variant_stems(service, variant: dict[str, Any], *, exclude: set[str] = frozenset()) -> set[str]:
    service_stems = _service_stems(service)
    # слова самой услуги не отличают её варианты друг от друга — и в другой форме тоже:
    # «удаление новообразований» не должно совпасть с «…новообразования кожи до 0,5 см»
    return {
        stem
        for stem in _variant_raw_stems(service, variant)
        if stem not in exclude and not any(_same_word(stem, own) for own in service_stems)
    }


def find_variant_matches(service, message: str, *, limit: int = 5) -> list[dict[str, Any]]:
    """Ищет вариант только внутри выбранной услуги, без глобального fuzzy по KB."""

    variants = getattr(service, "variants", []) or []
    if not variants:
        return []

    # Точное имя варианта в сообщении важнее нечёткого совпадения по стемам: короткие
    # уточнения вроде "Т зона" после стемминга дают пустой набор слов (однобуквенный
    # токен и "зона" как общий стоп-токен отфильтровываются), поэтому их иначе не найти,
    # даже если пользователь дословно скопировал название варианта из ответа бота.
    normalized_message = normalize_text(message)
    exact_matches = [
        (variant, normalized_name)
        for variant in variants
        if isinstance(variant, dict)
        and (normalized_name := normalize_text(str(variant.get("name") or "")))
        and normalized_name in normalized_message
    ]
    if exact_matches:
        # Более длинное имя — более специфичное совпадение: короткое имя может быть
        # подстрокой более длинного ("Механическая чистка лица" входит в
        # "Механическая чистка лица ( Т зона )"), а не отдельным независимым вариантом.
        longest = max(len(name) for _, name in exact_matches)
        return [variant for variant, name in exact_matches if len(name) == longest][:limit]

    query_stems = _query_stems(message)
    if not query_stems:
        return []

    # Живой баг (нагрузочный тест, 2026-08-25): "хоть одно слово совпало" не умеет сужать при
    # уточнении — "belotero balance с лидокаином" давал 4 варианта вместо 1 ("лидокаин" сам
    # по себе пересекается с лидокаиновыми вариантами ДРУГИХ брендов), "глубокое бикини
    # мужское" давал 5 вместо 1 (более длинное уточнение расширяло совпадения, а не сужало).
    # Ранжируем по КОЛИЧЕСТВУ пересечённых стемов — оставляем только вариант(ы) с максимумом,
    # не просто любой с пересечением ≥1. У точного варианта "Belotero Balance с Лидокаином"
    # пересечётся 3 слова (бренд+линейка+лидокаин), у чужого бренда с лидокаином — только 1
    # ("лидокаин") — 3 > 1, выигрывает точный. Ничья на максимуме (как раньше у "внешняя
    # сторона плеча" — 1/2 зоны, оба по 3 слова, или "лицо" — оба бренда по 1 слову) по-прежнему
    # возвращает все варианты с ничьей — уже проверенное поведение не меняется.
    common_stems = _common_variant_stems(service, variants)
    scored: list[tuple[int, dict[str, Any]]] = []
    for variant in variants:
        if not isinstance(variant, dict):
            continue
        stems = _variant_stems(service, variant, exclude=common_stems)
        # «подмышек» и «подмышечные» после обрезки окончаний дают разные основы
        overlap = sum(1 for stem in stems if any(_same_word(stem, query) for query in query_stems))
        if overlap > 0:
            scored.append((overlap, variant))

    if not scored:
        return []
    best_score = max(score for score, _ in scored)
    return [variant for score, variant in scored if score == best_score][:limit]


def should_stay_in_service_context(service, message: str) -> bool:
    """Живой баг (нагрузочный тест, 2026-08-25): свежая локальная классификация,
    называющая ДРУГУЮ услугу, раньше ВСЕГДА побеждала контекст — "пилинг лица" внутри
    диалога про "Лазерный пилинг" переключало на услугу "Пилинги" (слово "пилинг" уверенно
    матчит её по имени), хотя "лица" уже успешно матчился как вариант ВНУТРИ текущей услуги
    ("лицо") этим же диалогом чуть раньше.

    Наивная замена приоритета (сначала пробовать текущую услугу) сломала бы ОБРАТНЫЙ, куда
    более частый случай — реальное переключение темы: "а сколько стоит чистка лица" в
    контексте того же "Лазерный пилинг" тоже находит вариант "лицо" по стему "лиц" (общее
    слово для зон/частей тела встречается почти в любой услуге), но это НАСТОЯЩАЯ смена
    темы, застревать в старом контексте тут нельзя.

    Различие — упоминает ли сообщение САМУ текущую услугу (её имя/категорию/синонимы), не
    просто какой-то её вариант: "пилинг" ⊂ "Лазерный ПИЛИНГ" (пересечение с _service_stems),
    "чистка" не пересекается с "Лазерный пилинг" вообще. Остаться в контексте — только когда
    ОБА признака есть: пересечение с идентичностью услуги И реальный матч варианта."""

    if service is None:
        return False
    if not (_query_stems(message) & _service_stems(service)):
        return False
    return bool(find_variant_matches(service, message, limit=1))


def service_named_in(normalized_message: str, service) -> bool:
    """название или синоним услуги действительно есть в сообщении, а не подставлены из контекста."""

    message_tokens = [token for token in normalized_message.split() if len(token) > 2]
    for term in [service.name, *(getattr(service, "synonyms", None) or [])]:
        term_tokens = [token for token in normalize_text(str(term)).split() if len(token) > 2]
        if any(_token_prefix_match(left, right) for left in message_tokens for right in term_tokens):
            return True
    return False
