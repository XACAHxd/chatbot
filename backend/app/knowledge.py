"""загрузка базы знаний и вспомогательные функции для поиска."""

from __future__ import annotations

import hashlib
import json
import logging
import random
import re
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Optional
from urllib.parse import urlparse

import yaml

from . import config_overrides
from .editable_texts import EDITABLE_TEXTS
from .models import ArticleServiceMapEntry, CompanyConfig, PriceEntry, QuickFaqItem, Service
from .services.rag_search import rag_corpus_dir, rag_corpus_status


logger = logging.getLogger(__name__)
CLIENT_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]+$")
KB_REQUIRED_FILES = ("company.yaml", "services.json", "prices.json", "faq.md")
RAG_CORPUS_NONE = "none"
PhrasebookValue = str | list[str]
DEFAULT_WIDGET_FEATURES = {
    "operator": True,
    "lead_capture": True,
    "analytics": False,
    "voice_input": True,
}
DEFAULT_WIDGET_CONFIG = {
    "primary_color": "#1F7A5C",
    "button_color": "#1F7A5C",
    "header_title": "Чат с поддержкой",
    "header_subtitle": "Подскажем по услугам и ценам",
    "position": "bottom-right",
    "avatar_emoji": "💬",
    # подпись над ответами бота; человеком не притворяемся, но и «AI» не выпячиваем
    "assistant_label": "Ассистент",
    # "show" — кнопка «с ИИ» в шапке с пояснением; по умолчанию скрыта
    "ai_badge": "",
    # рамка карточки «Записаться на приём» на стартовом экране, #RGB или #RRGGBB; пусто — без рамки
    "booking_highlight_color": "",
    # "on" — запись карточкой (день + номер) и кнопка «Записаться» у поля ввода; пусто — как раньше
    "quick_booking": "on",
    "idle_reminder": "on",
    "idle_reminder_seconds": "90",
    "idle_reminder_text": "Если удобнее, можем сами перезвонить и ответить на вопросы.",
    "launcher_label": "Задать вопрос",
    "status_online": "на связи",
    "input_placeholder": "Напишите вопрос…",
    "operator_label": "Специалист",
}
HEX_COLOR_PATTERN = re.compile(r"^#(?:[0-9A-Fa-f]{3}|[0-9A-Fa-f]{6})$")
# для этих полей пустая строка — осмысленное «выключить», а не «не задано»
WIDGET_KEYS_EMPTY_MEANS_OFF = {"ai_badge", "booking_highlight_color", "quick_booking", "idle_reminder"}
DEFAULT_DOMAIN_PROFILE = {
    "type": "generic",
    "safety_level": "normal",
    "regulated_escalation": "soft",
    "regulated_lead_mode": "flagged",
    "restricted_advice": [],
    "hard_block_topics": [
        "self_harm",
        "illegal_requests",
        "prompt_injection",
    ],
    "escalation_policy": {
        "unknown_service": "clarify_or_operator",
        "complaint": "operator",
        "custom_price": "operator",
        "booking": "lead_then_operator",
    },
}
DEFAULT_PHRASEBOOK = {
    "company_noun": "компания",
    # rosh_import_demo уже задаёт своё ("медицинский центр") — дефолт нужен только для
    # клиентов, которые этот ключ не переопределяют (иначе company_overview падает на пустую
    # строку). До company_overview (2026-08-28) этот ключ нигде в коде не читался.
    "company_type": "компания",
    "service_word": "услуга",
    "operator_label": "менеджер",
    "booking_word": "заявка",
    "greeting": [
        "Здравствуйте! Я AI-консультант компании. Подскажу по услугам, ценам и записи.",
        "Добрый день! Я на связи — спрашивайте про услуги, цены или запись, помогу разобраться.",
        "Привет! Я консультант компании — расскажу про услуги и цены, помогу с записью.",
    ],
    "price_disclaimer": (
        "Это предварительная стоимость. Точную схему и цену определит врач на консультации — "
        "без неё процедуру не проводим."
    ),
    "booking_bridge": "Записаться тоже можно — оставьте телефон и удобное время, менеджер подтвердит.",
    "unknown_service": [
        "В доступных мне данных подтверждения по этой услуге не нашёл — уточнить у менеджера или показать похожие варианты?",
        "Такого конкретно в прайсе не увидел, но по этой теме могут быть похожие процедуры. Показать список или спросить менеджера?",
        "У меня сейчас нет надёжных данных по этому вопросу. Могу показать актуальные услуги или подключить менеджера.",
    ],
    "unknown_service_named": [
        "«{service}» у нас не значится, но по этой теме могут быть похожие варианты. Показать?",
        "Конкретно «{service}» не нашёл в прайсе — могу показать похожие процедуры или подключить менеджера.",
        "По запросу «{service}» подтверждения в данных нет. Показать актуальные услуги или передать менеджеру?",
    ],
    "off_topic": [
        "Такое подскажу не я — здесь помогу с услугами, ценами и записью. Что из этого интересует?",
        "Тут я не сориентирую, а вот по услугам, ценам, записи и контактам — пожалуйста. Что подсказать?",
        "Это не по моей части. Могу показать услуги центра или подключить менеджера.",
    ],
    "off_topic_body_redirect": [
        "Это не совсем наш профиль напрямую, но если хотите — можем предложить консультацию, там подскажут точнее.",
        "Такое мы обычно не ведём сами, но могу передать вопрос менеджеру или предложить консультацию специалиста.",
        "Это скорее не к нам, но если удобно — предложу консультацию, чтобы не гадать заочно.",
    ],
    "off_topic_body_redirect_repeat": "Как и раньше — это не совсем наш профиль. Если понадобится помощь, я на связи.",
    "session_closed": "Диалог завершён. Чтобы продолжить, начните новый чат.",
    "lab_tests_available": [
        "Да, сдать анализы у нас можно. Точный список и как записаться подскажет менеджер.",
        "Да, такая возможность есть. Уточните у менеджера, какие анализы нужны и как записаться.",
    ],
    "contact_prompt": "Оставьте имя и телефон, и менеджер сможет связаться с вами позже.",
    "booking_when_prompt": "Когда вам удобно?",
    "booking_when_today": "Проверим возможность записи сегодня. Оставьте номер телефона — менеджер свяжется с вами и подтвердит время.",
    # и до открытия, и после закрытия: «уже закрыты» в 8 утра было бы неправдой
    "booking_when_today_closed": (
        "Сейчас мы не работаем. Оставьте номер телефона — менеджер свяжется с вами, как только откроемся, "
        "и подберёт ближайшее время."
    ),
    "booking_when_tomorrow": "Хорошо, подберём время на завтра. Оставьте номер телефона — менеджер предложит варианты.",
    "booking_when_later": "Хорошо, подберём удобное время в ближайшие дни. Оставьте номер телефона — менеджер предложит варианты.",
    "booking_phone_prompt": "Оставьте, пожалуйста, номер телефона — менеджер свяжется с вами и подтвердит время.",
    # телефон клиники дописывается в коде, если он есть
    "booking_change_prompt": (
        "Отменить или перенести запись поможет менеджер. Оставьте, пожалуйста, номер телефона, на который "
        "вы записаны, — он найдёт вашу запись и свяжется с вами."
    ),
    "booking_change_success": "Спасибо. Передали менеджеру — он найдёт вашу запись и свяжется с вами.",
    "booking_change_known_phone": (
        "Спасибо. Передали менеджеру — он свяжется с вами по номеру, который вы оставили. "
        "Если запись на другой номер — напишите его."
    ),
    "booking_contact_prompt": (
        "Чтобы оставить заявку, напишите имя, телефон и удобное время. Напомню: перед "
        "процедурой всегда нужна консультация врача — с неё и начнём, а менеджер подтвердит детали."
    ),
    # Та же просьба, но когда бронируемая услуга — САМА консультация (is_consultation_only_service):
    # напоминание "перед процедурой нужна консультация" тут звучало бы как масло масляное.
    "booking_contact_prompt_no_consultation": (
        "Чтобы оставить заявку, напишите имя, телефон и удобное время. Мы передадим заявку, "
        "а менеджер подтвердит детали."
    ),
    # Живой баг (аудит §2026-08-22, "Ниже"): "он увидит историю" не даёт обязательства
    # связаться — слабее, чем complaint_escalation ("свяжется с вами в ближайшее время") для
    # по сути того же хэндоффа. Выравниваем формулировку.
    "handoff_message": "Передаю диалог менеджеру — он свяжется с вами в ближайшее время. Можете дописать детали, он увидит историю.",
    # 2026-08-28, требование клиента (TSK-02): ночью/в закрытые часы честно предупреждаем,
    # что оператор недоступен, вместо "свяжется в ближайшее время" — и сразу просим контакт,
    # не оставляя клиента ждать несуществующего ответа. {working_hours} — тот же текст, что и
    # везде, подтягивается автоматически, если часы работы поменяются.
    # нет связи с Telegram, карточка оператору не ушла; телефон клиники дописывается в коде, если он есть
    "operator_unreachable": (
        "Не получилось сразу связаться с менеджером. Оставьте, пожалуйста, номер телефона — "
        "перезвоним, как только сможем."
    ),
    "operator_after_hours": (
        "Сейчас администратор не на связи — нерабочее время (часы работы: {working_hours}). "
        "Оставьте номер — перезвоним в рабочее время. А пока могу подсказать по услугам и ценам."
    ),
    # §5 скрипта: жалоба на сервис/врача/результат, возврат денег/договор/юридика, угроза
    # отзывом — сразу передаём живому администратору, без попыток бота самому урегулировать.
    "complaint_escalation": (
        "Это важный вопрос, и по нему лучше сразу поговорить с администратором клиники — "
        "передаю ваш диалог коллеге, он свяжется с вами в ближайшее время."
    ),
    # ночью «в ближайшее время» — неправда: человек ждёт ответа до утра и не знает почему
    "complaint_escalation_after_hours": (
        "Это важный вопрос, и по нему лучше сразу поговорить с администратором клиники — "
        "передаю ваш диалог коллеге. Сейчас нерабочее время: администратор ответит в часы работы ({working_hours})."
    ),
    # Живой баг (демо-тестирование, 2026-08-24): раньше такие сообщения получали шаблон
    # regulated_advice ("подключить менеджера?") — без какой-либо реальной помощи. Тон —
    # тёплый, не роботический; номер горячей линии клиент подтвердил сам (8-800-2000-122,
    # телефон доверия). Обязательно передаём оператору (TRANSFER_OPERATOR) — не только
    # даём номер, живой человек тоже должен увидеть сообщение.
    "self_harm_crisis": (
        "Мне важно, что вы сейчас чувствуете, и я хочу, чтобы рядом был кто-то, кто может "
        "по-настоящему помочь. Пожалуйста, позвоните на бесплатный круглосуточный Телефон "
        "доверия: 8-800-2000-122 — там ответят прямо сейчас. Я также передаю ваше сообщение "
        "администратору клиники."
    ),
    # Живой баг (аудит §2026-08-22): пока сессия WAITING_OPERATOR, бот отвечал буквально
    # пустой строкой на ЛЮБОЕ сообщение, кроме контактных данных — включая жалобы/угрозы
    # отзывом. complaint_escalation текст тут не годится дословно (он про САМ момент передачи
    # "передаю диалог коллеге" — а тут человек уже передан и ждёт), нужен отдельный текст
    # именно про "уже в очереди, не молчим".
    "waiting_operator_complaint_ack": (
        "Понимаю, ситуация неприятная. Ваше сообщение видит администратор вместе со всей "
        "историей переписки — он ответит вам в ближайшее время."
    ),
    "waiting_operator_ack": (
        "Ваше сообщение получено. Администратор уже подключается к диалогу и скоро ответит."
    ),
    # Живой баг (ручное тестирование пользователем, 2026-08-26): если оператор не подключился
    # 5+ минут, клиент раньше просто застревал на waiting_operator_ack без выхода. Оффер —
    # ровно один раз за сессию (см. Session.operator_return_offered), чтобы не пинг-понговать.
    "operator_wait_timeout_offer": (
        "Оператор пока не подключился — хотите, чтобы пока помог я, или подождём ещё?"
    ),
    "operator_return_confirmed": "Хорошо, продолжаем здесь. Что вас интересует?",
    "bot_identity_confirm": [
        # Живой баг (ручное тестирование пользователем, 2026-08-26): фраза одна на ЛЮБОЙ
        # вопрос про личность бота — и на да/нет-вопрос ("ты бот?"), и на открытый ("ты
        # кто?"). "Да," в начале звучит нормально для первого, но нелепо для второго ("ты
        # кто? — Да, ..."). Без "Да," фраза работает одинаково хорошо в обоих случаях.
        "С вами общается AI-ассистент компании. Подскажу по услугам, ценам и записи — если нужен живой человек, могу подключить менеджера.",
        "Отвечает AI-ассистент, не живой человек. Могу помочь с услугами, ценами и записью, а менеджера подключу по запросу.",
    ],
    "operator_soft_offer": "Могу попробовать помочь здесь — опишите, что вас интересует. Или сразу соединю с менеджером.",
    # Живой баг (ручное тестирование пользователем, 2026-08-26): после operator_soft_offer
    # ответ вроде "сначала спрошу тут" (без конкретного вопроса, просто "продолжаю в чате")
    # раньше падал в общий off_topic-шаблон ("Тут я не сориентирую...") — нелепо звучит как
    # ответ на несуществующий "вопрос", раз пользователь ничего конкретного ещё не спросил.
    "operator_offer_declined_continue": "Хорошо, слушаю — что вас интересует?",
    # Клиент недоволен/уходит (FRUSTRATION_LEAVING_KEYWORDS) — не "слушаю", а извинение и контакт.
    # Вопрос про цикл/зачатие, на который в базе нет ответа (REPRODUCTIVE_HEALTH_KEYWORDS) — вместо
    # пустого "услуга, цена или запись?". Без цены/названия услуги: клиент-специфика ниже —
    # кнопка консультации показывает услугу, цену уточняют отдельно.
    "health_question_referral": (
        "Такие вопросы лучше обсуждать с врачом — по переписке точно не подскажу. "
        "Могу записать вас на консультацию или передать вопрос менеджеру."
    ),
    "frustration_recovery": (
        "Извините, что не получилось помочь сразу. Оставьте, пожалуйста, телефон — менеджер "
        "свяжется с вами и ответит на ваш вопрос лично."
    ),
    # Живой баг (аудит §2026-08-22, F-13): "возможно есть удалённый формат консультации для
    # вашего случая" — ничем не подтверждённое обещание (клиника только очно, ни в услугах,
    # ни в конфиге клиента нет ни одного упоминания дистанционного/онлайн-приёма), которое
    # к тому же было захардкожено одной строкой без вариативности — 3 разных сообщения в
    # одной сессии получали дословно один и тот же текст. {city} — подставляется город клиники.
    "location_mismatch_offer": [
        "Очный приём только в {city}. Уточните, пожалуйста, у менеджера, какой формат записи подойдёт в вашем случае.",
        "Приём в {city} проходит только очно. Могу подключить менеджера — он подскажет, что можно сделать в вашей ситуации.",
        "У нас очный приём, клиника в {city}. Подскажите менеджеру ваш случай — он сориентирует по формату записи.",
    ],
    "regulated_soft_offer": [
        (
            "Это важный вопрос, и его лучше обсудить со специалистом, не по переписке. "
            "Подключить сейчас, или если срочно — звоните нам напрямую или в скорую (103)?"
        ),
        (
            "Понимаю, здесь нужен специалист, а не мои догадки по переписке. "
            "Оставить контакт, подключить менеджера сейчас, или при срочности звоните нам напрямую либо в скорую (103)?"
        ),
        (
            "Такое лучше оценит специалист очно. "
            "Передать вопрос менеджеру или помочь оставить контакт? Если срочно — звоните нам напрямую или в скорую (103)."
        ),
    ],
    # Тот же soft-offer, но для бытовых вопросов ("а больно?", "это нормально?") без реально
    # острых сигналов — см. escalation_urgency в policy/_medical_referral_result. Без "скорая
    # (103)": этот номер уместен для действительно острых ситуаций, не для вопроса про укол.
    "regulated_soft_offer_calm": [
        (
            "Заочно тут лучше не гадать — точнее подскажет специалист. "
            "Подключить менеджера сейчас, или оставите контакт?"
        ),
        (
            "Такие детали лучше уточнить у специалиста, а не по переписке. "
            "Могу подключить менеджера сейчас или взять ваш контакт."
        ),
        (
            "Это стоит обсудить со специалистом напрямую. "
            "Передать вопрос менеджеру или помочь оставить контакт?"
        ),
    ],
    # Живой баг (ручное тестирование, 2026-08-29): те же 2 варианта выше, но для нерабочих
    # часов — "могу подключить сейчас" не говорим, когда физически некому ответить (та же
    # честность, что и operator_after_hours). 103 остаётся в urgent-варианте: это реальная
    # круглосуточная линия, не зависит от часов работы клиники.
    # ответ «какие услуги и сколько стоят»: заголовок списка, заголовок полного прайса и строка после
    "price_overview_heading": "Популярные направления и цены:",
    "price_overview_all_heading": "Цены на услуги:",
    "price_overview_footer": "Итоговая сумма зависит от деталей. Записать вас на консультацию?",
    # приглашение у кнопки чата под страницу, когда у страницы нет своего текста
    "teaser_gynecology": "Вопрос к гинекологу? Запишу на консультацию",
    "teaser_consultation": "Подскажу, к какому врачу записаться и сколько стоит приём",
    "teaser_one_service": "{service}: подскажу цену и запишу",
    "teaser_several_services": "Подберу процедуру и подскажу цены",
    # без слов «скидки» и «акции»: у клиники их нет, ответ не должен намекать, что они бывают
    "discount_question": "Условия по стоимости подскажет администратор — позвать его?",
    # угроза жизни (одышка, отёк горла, потеря сознания): скорая — первой фразой, днём и ночью
    "regulated_soft_offer_emergency": (
        "Это может быть опасно — пожалуйста, не ждите ответа в чате: прямо сейчас звоните в скорую, "
        "103 (с мобильного можно 112). Когда станет легче, напишите нам — поможем с дальнейшими шагами."
    ),
    "regulated_soft_offer_after_hours_urgent": (
        "Это важный вопрос, и его лучше обсудить со специалистом. Сейчас нерабочее время "
        "(часы работы: {working_hours}) — если срочно, звоните нам напрямую или в скорую "
        "(103); если может подождать, оставьте, пожалуйста, контакт — свяжемся в начале "
        "рабочего дня."
    ),
    "regulated_soft_offer_after_hours": (
        "Заочно тут лучше не гадать — точнее подскажет специалист. Сейчас нерабочее время "
        "(часы работы: {working_hours}) — оставьте, пожалуйста, контакт, и с вами свяжутся "
        "в начале рабочего дня."
    ),
    # §3.2 скрипта: на первое сообщение с описанием симптома (не названием конкретной услуги)
    # сначала короткий уточняющий вопрос, а не сразу предложение услуги — bot не выбирает
    # процедуру за врача с первой реплики. См. policy/__init__.py::_curated_match_is_explicit_service_mention.
    "symptom_followup_question": [
        "Понимаю, это неприятно. Расскажите, пожалуйста, давно ли это началось?",
        "Спасибо, что рассказали. Подскажите — это продолжается уже давно, или началось недавно?",
        "Понимаю. Уточните, пожалуйста — вы уже проходили осмотр по этому поводу или обращаетесь впервые?",
    ],
    # §3.4 скрипта: "не понимаю, к кому мне лучше попасть" — не называем конкретную
    # специализацию врача (в данных клиники специальность заполнена только у гинеколога),
    # общая формулировка "специалист/профильный врач" остаётся честной для остальных докторов.
    "doctor_uncertain": [
        (
            "Это нормально — для этого и есть первичная консультация: специалист проведёт "
            "осмотр и, если нужно, направит к профильному врачу клиники. Начнём с записи "
            "на консультацию?"
        ),
        (
            "Такое бывает — начнём с первичной консультации, там определят, какой специалист "
            "нужен именно вам. Записать?"
        ),
        (
            "Понимаю, сориентироваться непросто. Первичная консультация как раз для этого — "
            "специалист осмотрит и направит дальше, если нужно. Хотите записаться?"
        ),
    ],
    "engagement_offer_1": (
        "Вижу, диалог уже длинный — хотите, чтобы дальше подключился администратор, "
        "или продолжим здесь?"
    ),
    "engagement_offer_2": (
        "Если удобнее — могу передать администратору краткое резюме нашего разговора, "
        "он подключится быстрее."
    ),
    "engagement_offer_3": "Ещё раз на всякий случай предложу: подключить администратора, чтобы не тянуть?",
    "engagement_continue": "Хорошо, продолжим здесь. Напишите, что хотите уточнить дальше.",
    "clarify": "Скажите, пожалуйста, что вас интересует — услуга, цена или запись? Так отвечу точнее.",
    "empty_message": "Похоже, сообщение пустое. Напишите вопрос, и я подскажу.",
    "empty_message_letters": "Не совсем понял вопрос. Можете переформулировать словами?",
    "rate_limit": "Похоже, разговор затянулся. Если остались вопросы — оставьте телефон, мы свяжемся, или попробуйте начать новый диалог.",
    "human_active_wait": "Чат передан менеджеру. Пожалуйста, дождитесь ответа.",
    "contact_cancelled": "Хорошо, контакт пока не берём. Могу подсказать по услугам, ценам или позвать менеджера, если понадоблюсь.",
    "booking_cancelled": "Хорошо, заявку пока не передаю. Могу подсказать по услугам, ценам или позвать менеджера, если понадоблюсь.",
    "general_cancelled": "Хорошо, ничего пока не делаем. Могу подсказать по услугам, ценам или позвать менеджера, если понадоблюсь.",
    "lead_success": "Спасибо. Передали ваши контакты менеджеру. С вами свяжутся для уточнения деталей.",
    "booking_success": (
        "Спасибо. Заявку передали. Напомню: перед процедурой нужна консультация врача — "
        "менеджер свяжется, чтобы согласовать время и детали."
    ),
    # Пара к booking_success — когда бронируемая услуга сама и есть консультация
    # (is_consultation_only_service), напоминание про консультацию перед процедурой лишнее.
    "booking_success_no_consultation": (
        "Спасибо. Заявку передали. С вами свяжутся, чтобы подтвердить время и детали."
    ),
    # 2026-09-23: ответ на «какой у вас телефон» / «как с вами связаться» — всё нужное, чтобы позвонить
    # или приехать. Клиент может переопределить формулировку в своём phrasebook.
    "clinic_contacts": (
        "{company_name}: телефон {phone}. Часы работы: {working_hours}. Адрес: {address}."
    ),
    "clinic_contacts_deferred": (
        "{company_name}: телефон {phone}. Часы работы: {working_hours}."
    ),
    "clinic_location": (
        "{company_name}: {city}. Адрес: {address}. Часы работы: {working_hours}. "
        "Если нужно, менеджер подскажет как добраться."
    ),
    "clinic_location_deferred": (
        "{company_name}: {city}. Часы работы: {working_hours}. "
        "Точный адрес уточнит менеджер."
    ),
    # Живой баг (2026-08-28): "расскажи о клинике" уходило в off_topic — у фиксированного
    # списка категорий классификатора нет варианта "общий вопрос о компании". Ответ строго
    # из уже проверенных структурных полей (имя/тип/город/часы работы), без выдумывания
    # содержания — тот же принцип, что и у остальных clinic_info-ответов.
    "company_overview": (
        "{company_name} — {company_type} в {city}. Часы работы: {working_hours}. "
        "Подскажу по услугам, ценам и записи — что вас интересует?"
    ),
    "doctors_from_data": "По данным центра: {doctors}. Точное расписание уточнит менеджер.",
    "doctors_deferred": (
        "Врачей по именам и профилю уточнит менеджер. "
        "Оставьте контакт — свяжемся и подскажем подходящего специалиста."
    ),
    "doctor_schedule_deferred": (
        "Центр работает: {working_hours}. "
        "Точное расписание конкретного врача уточнит менеджер."
    ),
    "doctor_schedule_from_data": "Расписание — {schedule}. Запись ведёт менеджер.",
    "fact_oms_no": "По ОМС приём не ведём, услуги доступны платно. Детали подскажет менеджер.",
    "fact_oms_yes": "Приём по ОМС возможен. Условия и документы уточнит менеджер.",
    "fact_dms_no": "По ДМС приём не ведём, услуги доступны платно. Детали подскажет менеджер.",
    "fact_dms_yes": "По ДМС приём возможен при наличии партнёрской страховой. Условия уточнит менеджер.",
    "fact_ambulance_no": (
        "Скорая помощь везёт в дежурный стационар по показаниям, не в частную клинику. "
        "По срочному вопросу уточните у менеджера."
    ),
    "fact_ambulance_yes": "Возможность доставки скорой нужно уточнить у менеджера по вашей ситуации.",
    "fact_products_no": "Продаём только услуги. По товарам или домашнему уходу детали уточнит менеджер.",
    "fact_products_yes": "Товары можно приобрести в центре. Наличие и цену уточнит менеджер.",
    "clinic_fact_deferred": [
        "По этому факту в базе нет подтверждённых данных — уточнит менеджер. Подключить его?",
        "Не нашёл подтверждения по этому вопросу в данных центра. Передать менеджеру?",
        "Чтобы не сказать неточно, этот факт уточнит менеджер. Оставить контакт?",
    ],
    "equipment_deferred": [
        "Конкретную модель аппарата уточнит менеджер — в базе нет подтверждённого названия.",
        "По оборудованию в базе нет подтверждённой модели. Уточнит менеджер — подключить?",
        "Название аппарата лучше подтвердит менеджер: в доступных данных его нет.",
    ],
    "medical_referral": [
        (
            "Это как раз то, с чем к нам часто обращаются — но точную причину и подходящий вариант "
            "определит специалист на очной консультации. Записать на консультацию?"
        ),
        (
            "Здесь важны детали, которые видно только на очной консультации — специалист посмотрит и подскажет точнее. "
            "Подключить менеджера сейчас?"
        ),
        "По переписке это безопасно не оценить — это вопрос для очной консультации специалиста. Помочь с записью?",
    ],
    "sensitive_escalate": [
        "Понимаю, тема деликатная — обсуждать её лучше лично со специалистом, не в переписке. Помочь оставить контакт?",
        "Это деликатная тема, и здесь важны детали очной консультации. Передать менеджеру?",
        "По такой деликатной теме безопаснее обсудить всё со специалистом очно. Подключить менеджера?",
    ],
    "sensitive_decline": [
        "Эту процедуру мы не проводим. Могу подсказать по другим услугам или передать менеджеру.",
        "По этой теме центр не оказывает услугу. Могу показать другие направления или подключить менеджера.",
        "Такую процедуру подтвердить не могу: в доступных данных её нет среди услуг центра. Уточнить у менеджера?",
    ],
    "efficacy_claim_deferred": (
        "Что подойдёт именно в вашем случае, определит специалист на очной консультации. "
        "Могу записать на консультацию или передать менеджеру."
    ),
    "objection_price": (
        "Понимаю, вопрос цены важен. В стоимость обычно входит осмотр специалиста и подбор "
        "варианта именно под вашу ситуацию, а не типовая схема. Рассказать подробнее, что входит, "
        "чтобы было понятно, за что вы платите?"
    ),
    "objection_hesitation": (
        "Конечно, торопиться не будем. Подскажите — смущает цена, время или хочется больше узнать "
        "о процедуре? Так я сразу отвечу на главный вопрос."
    ),
    # §3.5 скрипта: "думаю"/"посоветуюсь" именно НА ЭТАПЕ ЗАПИСИ (pending_action ==
    # BOOKING_CONTACT) — не тот же вопрос "что смущает" (objection_hesitation), а мягкая
    # альтернатива жёсткому закрытию: придержать интерес без обязательств, не настаивать.
    "booking_hesitation_hold": [
        (
            "Конечно, торопиться некуда. Могу пока зафиксировать ваш интерес без "
            "обязательств — если не подойдёт, просто отмените. Оставить контакт предварительно?"
        ),
        (
            "Понимаю, ничего страшного. Могу просто отметить, что вы интересовались, без "
            "каких-либо обязательств с вашей стороны — оставить контакт на этот случай?"
        ),
    ],
    "objection_competitor": (
        "Возможно, так и есть — компании отличаются оснащением и опытом специалистов. У нас "
        "процедуру проводит специалист, который ведёт пациента от осмотра до результата. Решение, "
        "конечно, за вами — рассказать подробнее про специалиста и процесс, чтобы было проще сравнить?"
    ),
    "objection_guarantee": (
        "Точный прогноз даёт специалист после осмотра — это честнее любых обещаний заранее, ведь "
        "каждый случай индивидуален. Специалист подберёт вариант именно под вашу ситуацию и будет "
        "сопровождать на всех этапах. Записать на консультацию, где подробно расскажут об ожидаемом результате?"
    ),
    "objection_pain_fear": (
        "Это частое беспокойство, и его стоит обсудить именно со специалистом — он расскажет про "
        "обезболивание и возможные реакции конкретно для вашей процедуры. Хотите, запишу вас на "
        "консультацию, где как раз можно всё это обсудить перед тем, как принимать решение о самой процедуре?"
    ),
    "objection_backoff": (
        "Понимаю. Не буду торопить — пришлю информацию, а вы напишите, когда будет удобно "
        "вернуться к вопросу."
    ),
    "lead_followup": "Заявку уже передали менеджеру — он уточнит удобное время и детали.",
    "lead_followup_service": (
        "Заявку уже передали менеджеру, включая интерес к услуге «{service_name}» — "
        "он уточнит удобное время и детали."
    ),
}


def _default_phrasebook() -> dict[str, PhrasebookValue]:
    return {
        key: list(value) if isinstance(value, list) else value
        for key, value in DEFAULT_PHRASEBOOK.items()
    }


def _normalize_phrasebook_value(value: object) -> PhrasebookValue | None:
    if isinstance(value, str):
        text = value.strip()
        return text or None
    if isinstance(value, list):
        items = [item.strip() for item in value if isinstance(item, str) and item.strip()]
        return items or None
    return None


def _stable_choice_index(seed: str, options_len: int) -> int:
    if options_len <= 0:
        return 0
    digest = hashlib.sha256(seed.encode("utf-8")).hexdigest()
    return int(digest, 16) % options_len


def phrasebook_value_to_text(value: object, fallback: str = "", seed: str | None = None) -> str:
    if isinstance(value, str):
        return value.strip() or fallback
    if isinstance(value, list):
        items = [item.strip() for item in value if isinstance(item, str) and item.strip()]
        if items:
            if seed:
                return items[_stable_choice_index(seed, len(items))]
            return random.choice(items)
    return fallback


def _default_domain_profile() -> dict[str, object]:
    return {
        **DEFAULT_DOMAIN_PROFILE,
        "restricted_advice": list(DEFAULT_DOMAIN_PROFILE["restricted_advice"]),
        "hard_block_topics": list(DEFAULT_DOMAIN_PROFILE["hard_block_topics"]),
        "escalation_policy": dict(DEFAULT_DOMAIN_PROFILE["escalation_policy"]),
    }


def _domain_profile_from_payload(payload: dict[str, object]) -> dict[str, object]:
    profile = _default_domain_profile()
    raw_profile = payload.get("domain_profile") if isinstance(payload, dict) else None
    if not isinstance(raw_profile, dict):
        return profile

    for key in ("type", "safety_level"):
        value = raw_profile.get(key)
        if isinstance(value, str) and value.strip():
            profile[key] = value.strip()

    regulated_escalation = raw_profile.get("regulated_escalation")
    if isinstance(regulated_escalation, str) and regulated_escalation.strip() in {"soft", "instant"}:
        profile["regulated_escalation"] = regulated_escalation.strip()

    regulated_lead_mode = raw_profile.get("regulated_lead_mode")
    if isinstance(regulated_lead_mode, str) and regulated_lead_mode.strip() in {"flagged", "normal"}:
        profile["regulated_lead_mode"] = regulated_lead_mode.strip()

    for key in ("restricted_advice", "hard_block_topics"):
        value = raw_profile.get(key)
        if isinstance(value, list):
            profile[key] = [str(item).strip() for item in value if str(item).strip()]

    escalation_policy = raw_profile.get("escalation_policy")
    if isinstance(escalation_policy, dict):
        profile["escalation_policy"] = {
            **dict(profile["escalation_policy"]),
            **{
                str(key): str(value)
                for key, value in escalation_policy.items()
                if str(key).strip() and str(value).strip()
            },
        }

    return profile


# Живой баг (демо-тестирование, 2026-08-24): "не хoчу жить" с латинской "o" (U+006F) вместо
# кириллической "о" (U+043E) — визуально неотличимо, но ни один keyword-список (включая
# SELF_HARM_KEYWORDS) не матчит: строки посимвольно разные. Сворачиваем ТОЛЬКО внутри токенов,
# где буквы реально СМЕШАНЫ (кириллица+латиница в одном слове) — обычное слово почти всегда
# целиком в одном алфавите, смесь букв внутри одного "слова" сама по себе уже подозрительна.
# Чистые латинские токены (BICOM, botox, ultrasound, английские фразы) НЕ трогаем вообще —
# иначе сломали бы все синонимы/бренды на латинице, уже полагающиеся на normalize_text сегодня.
_LATIN_TO_CYRILLIC_HOMOGLYPHS = str.maketrans(
    {"a": "а", "e": "е", "o": "о", "p": "р", "c": "с", "y": "у", "x": "х"}
)


def _has_cyrillic(token: str | None) -> bool:
    return bool(token) and any("а" <= ch <= "я" for ch in token)


def _has_latin(token: str | None) -> bool:
    return bool(token) and any("a" <= ch <= "z" for ch in token)


def _fold_mixed_script_homoglyphs(normalized: str) -> str:
    tokens = normalized.split()
    folded: list[str] = []
    for index, token in enumerate(tokens):
        if _has_cyrillic(token) and _has_latin(token):
            folded.append(token.translate(_LATIN_TO_CYRILLIC_HOMOGLYPHS))
            continue
        if len(token) == 1 and ord(token) in _LATIN_TO_CYRILLIC_HOMOGLYPHS:
            prev_token = tokens[index - 1] if index > 0 else None
            next_token = tokens[index + 1] if index + 1 < len(tokens) else None
            no_latin_neighbors = not _has_latin(prev_token) and not _has_latin(next_token)
            cyrillic_context = (
                (_has_cyrillic(prev_token) and _has_cyrillic(next_token))
                or (prev_token is None and _has_cyrillic(next_token))
            )
            if no_latin_neighbors and cyrillic_context:
                folded.append(token.translate(_LATIN_TO_CYRILLIC_HOMOGLYPHS))
                continue
        folded.append(token)
    return " ".join(folded)


def normalize_text(value: str) -> str:
    """нормализует текст для нечёткого поиска по ключевым словам."""

    normalized = value.lower().replace("ё", "е")
    normalized = re.sub(r"[^a-zа-я0-9\s]+", " ", normalized)
    normalized = re.sub(r"\s+", " ", normalized).strip()
    return _fold_mixed_script_homoglyphs(normalized)


def _tokens(value: str) -> list[str]:
    return [token for token in normalize_text(value).split() if token]


def is_consultation_only_service(service: Optional[Service]) -> bool:
    """true, если сама услуга — это консультация (а не процедура с консультацией перед ней).

    Нужно, чтобы не напоминать "перед процедурой нужна консультация врача" в ответ на
    запись именно на консультацию — иначе получается масло масляное.

    2026-08-29: было точное сравнение category == "консультации" — работает для
    rosh_import_demo (категория называется буквально так), но молча сломалось бы для
    будущего клиента с другой формулировкой ("Консультации врача", "Первичная
    консультация"). Ключ "консультац" по category ИЛИ по name ловит любую форму —
    поведение для текущего клиента не меняется (проверено: в его данных ровно одна
    услуга содержит этот корень, и это она же)."""

    if service is None:
        return False
    return "консультац" in normalize_text(service.category) or "консультац" in normalize_text(service.name)


# Живой баг (аудит §2026-08-06): "скока стоит бутокс от морщин на лбу" предлагал совсем
# нерелевантные "Биорезонансная терапия на аппарате BICOM" / "Диагностика на аппарате BICOM
# BODY CHECK" — токен "на" совпадал с "на" в названии услуги, и find_similar_services считала
# это пересечением, искусственно поднимая score до 0.62 (см. ниже), хотя совпадение чисто по
# предлогу ничего не говорит о смысловой близости. Общие предлоги/союзы исключаем из пересечения
# токенов — только у find_similar_services, где это ловит именно "смутно похожие" услуги.
_STOPWORD_TOKENS = {
    "на", "от", "в", "и", "к", "с", "до", "по", "за", "из", "у", "о", "со", "во",
    "не", "а", "но", "или", "для", "как", "что", "это", "то", "же", "ли", "бы",
}
_GENERIC_ANATOMY_PREFIXES = (
    "волос", "кож", "лиц", "тел", "голов", "рук", "ног", "спин", "живот", "глаз", "губ", "зон", "област",
)


def _is_generic_anatomy_token(token: str) -> bool:
    return token.startswith(_GENERIC_ANATOMY_PREFIXES) or token in {"шея", "шеи", "шею"}


def _significant_tokens(tokens: set[str]) -> set[str]:
    return {token for token in tokens if token not in _STOPWORD_TOKENS}


def hostname_from_origin(value: str | None) -> str | None:
    """достаёт hostname из origin/referer/domain строки."""

    if not value:
        return None

    parsed = urlparse(value)
    if parsed.hostname:
        return parsed.hostname.lower().rstrip(".")

    parsed = urlparse(f"//{value}")
    if parsed.hostname:
        return parsed.hostname.lower().rstrip(".")

    return value.split("/", 1)[0].split(":", 1)[0].lower().rstrip(".") or None


def normalize_domain(value: str) -> str:
    return (hostname_from_origin(value) or value).strip().lower().rstrip(".")


def domain_matches(hostname: str, allowed_domain: str) -> bool:
    normalized_domain = normalize_domain(allowed_domain)
    if not normalized_domain:
        return False
    return hostname == normalized_domain or hostname.endswith(f".{normalized_domain}")


def _token_prefix_match(left: str, right: str) -> bool:
    min_prefix = 6
    if min(len(left), len(right)) < min_prefix:
        return left == right
    return left[:min_prefix] == right[:min_prefix]


class KnowledgeBase:
    """загружает и опрашивает локальные файлы базы знаний."""

    def __init__(
        self,
        company: CompanyConfig,
        services: list[Service],
        prices: list[PriceEntry],
        faq_markdown: str,
        phrasebook: Optional[dict[str, PhrasebookValue]] = None,
        domain_profile: Optional[dict[str, object]] = None,
        config_payload: Optional[dict[str, object]] = None,
        article_service_map: Optional[dict[str, ArticleServiceMapEntry]] = None,
        quick_faq: Optional[list[QuickFaqItem]] = None,
        symptom_service_map: Optional[dict[str, list[str]]] = None,
    ) -> None:
        self.company = company
        self.services = services
        self.prices = prices
        self.faq_markdown = faq_markdown
        self.phrasebook = phrasebook or _default_phrasebook()
        self.domain_profile = domain_profile or _default_domain_profile()
        self.config_payload = config_payload or {}
        self.article_service_map = article_service_map or {}
        # виджет присылает только путь страницы, а в связке — полные адреса сайта
        self._article_by_path = {
            (urlparse(url).path.rstrip("/") or "/"): entry for url, entry in self.article_service_map.items()
        }
        self.quick_faq = quick_faq or []
        self._quick_faq_by_id = {item.id: item for item in self.quick_faq}
        self.symptom_service_map = symptom_service_map or {}

        self._services_by_id = {service.id: service for service in services}
        self._prices_by_service_id = {price.service_id: price for price in prices}
        self._search_index = self._build_search_index(services)

    @classmethod
    def load(cls, data_dir: Path, defaults_dir: Optional[Path] = None) -> "KnowledgeBase":
        """загружает базу знаний из локальных json/yaml-файлов."""

        company_payload: dict[str, object] = {}
        if defaults_dir is not None:
            defaults_company_path = defaults_dir / "company.yaml"
            if defaults_company_path.exists():
                company_payload.update(yaml.safe_load(defaults_company_path.read_text(encoding="utf-8")) or {})
        company_payload.update(yaml.safe_load((data_dir / "company.yaml").read_text(encoding="utf-8")) or {})
        company = CompanyConfig.model_validate(company_payload)
        services = [
            Service.model_validate(item)
            for item in json.loads((data_dir / "services.json").read_text(encoding="utf-8"))
        ]
        prices = [
            PriceEntry.model_validate(item)
            for item in json.loads((data_dir / "prices.json").read_text(encoding="utf-8"))
        ]
        faq_markdown = (data_dir / "faq.md").read_text(encoding="utf-8")
        config_path = data_dir / "config.yaml"
        config_payload = yaml.safe_load(config_path.read_text(encoding="utf-8")) if config_path.exists() else {}
        config_payload = config_payload or {}
        article_service_map = cls._load_article_service_map(data_dir)
        quick_faq = cls._load_quick_faq(data_dir)
        symptom_service_map = cls._load_symptom_service_map(data_dir)
        domain_profile = _domain_profile_from_payload(company_payload)
        return cls(
            company=company,
            services=services,
            prices=prices,
            faq_markdown=faq_markdown,
            domain_profile=domain_profile,
            config_payload=config_payload if isinstance(config_payload, dict) else {},
            article_service_map=article_service_map,
            quick_faq=quick_faq,
            symptom_service_map=symptom_service_map,
        )

    @property
    def rag_corpus(self) -> Optional[str]:
        """rag.corpus из config.yaml: None — не указан, "none" — статей нет, иначе путь к корпусу."""

        rag = self.config_payload.get("rag")
        if not isinstance(rag, dict) or "corpus" not in rag:
            return None
        value = str(rag.get("corpus") or "").strip()
        return value if value and value.lower() != RAG_CORPUS_NONE else RAG_CORPUS_NONE

    def featured_price_items(self) -> list[tuple[Service, Optional[dict[str, Any]]]]:
        """«популярные направления» для ответа про цены: prices.featured в config.yaml.

        Пункт — id услуги или {service: id, variant: id варианта}, чтобы показать конкретную позицию
        («Консультация гинеколога»). Неизвестные id пропускаются; пусто — показываем все услуги."""

        prices = self.config_payload.get("prices")
        return self._price_entries(prices.get("featured") if isinstance(prices, dict) else None)

    def price_directions(self) -> list[tuple[str, list[tuple[Service, Optional[dict[str, Any]]]]]]:
        """направления для цен («Лицо», «Лазер»…): prices.directions в config.yaml — название и пункты,
        как у featured. Направление без единой услуги из прайса пропускается."""

        prices = self.config_payload.get("prices")
        raw = prices.get("directions") if isinstance(prices, dict) else None
        directions = []
        for entry in raw if isinstance(raw, list) else []:
            if not isinstance(entry, dict):
                continue
            title, items = str(entry.get("title") or "").strip(), self._price_entries(entry.get("items"))
            if title and items:
                directions.append((title, items))
        return directions

    def _price_entries(self, raw: object) -> list[tuple[Service, Optional[dict[str, Any]]]]:
        items: list[tuple[Service, Optional[dict[str, Any]]]] = []
        for entry in raw if isinstance(raw, list) else []:
            service_id, variant_id = (entry, None) if isinstance(entry, str) else (
                (entry.get("service"), entry.get("variant")) if isinstance(entry, dict) else (None, None)
            )
            service = self.find_service_by_id(str(service_id or ""))
            if service is None:
                continue
            if not variant_id:
                items.append((service, None))
                continue
            variant = next(
                (v for v in service.variants if isinstance(v, dict) and v.get("source_service_id") == variant_id),
                None,
            )
            if variant is not None:
                items.append((service, variant))
        return items

    def rag_corpus_path(self) -> Optional[Path]:
        """файл корпуса статей этого клиента; None — статей нет, чужой корпус не подставляется."""

        if self.rag_corpus in (None, RAG_CORPUS_NONE):
            return None
        relative = Path(self.rag_corpus)
        # путь только внутри папки корпусов: файл клиента не должен указывать на что угодно на сервере
        if relative.is_absolute() or ".." in relative.parts:
            return None
        return rag_corpus_dir() / relative

    def rag_status(self) -> dict[str, object]:
        """состояние корпуса статей клиента для /health, preflight и проверки запуска."""

        if self.rag_corpus is None:
            return {"ok": False, "chunk_count": 0, "error": "not_declared", "path": None}
        if self.rag_corpus == RAG_CORPUS_NONE:
            return {"ok": True, "chunk_count": 0, "error": None, "path": None, "disabled": True}
        path = self.rag_corpus_path()
        if path is None:
            return {"ok": False, "chunk_count": 0, "error": "invalid_path", "path": self.rag_corpus}
        return rag_corpus_status(path)

    @staticmethod
    def _load_symptom_service_map(data_dir: Path) -> dict[str, list[str]]:
        """фраза в сообщении → id услуг из symptom_service_map.yaml клиента, порядок сохраняется.
        Нет файла или он битый — пусто: бот подбирает похожие услуги из прайса клиента сам."""

        map_path = data_dir / "symptom_service_map.yaml"
        if not map_path.exists():
            return {}
        try:
            payload = yaml.safe_load(map_path.read_text(encoding="utf-8")) or {}
        except yaml.YAMLError:
            logger.warning("symptom_service_map.yaml invalid YAML, ignoring path=%s", map_path)
            return {}
        if not isinstance(payload, dict):
            logger.warning("symptom_service_map.yaml must be a mapping, ignoring path=%s", map_path)
            return {}
        symptom_map: dict[str, list[str]] = {}
        for phrase, service_ids in payload.items():
            key = normalize_text(str(phrase))
            ids = [str(item).strip() for item in service_ids if str(item).strip()] if isinstance(service_ids, list) else []
            if key and ids:
                symptom_map[key] = ids
        return symptom_map

    @staticmethod
    def _load_quick_faq(data_dir: Path) -> list[QuickFaqItem]:
        """Готовые вопрос-ответ для второго экрана "Частые вопросы" в виджете (2026-08-28) —
        опциональный файл, не у каждого клиента есть. Битую/неполную запись пропускаем, а не
        роняем загрузку всей базы знаний целиком из-за одного плохого пункта."""

        faq_path = data_dir / "faq_quick_answers.json"
        if not faq_path.exists():
            return []

        try:
            raw_items = json.loads(faq_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            logger.warning("faq_quick_answers.json invalid JSON, ignoring path=%s", faq_path)
            return []
        if not isinstance(raw_items, list):
            return []

        items: list[QuickFaqItem] = []
        for raw_item in raw_items:
            if not isinstance(raw_item, dict):
                continue
            try:
                items.append(QuickFaqItem.model_validate(raw_item))
            except Exception:
                logger.warning("faq_quick_answers.json entry invalid, skipping: %r", raw_item)
        return items

    @staticmethod
    def _load_article_service_map(data_dir: Path) -> dict[str, ArticleServiceMapEntry]:
        """читает approved article -> services mapping из папки клиента."""

        map_path = data_dir / "article_service_map.yaml"
        if not map_path.exists():
            return {}

        payload = yaml.safe_load(map_path.read_text(encoding="utf-8")) or {}
        items = payload.get("items") if isinstance(payload, dict) else None
        if not isinstance(items, list):
            return {}

        approved: dict[str, ArticleServiceMapEntry] = {}
        for raw_item in items:
            if not isinstance(raw_item, dict):
                continue
            entry = ArticleServiceMapEntry.model_validate(raw_item)
            normalized_url = entry.url.strip().rstrip("/")
            if entry.status != "approved" or not normalized_url:
                continue
            approved[normalized_url] = entry
        return approved

    def _build_search_index(self, services: list[Service]) -> dict[str, str]:
        index: dict[str, str] = {}
        for service in services:
            terms = [service.id, service.name, *service.synonyms]
            for term in terms:
                index[normalize_text(term)] = service.id
        return index

    def find_service_by_id(self, service_id: Optional[str]) -> Optional[Service]:
        if not service_id:
            return None
        return self._services_by_id.get(service_id)

    def find_price_by_service_id(self, service_id: Optional[str]) -> Optional[PriceEntry]:
        if not service_id:
            return None
        return self._prices_by_service_id.get(service_id)

    def page_entry(self, page: Optional[str]) -> Optional[ArticleServiceMapEntry]:
        """запись связки «страница → услуги» по пути страницы, где сейчас человек."""

        if not page:
            return None
        return self._article_by_path.get(page.rstrip("/") or "/")

    def find_quick_faq_by_id(self, faq_id: Optional[str]) -> Optional[QuickFaqItem]:
        if not faq_id:
            return None
        return self._quick_faq_by_id.get(faq_id)

    def search_service(self, query: str) -> Optional[Service]:
        normalized_query = normalize_text(query)
        if not normalized_query:
            return None

        direct_match = self._search_index.get(normalized_query)
        if direct_match:
            return self._services_by_id[direct_match]

        for term, service_id in self._search_index.items():
            if term and term in normalized_query:
                return self._services_by_id[service_id]

        query_tokens = _tokens(query)
        for service in self.services:
            variants = [service.name, *service.synonyms]
            for variant in variants:
                variant_tokens = _tokens(variant)
                if not variant_tokens:
                    continue
                if all(
                    any(_token_prefix_match(variant_token, query_token) for query_token in query_tokens)
                    for variant_token in variant_tokens
                ):
                    return service

        return None

    def find_similar_services(self, query: str, threshold: float = 0.6) -> list[Service]:
        normalized_query = normalize_text(query)
        query_tokens = _significant_tokens(set(_tokens(query)))
        if not normalized_query:
            return []

        scored_services: list[tuple[float, Service]] = []
        for service in self.services:
            variants = [service.name, *service.synonyms]
            best_score = 0.0
            for variant in variants:
                normalized_variant = normalize_text(variant)
                variant_tokens = _significant_tokens(set(_tokens(variant)))
                if not normalized_variant:
                    continue

                sequence_score = SequenceMatcher(None, normalized_query, normalized_variant).ratio()
                token_score = 0.0
                if query_tokens and variant_tokens:
                    overlap = query_tokens & variant_tokens
                    prefix_overlap = {
                        query_token
                        for query_token in query_tokens
                        if any(
                            _token_prefix_match(query_token, variant_token)
                            for variant_token in variant_tokens
                        )
                    }
                    matched_tokens = overlap | prefix_overlap
                    matched_count = max(len(overlap), len(prefix_overlap))
                    token_score = matched_count / len(variant_tokens)
                    if matched_count >= 2 or (
                        matched_count == 1 and not all(_is_generic_anatomy_token(t) for t in matched_tokens)
                    ):
                        token_score = max(token_score, 0.62)
                best_score = max(best_score, sequence_score, token_score)

            if best_score >= threshold:
                scored_services.append((best_score, service))

        scored_services.sort(key=lambda item: item[0], reverse=True)
        return [service for _, service in scored_services[:3]]

    def price_unit_note(self, service: Service) -> str:
        variants = service.variants
        if not variants:
            return ""

        names = [
            str(variant.get("name") or "").strip().lower()
            for variant in variants
            if isinstance(variant, dict) and str(variant.get("name") or "").strip()
        ]
        if not names or len(names) != len(variants):
            return ""

        unit_patterns = (
            re.compile(r"(?:^|[\s(])1\s*ед\.?(?:[\s)]|$)"),
            re.compile(r"(?:^|[\s(])за\s+единиц"),
            re.compile(r"(?:^|[\s(])за\s+мл(?:[\s)]|$)"),
            re.compile(r"(?:^|[\s(])\d+(?:[,.]\d+)?\s*мл(?:[\s)]|$)"),
            re.compile(r"(?:^|[\s(])за\s+укол(?:[\s)]|$)"),
        )
        if all(any(pattern.search(name) for pattern in unit_patterns) for name in names):
            return "Цена указана за единицу препарата или объём; итоговое количество определит менеджер на консультации."

        return ""

    def get_service_context(self, service: Optional[Service]) -> dict[str, object]:
        if service is None:
            return {}

        price = self.find_price_by_service_id(service.id)
        service_payload = service.model_dump()
        price_unit_note = self.price_unit_note(service)
        return {
            "company": {
                "company_name": self.company.company_name,
                "city": self.company.city,
                "working_hours": self.company.working_hours,
                "phone": self.company.phone,
                "address": self.company.address,
            },
            "service": service_payload,
            "price": price.model_dump() if price else None,
            "faq": self.faq_markdown,
            "disclaimer": self.company.safety_disclaimer,
            "phrasebook": self.phrasebook,
            "domain_profile": self.domain_profile,
            "price_unit_note": price_unit_note,
        }


class DuplicateDomainError(Exception):
    """домен совпал с несколькими клиентами."""

    def __init__(self, domain: str, company_ids: list[str]) -> None:
        super().__init__(f"duplicate domain: {domain} matched {company_ids}")
        self.domain = domain
        self.company_ids = company_ids


class KnowledgeBaseResolver:
    """выбирает базу знаний по company_id с fallback для старого demo-flow."""

    def __init__(
        self,
        data_dir: Path,
        clients_data_dir: Path,
        defaults_data_dir: Optional[Path] = None,
        default_company_id: str = "rosh_demo",
        overrides_dir: Optional[Path] = None,
    ) -> None:
        self.data_dir = data_dir
        self.clients_data_dir = clients_data_dir
        self.defaults_data_dir = defaults_data_dir
        self.default_company_id = default_company_id
        # None (не задан) — оверрайды сознательно отключены (большинство тестов, легаси-путь),
        # не то же самое, что "директория задана, но пока пуста" (нормальный прод-случай).
        self.overrides_dir = overrides_dir
        self._cache: dict[str, KnowledgeBase] = {}
        self._legacy_cache: Optional[KnowledgeBase] = None
        self._domain_index: dict[str, list[str]] = {}
        self._domain_index_built = False

    def invalidate(self, company_id: str) -> None:
        """Сбрасывает кэш одного клиента — вызывается после успешного сохранения через
        "Настройки", чтобы новые значения подхватились со следующего же запроса, без
        рестарта контейнера."""

        self._cache.pop(company_id, None)

    def _client_dir(self, company_id: str) -> Path:
        clean_company_id = company_id.strip()
        if not CLIENT_ID_PATTERN.fullmatch(clean_company_id):
            raise PermissionError(f"invalid company_id: {company_id!r}")

        clients_root = self.clients_data_dir.resolve()
        client_dir = (clients_root / clean_company_id).resolve()
        if not client_dir.is_relative_to(clients_root):
            raise PermissionError(f"company_id escapes clients root: {company_id!r}")
        return client_dir

    def _legacy_data_exists(self) -> bool:
        return all((self.data_dir / file_name).exists() for file_name in KB_REQUIRED_FILES)

    def _load_legacy(self) -> KnowledgeBase:
        if self._legacy_cache is None:
            self._legacy_cache = KnowledgeBase.load(self.data_dir, self.defaults_data_dir)
        return self._legacy_cache

    def build_domain_index(self) -> dict[str, list[str]]:
        """строит индекс allowed_domains -> company_id для автодетекта."""

        index: dict[str, list[str]] = {}
        clients_root = self.clients_data_dir
        if not clients_root.exists() or not clients_root.is_dir():
            self._domain_index = index
            self._domain_index_built = True
            return index

        for client_dir in clients_root.iterdir():
            if not client_dir.is_dir() or not self.client_exists(client_dir.name):
                continue
            try:
                knowledge_base = self.get(client_dir.name, fallback=False)
            except KeyError:
                continue
            for domain in knowledge_base.company.allowed_domains:
                normalized_domain = normalize_domain(domain)
                if normalized_domain:
                    index.setdefault(normalized_domain, []).append(knowledge_base.company.company_id)

        self._domain_index = {
            domain: sorted(set(company_ids))
            for domain, company_ids in index.items()
        }
        self._domain_index_built = True
        return self._domain_index

    def find_tenant_by_domain(self, origin: str | None) -> str | None:
        """находит company_id по Origin/Referer через allowed_domains клиентов."""

        hostname = hostname_from_origin(origin)
        if not hostname:
            return None
        if not self._domain_index_built:
            self.build_domain_index()

        matched_ids: set[str] = set()
        for domain, company_ids in self._domain_index.items():
            if domain_matches(hostname, domain):
                matched_ids.update(company_ids)

        if len(matched_ids) > 1:
            raise DuplicateDomainError(hostname, sorted(matched_ids))
        if not matched_ids:
            return None
        return next(iter(matched_ids))

    def client_exists(self, company_id: str) -> bool:
        company_id = company_id.strip()
        if not company_id:
            return False
        try:
            client_dir = self._client_dir(company_id)
        except PermissionError:
            return False
        return all((client_dir / file_name).exists() for file_name in KB_REQUIRED_FILES)

    def company_ids(self) -> list[str]:
        """Только зарегистрированные клиентские папки в пределах resolver."""
        if not self.clients_data_dir.is_dir():
            return []
        return sorted(item.name for item in self.clients_data_dir.iterdir() if self.client_exists(item.name))

    def get(self, company_id: str | None, *, fallback: bool = True) -> KnowledgeBase:
        requested_company_id = (company_id or "").strip()
        if company_id is not None and not requested_company_id and not fallback:
            raise KeyError("")
        target_company_id = requested_company_id or self.default_company_id

        if self.client_exists(target_company_id):
            if target_company_id not in self._cache:
                knowledge_base = KnowledgeBase.load(
                    self._client_dir(target_company_id),
                    self.defaults_data_dir,
                )
                knowledge_base.phrasebook = self.phrasebook(target_company_id)
                knowledge_base.domain_profile = self.domain_profile(target_company_id)
                if self.overrides_dir is not None:
                    override = config_overrides.load_overrides(self.overrides_dir, target_company_id)
                    if override:
                        config_overrides.apply_company_overrides(
                            knowledge_base.company, override.get("company", {})
                        )
                        config_overrides.apply_config_payload_overrides(
                            knowledge_base.config_payload, override
                        )
                self._cache[target_company_id] = knowledge_base
            return self._cache[target_company_id]

        if requested_company_id and not CLIENT_ID_PATTERN.fullmatch(requested_company_id):
            raise KeyError(target_company_id)

        if target_company_id == self.default_company_id and self._legacy_data_exists():
            return self._load_legacy()

        if not fallback:
            raise KeyError(target_company_id)

        logger.warning(
            "unknown company_id=%r, falling back to default_company_id=%s",
            requested_company_id,
            self.default_company_id,
        )
        if self.client_exists(self.default_company_id):
            if self.default_company_id not in self._cache:
                knowledge_base = KnowledgeBase.load(self._client_dir(self.default_company_id))
                knowledge_base.phrasebook = self.phrasebook(self.default_company_id)
                knowledge_base.domain_profile = self.domain_profile(self.default_company_id)
                self._cache[self.default_company_id] = knowledge_base
            return self._cache[self.default_company_id]

        return self._load_legacy()

    def widget_features(self, company_id: str) -> dict[str, bool]:
        """возвращает feature-флаги клиента из optional config.yaml."""

        features = dict(DEFAULT_WIDGET_FEATURES)
        payload = self._client_config(company_id)
        raw_features = payload.get("features") if isinstance(payload, dict) else None
        if not isinstance(raw_features, dict):
            return features

        for key in features:
            if key in raw_features:
                features[key] = bool(raw_features[key])
        return features

    def widget_config(self, company_id: str) -> dict[str, object]:
        """возвращает настройки внешнего вида виджета из optional config.yaml.

        Живой баг (найден при пере-проверке "Настройки"-таба, 2026-08-29): этот метод читает
        config.yaml ЗАНОВО С ДИСКА при каждом вызове (см. _client_config) — в обход кэша
        KnowledgeBaseResolver._cache, где как раз и лежит config_payload с уже наложенным
        оверрайдом (см. apply_config_payload_overrides в .get()). /api/widget/bootstrap
        (реальный виджет на сайте клиента) вызывает именно этот метод — без явного мержа
        оверрайда здесь, смена брендинга через "Настройки" была бы видна в самой админке
        (там читается knowledge_base.config_payload напрямую), но НИКОГДА не долетала бы
        до настоящего виджета клиента."""

        config = dict(DEFAULT_WIDGET_CONFIG)
        payload = self._client_config(company_id)
        raw_widget = payload.get("widget") if isinstance(payload, dict) else None
        if isinstance(raw_widget, dict):
            for key in config:
                value = raw_widget.get(key)
                if isinstance(value, str) and (value.strip() or key == "idle_reminder"):
                    config[key] = value.strip()

        if self.overrides_dir is not None:
            override = config_overrides.load_overrides(self.overrides_dir, company_id)
            widget_override = override.get("widget") if isinstance(override, dict) else None
            if isinstance(widget_override, dict):
                for key in config:
                    value = widget_override.get(key)
                    if isinstance(value, str) and (value.strip() or key in WIDGET_KEYS_EMPTY_MEANS_OFF):
                        config[key] = value.strip()

        if config["position"] not in {"bottom-right", "bottom-left"}:
            config["position"] = DEFAULT_WIDGET_CONFIG["position"]
        if config["ai_badge"] != "show":
            config["ai_badge"] = ""
        if config["quick_booking"] != "on":
            config["quick_booking"] = ""
        if config["idle_reminder"] != "on":
            config["idle_reminder"] = ""
        seconds = str(config["idle_reminder_seconds"])
        if not seconds.isascii() or not seconds.isdigit() or not 15 <= int(seconds) <= 3600:
            config["idle_reminder_seconds"] = DEFAULT_WIDGET_CONFIG["idle_reminder_seconds"]
        # цвет уходит прямо в стиль виджета на сайте клиента — пропускаем только hex
        if not HEX_COLOR_PATTERN.fullmatch(str(config["booking_highlight_color"])):
            config["booking_highlight_color"] = ""
        if not HEX_COLOR_PATTERN.fullmatch(str(config["button_color"])):
            config["button_color"] = config["primary_color"]
        return config

    def domain_profile(self, company_id: str) -> dict[str, object]:
        """возвращает профиль домена для будущей structured intent classification."""

        payload = self._client_config(company_id)
        return _domain_profile_from_payload(payload)

    def phrasebook(self, company_id: str) -> dict[str, PhrasebookValue]:
        """фразы клиента + то, что клиника поменяла во вкладке «Настройки» (только тексты из EDITABLE_TEXTS)."""

        phrasebook = self.base_phrasebook(company_id)
        if self.overrides_dir is None:
            return phrasebook
        texts = config_overrides.load_overrides(self.overrides_dir, company_id).get("texts")
        if isinstance(texts, dict):
            for key, value in texts.items():
                normalized_value = _normalize_phrasebook_value(value)
                if key in EDITABLE_TEXTS and key in phrasebook and normalized_value is not None:
                    phrasebook[key] = normalized_value
        return phrasebook

    def base_phrasebook(self, company_id: str) -> dict[str, PhrasebookValue]:
        """возвращает user-facing фразы клиента с нейтральными fallback-значениями."""

        phrasebook = _default_phrasebook()
        payload = self._client_config(company_id)
        raw_phrasebook = payload.get("phrasebook") if isinstance(payload, dict) else None
        if not isinstance(raw_phrasebook, dict):
            return phrasebook

        for key in phrasebook:
            value = raw_phrasebook.get(key)
            normalized_value = _normalize_phrasebook_value(value)
            if normalized_value is not None:
                phrasebook[key] = normalized_value
        return phrasebook

    def notifications_config(self, company_id: str) -> dict[str, object]:
        """возвращает настройки доставки событий из company.yaml/config.yaml."""

        payload: dict[str, object] = {}
        if not self.client_exists(company_id):
            return payload

        company_path = self._client_dir(company_id) / "company.yaml"
        if company_path.exists() and company_path.is_file():
            company_payload = yaml.safe_load(company_path.read_text(encoding="utf-8")) or {}
            if isinstance(company_payload, dict):
                payload.update(company_payload)

        payload.update(self._client_config(company_id))
        raw_notifications = payload.get("notifications")
        return raw_notifications if isinstance(raw_notifications, dict) else {}

    def _client_config(self, company_id: str) -> dict[str, object]:
        if not self.client_exists(company_id):
            return {}

        config_path = self._client_dir(company_id) / "config.yaml"
        if not config_path.exists() or not config_path.is_file():
            return {}

        payload = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
        return payload if isinstance(payload, dict) else {}
