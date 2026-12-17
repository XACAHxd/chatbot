"""конфигурация приложения."""

from functools import lru_cache
from pathlib import Path
from typing import List, Literal, Optional

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


BASE_DIR = Path(__file__).resolve().parents[1]


def resolve_project_dir() -> Path:
    """определяет runtime-корень проекта для локальной разработки и docker."""

    repo_root = BASE_DIR.parent
    if (repo_root / "widget").exists() and (repo_root / "demo").exists():
        return repo_root
    return BASE_DIR


PROJECT_DIR = resolve_project_dir()


class Settings(BaseSettings):
    """runtime-настройки backend-приложения."""

    model_config = SettingsConfigDict(
        env_file=str(PROJECT_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "AI Chat Widget MVP"
    app_env: str = "development"
    dev_mode: bool = True
    app_host: str = "0.0.0.0"
    app_port: int = 8000
    log_level: str = "INFO"

    llm_provider: str = "mock"
    llm_api_key: str = ""
    llm_base_url: str = "https://api.openai.com/v1"
    llm_model: str = "gpt-4o-mini"
    llm_use_structured_classifier: bool = True
    llm_skip_classifier_for_local: Optional[bool] = None
    openai_api_key: str = ""
    gemini_api_key: str = ""
    yandex_api_key: str = ""
    yandex_folder_id: str = ""
    gigachat_auth_key: str = ""
    gigachat_scope: str = "GIGACHAT_API_PERS"
    gigachat_model: str = "GigaChat-2-Pro"
    gigachat_fast_model: str = ""
    gigachat_oauth_url: str = "https://ngw.devices.sberbank.ru:9443/api/v2/oauth"
    gigachat_base_url: str = "https://gigachat.devices.sberbank.ru/api/v1"
    gigachat_verify_ssl: bool | str = True
    gigachat_max_concurrency: int = Field(default=1, ge=1)
    telegram_bot_token: str = ""
    telegram_chat_id: str = ""
    telegram_operators_group_id: str = ""
    # группа операторов на клиента (2026-09-23): JSON {"company_id": {"group": "-100…", "topic": "5"}}.
    # Пусто — как раньше, одна общая группа выше. См. app/telegram_routing.py.
    telegram_client_groups: str = ""
    # thread_id темы "Клиенты" в группе операторов (создаётся вручную один раз в Telegram) —
    # сюда падают лиды/записи без живой необходимости в операторе, простой карточкой без клейма.
    telegram_clients_topic_id: str = ""
    # раньше лид/эскалация ВСЕГДА дублировались личным sendMessage на telegram_chat_id в
    # обход тем в группе — тумблер, чтобы включить дублирование в личку по желанию, не по умолчанию.
    telegram_dm_enabled: bool = False
    telegram_bridge_enabled: bool = True
    # Живой баг (2026-08-26): исходящий TCP по IPv6 с сервера не работает вообще, а по IPv4
    # избирательно заблокирован именно диапазон адресов Telegram — HTTP-прокси (формат
    # http://user:pass@host:port) чинит именно эту точку. Пусто — прокси не используется,
    # как раньше.
    telegram_proxy_url: str = ""
    lead_storage_backend: Literal["files", "postgres"] = "files"
    delivery_retry_enabled: bool = True
    delivery_retry_interval_seconds: int = 60
    session_ttl_seconds: int = 86400
    # Сессии WAITING_OPERATOR/HUMAN_ACTIVE не трогаем на обычном session_ttl_seconds — оператор
    # держит диалог у себя, пока явно не закроет. Этот TTL — только страховка от диалогов,
    # реально заброшенных (оператор потерял тикет), не обычная уборка; иначе такая сессия
    # молча терялась бы из снапшота при каждом деплое/рестарте, хотя live-эвикция её не трогает.
    operator_session_ttl_seconds: int = 172800
    session_eviction_interval_seconds: int = 3600
    session_eviction_enabled: bool = True
    session_snapshot_file: str = ""
    # 152-ФЗ: leads.jsonl копит имя/телефон/переписку без ограничения — раз в сутки уносим
    # записи старше leads_retention_days в отдельный архивный файл (не удаляем, см. пожелание
    # пользователя "лучше архивировать"), чтобы "горячий" файл не рос бесконечно.
    leads_retention_days: int = 90
    leads_archive_interval_seconds: int = 86400
    leads_archive_enabled: bool = True
    # 2026-08-29: полная переписка сессии (все роли — клиент/бот/оператор) пишется в архив
    # РОВНО ОДИН РАЗ, в момент, когда сессия проходит через эвикцию (evict_stale) — не
    # построчно налету. До этого живая часть эскалированных к оператору диалогов не
    # архивировалась нигде, кроме памяти (пропадает через TTL) и самого Telegram. Тот же
    # PII-вопрос, что и у leads.jsonl (152-ФЗ) — включено по умолчанию по прямому решению
    # пользователя ("лучше писать чем не писать"), редактировать/маскировать содержимое
    # можно позже без потери уже накопленной истории.
    conversations_archive_enabled: bool = True
    # analytics.jsonl пишет message_answered на КАЖДЫЙ ход диалога (см. track_answer в
    # analytics.py) — в отличие от leads это чистый debug-хвост без структурного PII,
    # поэтому старые записи не архивируем, а удаляем, сохранив только дневные счётчики
    # (без текста) в analytics_rollup_file. unknown_question/regulated_handoff/
    # operator_requested эта чистка не трогает — там сырой текст даёт длительную ценность
    # (пробелы в базе знаний, аудит эскалаций), их retention не нужен.
    analytics_message_retention_days: int = 60
    analytics_prune_interval_seconds: int = 86400
    analytics_prune_enabled: bool = True
    analytics_sync_enabled: bool = False
    analytics_sql_funnel_enabled: bool = False
    analytics_sql_activity_enabled: bool = False
    analytics_sql_questions_enabled: bool = False
    analytics_sql_operators_enabled: bool = False
    analytics_sql_summary_enabled: bool = False
    analytics_sync_interval_seconds: int = Field(default=300, ge=1)
    # сторож: сам прогоняет проверки preflight и пишет нам о переходах «в порядке ↔ проблема»;
    # проблема должна продержаться watchdog_confirm_runs прогонов подряд — разовый сбой сети не будит
    watchdog_enabled: bool = True
    watchdog_interval_seconds: int = 600
    watchdog_first_delay_seconds: int = 60
    watchdog_confirm_runs: int = 2
    watchdog_reminder_hours: int = 6
    # оповещения нам, не клинике: личка или группа в Telegram; без токена и чата сторож молчит
    ops_alert_bot_token: str = ""
    ops_alert_chat_id: str = ""
    ops_project_name: str = "чат-бот"
    ops_digest_hour_msk: int = 10
    # команды боту приборки («инфа», «проблемы»…) — только на одном сервере: второй опрос того же
    # токена (например, локальный Docker) Telegram не допускает, и сообщения терялись бы
    ops_commands_enabled: bool = False
    # публичный адрес сервера (https://…) — по нему сторож следит за сроком SSL-сертификата
    public_base_url: str = ""
    chat_rate_limit_enabled: bool = True
    chat_rate_limit_per_minute: int = 30
    # сигналы воронки (загрузка виджета, показы, шаги карточки) — свой лимит: за одну запись их до
    # десятка, а за одним IP у мобильного оператора сидит много людей. С общим лимитом сигналы
    # отнимали бы у человека отправку номера
    track_rate_limit_per_minute: int = 120
    # Сколько доверенных обратных прокси стоит перед приложением (Render = минимум 1).
    # Клиент управляет только тем, что сам вписал в X-Forwarded-For, — всё, что ДОПИСАЛИ
    # наши прокси (справа), подделать нельзя. Если появится ещё слой (например Cloudflare
    # перед Render) — увеличить до 2, иначе rate-limit снова обходится подменой заголовка.
    trusted_proxy_count: int = 1
    operator_token: str = "demo-operator-token"
    client_login_enabled: bool = False
    client_login_hours: int = Field(default=24, ge=1, le=168)
    allowed_origins: str = "http://localhost:8000"
    default_company_id: str = "rosh_demo"
    # /analytics (клиентская страница) и /backstage (внутренняя, с переключателем) — раньше эти
    # id были буквально вписаны в main.py/analytics_panel.py, второй клиент не мог их сменить
    # без правки кода. Значения по умолчанию совпадают с прежними — поведение РОШ не меняется.
    analytics_default_company_id: str = "rosh_import_demo"
    backstage_default_company_id: str = "rosh_test"

    data_dir: Path = Field(default_factory=lambda: BASE_DIR / "data")
    clients_data_dir: Path = Field(default_factory=lambda: BASE_DIR / "data" / "clients")
    defaults_data_dir: Path = Field(default_factory=lambda: BASE_DIR / "data" / "defaults")
    # 2026-08-29 ("Настройки"-таб, TSK-06): СОЗНАТЕЛЬНО не внутри clients/<id> — docker-
    # entrypoint.sh на каждом деплое делает rm -rf ИМЕННО на /app/data/clients/<id> целиком
    # (см. entrypoint), прежде чем перекопировать свежее из git. Файл здесь, рядом с
    # clients/, а не внутри неё — тот же приём, что уже используется для
    # session_snapshot_file (тоже прямо в data/, не в clients/).
    overrides_dir: Path = Field(default_factory=lambda: BASE_DIR / "data" / "overrides")
    logs_dir: Path = Field(default_factory=lambda: BASE_DIR / "logs")
    leads_file: Path = Field(default_factory=lambda: BASE_DIR / "logs" / "leads.jsonl")
    leads_archive_file: Path = Field(default_factory=lambda: BASE_DIR / "logs" / "leads_archive.jsonl")
    conversations_archive_file: Path = Field(
        default_factory=lambda: BASE_DIR / "logs" / "conversations_archive.jsonl"
    )
    analytics_file: Path = Field(default_factory=lambda: BASE_DIR / "logs" / "analytics.jsonl")
    analytics_rollup_file: Path = Field(
        default_factory=lambda: BASE_DIR / "logs" / "analytics_daily_rollup.jsonl"
    )
    delivery_outbox_file: Path = Field(default_factory=lambda: BASE_DIR / "logs" / "delivery_outbox.jsonl")
    telegram_bridge_failures_file: Path = Field(
        default_factory=lambda: BASE_DIR / "logs" / "telegram_bridge_failures.jsonl"
    )
    # карточки, не ушедшие в Telegram при сбое связи, — досылаются фоном раз в минуту
    telegram_pending_cards_file: Path = Field(
        default_factory=lambda: BASE_DIR / "logs" / "telegram_pending_cards.jsonl"
    )
    watchdog_state_file: Path = Field(default_factory=lambda: BASE_DIR / "logs" / "watchdog_state.json")
    # журнал «что когда сломалось и починилось» — для будущей вкладки «Состояние»
    system_events_file: Path = Field(default_factory=lambda: BASE_DIR / "logs" / "system_events.jsonl")
    widget_path: Path = Field(default_factory=lambda: PROJECT_DIR / "widget" / "widget.js")
    demo_dir: Path = Field(default_factory=lambda: PROJECT_DIR / "demo")

    @field_validator("gigachat_verify_ssl", mode="before")
    @classmethod
    def _parse_gigachat_verify_ssl(cls, value: object) -> bool | str:
        if isinstance(value, bool):
            return value
        if isinstance(value, str):
            stripped = value.strip()
            lower = stripped.lower()
            if lower in {"", "true", "1", "yes", "on"}:
                return True
            if lower in {"false", "0", "no", "off"}:
                return False
            return stripped
        return bool(value)

    def cors_origins(self) -> List[str]:
        """возвращает cors origins из env-строки через запятую."""

        return [item.strip() for item in self.allowed_origins.split(",") if item.strip()]


def _apply_llm_provider_defaults(settings: Settings) -> Settings:
    """выносит provider-specific композицию отдельно от Settings(), чтобы тестировать без
    реального .env — конструируешь Settings(...) явными kwargs и гоняешь эту функцию."""

    if not settings.llm_api_key:
        if settings.llm_provider.lower() == "gemini" and settings.gemini_api_key:
            settings.llm_api_key = settings.gemini_api_key
        elif settings.llm_provider.lower() == "yandex" and settings.yandex_api_key:
            settings.llm_api_key = settings.yandex_api_key
        elif settings.llm_provider.lower() == "gigachat" and settings.gigachat_auth_key:
            settings.llm_api_key = settings.gigachat_auth_key
        elif settings.openai_api_key:
            settings.llm_api_key = settings.openai_api_key

    if settings.llm_provider.lower() == "gemini" and settings.llm_base_url == "https://api.openai.com/v1":
        settings.llm_base_url = "https://generativelanguage.googleapis.com/v1beta/openai"
        if settings.llm_model == "gpt-4o-mini":
            settings.llm_model = "gemini-3.5-flash"

    # Живой репро (аудит §2026-08-22): "прямой доступ настроен" в памяти проекта означало
    # "ключ рабочий", не "этот код умеет им пользоваться" — LLM_PROVIDER=yandex раньше молча
    # падал на MockLLMClient() (build_llm_client не знал такого провайдера), и /health этого
    # не видел (сравнивал строку конфига, не реальный класс клиента). Проверено живым вызовом
    # на реальном ключе: Yandex отдаёт классический chat/completions по адресу ниже, модель —
    # gpt://{folder_id}/{model}. Компонуем это тут же, как и gemini выше, а не в
    # build_llm_client — тот принимает только простые строки, не settings целиком.
    if settings.llm_provider.lower() == "yandex":
        # "in {"", default}", не "== default" — .env-шаблон (deploy/.env.production.example)
        # оставляет LLM_BASE_URL/LLM_MODEL пустыми строками (LLM_BASE_URL=), не отсутствующими
        # целиком. pydantic-settings это РАЗНЫЕ состояния: пустая строка — это "задано, но
        # пусто", класс-дефолт при этом не подставляется вообще, "== default" тут просто не
        # сработает никогда при копировании шаблона как есть.
        if settings.llm_base_url in {"", "https://api.openai.com/v1"}:
            settings.llm_base_url = "https://ai.api.cloud.yandex.net/v1"
        if settings.yandex_folder_id and not settings.llm_model.startswith("gpt://"):
            model_name = (
                "aliceai-llm-flash/latest"
                if settings.llm_model in {"", "gpt-4o-mini"}
                else settings.llm_model
            )
            settings.llm_model = f"gpt://{settings.yandex_folder_id}/{model_name}"

    if settings.llm_provider.lower() == "gigachat":
        if settings.llm_base_url in {"", "https://api.openai.com/v1"}:
            settings.llm_base_url = settings.gigachat_base_url or "https://gigachat.devices.sberbank.ru/api/v1"
        if settings.llm_model in {"", "gpt-4o-mini"}:
            settings.llm_model = settings.gigachat_model or "GigaChat-2-Pro"

    return settings


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """возвращает закешированный экземпляр настроек."""

    return _apply_llm_provider_defaults(Settings())
