"""точка входа fastapi."""

import asyncio
import contextlib
import logging
import hmac
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles

from .analytics import AnalyticsService, archive_old_analytics_events
from .analytics_panel import render_analytics_panel
from .auth import CLIENT_COOKIE_NAME, OPERATOR_COOKIE_NAME, authenticate, require_same_origin, verify_operator_token
from .config import get_settings
from .login_panel import render_login_page, sanitize_next_path
from .delivery import DeliveryService
from .storage.errors import LeadStorageError
from .storage.runtime import close_lead_storage, delivery_health, initialize_lead_storage, lead_storage_error_handler
from .health_checks import client_rag_statuses, collect_health_checks, overall_status, rag_index_check
from .knowledge import KnowledgeBaseResolver
from .leads import LeadService, archive_old_leads
from .llm import build_llm_client, get_system_prompt
from .logging_setup import configure_logging, log_event
from .policy import analyze_message
from .preflight import DEFAULT_OPERATOR_TOKEN, code_fingerprint
from .rate_limit import RateLimiter, client_ip
from .routes import analytics, chat, debug, delivery, leads, operator, widget, ws
from .routes import settings as settings_routes
from .sessions import SessionStore, archive_session
from .telegram_bridge import TelegramBridgeService
from .ops_bot import run_ops_bot_loop
from .telegram_routing import TelegramRouting
from .watchdog import ops_alerts_from_settings, run_watchdog_loop
from .ws_manager import ConnectionManager


logger = logging.getLogger(__name__)


async def _run_session_eviction_loop(
    session_store: SessionStore,
    *,
    ttl_seconds: int,
    operator_ttl_seconds: int,
    interval_seconds: int,
    snapshot_file: Path | None,
    telegram_bridge_service: TelegramBridgeService | None = None,
    conversations_archive_file: Path | None = None,
) -> None:
    def _archive_sessions(sessions: list) -> None:
        if conversations_archive_file is None:
            return
        for session in sessions:
            try:
                archive_session(conversations_archive_file, session)
            except Exception as error:
                logger.warning(
                    "conversation archive failed session_id=%s error=%s",
                    session.session_id,
                    type(error).__name__,
                )

    while True:
        try:
            await asyncio.sleep(interval_seconds)
            evicted_sessions = await session_store.evict_stale(ttl_seconds, operator_ttl_seconds)
            # 2026-08-29: полная переписка КАЖДОЙ эвиктнутой сессии (не только операторских) —
            # один раз, целым диалогом, пока она не пропала из памяти навсегда. Раньше живая
            # часть эскалированных к оператору диалогов не архивировалась нигде вообще.
            _archive_sessions(evicted_sessions)
            # Код-ревью 2026-08-27, докручено 2026-08-29: без этого сессии, брошенные
            # оператором без /done, тихо эвиктятся по TTL, никогда не получают
            # operator_closed, а их тема в Telegram виснет открытой навсегда — see
            # TelegramBridgeService.close_evicted_operator_session.
            if telegram_bridge_service is not None:
                for session in evicted_sessions:
                    await telegram_bridge_service.close_evicted_operator_session(session)
            if snapshot_file is not None:
                snapshot_result = await session_store.snapshot_to(
                    snapshot_file,
                    ttl_seconds=ttl_seconds,
                    operator_ttl_seconds=operator_ttl_seconds,
                )
                # Живой баг (ручное тестирование пользователем, 2026-08-29): snapshot_to
                # молча выбрасывает CLOSED-сессии на КАЖДОМ вызове (не только на финальном
                # shutdown) — сессия, закрытая секунду назад, ещё не устарела для evict_stale
                # выше (значит archive_session для неё ещё не вызывался), но уже выброшена
                # здесь. Рестарт/деплой в этот момент терял её насовсем, минуя архиватор
                # полностью. Архивируем именно то, что снапшот сейчас выбросил.
                _archive_sessions(snapshot_result.dropped)
        except asyncio.CancelledError:
            raise
        except Exception as error:
            logger.warning("session eviction loop error=%s", type(error).__name__)


async def _run_leads_archive_loop(
    leads_file: Path,
    archive_file: Path,
    *,
    retention_days: int,
    interval_seconds: int,
) -> None:
    while True:
        try:
            await asyncio.sleep(interval_seconds)
            await asyncio.to_thread(archive_old_leads, leads_file, archive_file, retention_days)
        except asyncio.CancelledError:
            raise
        except Exception as error:
            logger.warning("leads archive loop error=%s", type(error).__name__)


async def _run_analytics_prune_loop(
    analytics_file: Path,
    rollup_file: Path,
    *,
    retention_days: int,
    interval_seconds: int,
) -> None:
    while True:
        try:
            await asyncio.sleep(interval_seconds)
            await asyncio.to_thread(archive_old_analytics_events, analytics_file, rollup_file, retention_days)
        except asyncio.CancelledError:
            raise
        except Exception as error:
            logger.warning("analytics prune loop error=%s", type(error).__name__)


@asynccontextmanager
async def _lifespan(app: FastAPI):
    settings = get_settings()
    # раньше это было только предупреждением в preflight — приложение спокойно поднималось
    # с открытым токеном на боевом хосте, если кто-то забыл переопределить OPERATOR_TOKEN.
    # Теперь вне dev_mode с дефолтным токеном приложение вообще не стартует.
    if not settings.dev_mode and settings.operator_token == DEFAULT_OPERATOR_TOKEN:
        raise RuntimeError(
            "OPERATOR_TOKEN не задан (используется значение по умолчанию), а DEV_MODE выключен. "
            "Задайте свой OPERATOR_TOKEN в .env перед запуском вне режима разработки."
        )
    settings.logs_dir.mkdir(parents=True, exist_ok=True)

    app.state.settings = settings
    app.state.client_access = None
    app.state.login_rate_limiter = RateLimiter(limit=10)
    if settings.client_login_enabled:
        try:
            from .services.client_access import ClientAccessService
            app.state.client_access = ClientAccessService(settings.client_login_hours)
        except Exception as error:
            logger.error("client login unavailable error=%s", type(error).__name__)
    app.state.knowledge_base_resolver = KnowledgeBaseResolver(
        data_dir=settings.data_dir,
        clients_data_dir=settings.clients_data_dir,
        defaults_data_dir=settings.defaults_data_dir,
        default_company_id=settings.default_company_id,
        overrides_dir=settings.overrides_dir,
    )
    app.state.knowledge_base_resolver.build_domain_index()
    app.state.knowledge_base = app.state.knowledge_base_resolver.get(settings.default_company_id)
    # заодно прогревает кэш корпусов до первого сообщения; без статей бот отвечает дальше
    # по услугам и ценам, поэтому только предупреждение
    app.state.rag_corpus_statuses = client_rag_statuses(app.state.knowledge_base_resolver)
    for rag_company_id, rag_status in app.state.rag_corpus_statuses.items():
        if rag_status.get("disabled"):
            logger.info("rag corpus company_id=%s disabled (rag.corpus: none)", rag_company_id)
        elif rag_status["ok"]:
            logger.info("rag corpus company_id=%s chunks=%d path=%s", rag_company_id, rag_status["chunk_count"], rag_status["path"])
        else:
            logger.warning(
                "rag corpus company_id=%s error=%s path=%s — articles disabled for this client",
                rag_company_id,
                rag_status["error"],
                rag_status["path"],
            )
    snapshot_file = Path(settings.session_snapshot_file) if settings.session_snapshot_file else None
    app.state.session_store = SessionStore(snapshot_file)
    if snapshot_file is not None:
        await app.state.session_store.restore_from(snapshot_file)
    await initialize_lead_storage(app)
    if settings.lead_storage_backend == "files":
        app.state.delivery_service = DeliveryService(
            outbox_file=settings.delivery_outbox_file,
            knowledge_base_resolver=app.state.knowledge_base_resolver,
            telegram_bot_token=settings.telegram_bot_token,
            telegram_chat_id=settings.telegram_chat_id,
            telegram_dm_enabled=settings.telegram_dm_enabled,
        )
        app.state.lead_service = LeadService(leads_file=settings.leads_file, delivery_service=app.state.delivery_service)
    app.state.analytics_service = AnalyticsService(
        analytics_file=settings.analytics_file,
        leads_file=settings.leads_file,
        rollup_file=settings.analytics_rollup_file,
        leads_archive_file=settings.leads_archive_file,
        conversations_archive_file=settings.conversations_archive_file,
        postgres_lead_store=app.state.postgres_lead_store,
    )
    app.state.llm_client = build_llm_client(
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
    app.state.system_prompt = get_system_prompt()
    app.state.policy_analyzer = analyze_message
    app.state.ws_manager = ConnectionManager(app.state.session_store)
    app.state.chat_rate_limiter = RateLimiter(limit=settings.chat_rate_limit_per_minute)
    app.state.track_rate_limiter = RateLimiter(limit=settings.track_rate_limit_per_minute)
    app.state.telegram_bridge_service = TelegramBridgeService(
        bot_token=settings.telegram_bot_token,
        group_chat_id=settings.telegram_operators_group_id,
        session_store=app.state.session_store,
        ws_manager=app.state.ws_manager,
        clients_topic_id=settings.telegram_clients_topic_id,
        failures_file=settings.telegram_bridge_failures_file,
        pending_file=settings.telegram_pending_cards_file,
        proxy_url=settings.telegram_proxy_url,
        analytics_service=app.state.analytics_service,
        routing=TelegramRouting(
            legacy_group_id=settings.telegram_operators_group_id,
            legacy_clients_topic_id=settings.telegram_clients_topic_id,
            client_groups_raw=settings.telegram_client_groups,
        ),
    )
    telegram_routing = app.state.telegram_bridge_service.routing
    if app.state.postgres_lead_store is not None:
        app.state.delivery_service.telegram_bridge = app.state.telegram_bridge_service
    if telegram_routing.error:
        # бот продолжает работать, но новые карточки не уходят никому — это надо видеть сразу
        logger.error("telegram_client_groups invalid: %s", telegram_routing.error)

    retry_task = None
    if settings.delivery_retry_enabled:
        retry_task = asyncio.create_task(
            app.state.delivery_service.run_retry_loop(settings.delivery_retry_interval_seconds)
        )
    eviction_task = None
    if settings.session_eviction_enabled:
        eviction_task = asyncio.create_task(
            _run_session_eviction_loop(
                app.state.session_store,
                ttl_seconds=settings.session_ttl_seconds,
                operator_ttl_seconds=settings.operator_session_ttl_seconds,
                interval_seconds=settings.session_eviction_interval_seconds,
                snapshot_file=snapshot_file,
                telegram_bridge_service=app.state.telegram_bridge_service,
                conversations_archive_file=(
                    settings.conversations_archive_file
                    if settings.conversations_archive_enabled
                    else None
                ),
            )
        )
    telegram_bridge_task = None
    telegram_resend_task = None
    if settings.telegram_bridge_enabled:
        telegram_bridge_task = asyncio.create_task(app.state.telegram_bridge_service.run_polling_loop())
        telegram_resend_task = asyncio.create_task(app.state.telegram_bridge_service.run_pending_resend_loop())
    watchdog_task = asyncio.create_task(run_watchdog_loop(app)) if settings.watchdog_enabled else None
    ops_alerts = ops_alerts_from_settings(settings)
    ops_bot_task = (
        asyncio.create_task(run_ops_bot_loop(app, ops_alerts))
        if settings.ops_commands_enabled and ops_alerts.enabled
        else None
    )
    leads_archive_task = None
    if settings.leads_archive_enabled and settings.lead_storage_backend == "files":
        leads_archive_task = asyncio.create_task(
            _run_leads_archive_loop(
                settings.leads_file,
                settings.leads_archive_file,
                retention_days=settings.leads_retention_days,
                interval_seconds=settings.leads_archive_interval_seconds,
            )
        )
    analytics_prune_task = None
    analytics_sync_task = None
    app.state.analytics_funnel_source = None
    if settings.analytics_sync_enabled:
        from .storage.analytics_sync import run_analytics_sync_loop
        analytics_sync_task = asyncio.create_task(
            run_analytics_sync_loop(settings, app.state.knowledge_base_resolver, app.state)
        )
    elif settings.analytics_prune_enabled:
        analytics_prune_task = asyncio.create_task(
            _run_analytics_prune_loop(
                settings.analytics_file,
                settings.analytics_rollup_file,
                retention_days=settings.analytics_message_retention_days,
                interval_seconds=settings.analytics_prune_interval_seconds,
            )
        )

    # реестр фоновых задач: раньше они жили только локальными переменными, и упавшую задачу
    # никто не замечал; preflight (/api/debug/preflight) смотрит сюда.
    app.state.background_tasks = {
        name: task
        for name, task in (
            ("delivery_retry", retry_task),
            ("session_eviction", eviction_task),
            ("telegram_polling", telegram_bridge_task),
            ("telegram_resend", telegram_resend_task),
            ("leads_archive", leads_archive_task),
            ("analytics_prune", analytics_prune_task),
            ("analytics_sync", analytics_sync_task),
            ("watchdog", watchdog_task),
            ("ops_bot", ops_bot_task),
        )
        if task is not None
    }

    # одна строка «с чем поднялись»: по ней после деплоя видно режим, клиентов, Telegram и версию кода
    # (только флаги и счётчики — ни токенов, ни ссылок, ни номеров групп). Наблюдаемость не должна
    # мешать запуску: любой сбой здесь — предупреждение, а не падение приложения.
    try:
        client_ids = (
            sorted(item.name for item in settings.clients_data_dir.iterdir() if item.is_dir())
            if settings.clients_data_dir.exists()
            else []
        )
        bridge = app.state.telegram_bridge_service
        log_event(
            logger,
            logging.INFO,
            "startup_summary",
            app_env=settings.app_env,
            dev_mode=settings.dev_mode,
            log_level=settings.log_level,
            llm_provider=settings.llm_provider,
            llm_client=type(app.state.llm_client).__name__,
            clients=len(client_ids),
            client_ids=",".join(client_ids),
            default_company=settings.default_company_id,
            rag_chunks=rag_index_check(app.state.rag_corpus_statuses)["chunks_loaded"],
            telegram_enabled=bridge.enabled,
            telegram_mode=bridge.routing.mode,
            telegram_groups=len(bridge.routing.groups()),
            telegram_clients_topic=bool(settings.telegram_clients_topic_id),
            telegram_proxy=bool(settings.telegram_proxy_url),
            operator_token_default=settings.operator_token == DEFAULT_OPERATOR_TOKEN,
            tasks=",".join(sorted(app.state.background_tasks)),
            code=code_fingerprint(),
        )
    except Exception as error:  # noqa: BLE001
        logger.warning("startup_summary failed error=%s", type(error).__name__)

    try:
        yield
    finally:
        if app.state.client_access is not None:
            await app.state.client_access.close()
        for bridge_task in (telegram_bridge_task, telegram_resend_task, watchdog_task, ops_bot_task):
            if bridge_task is not None:
                bridge_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await bridge_task
        if eviction_task is not None:
            eviction_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await eviction_task
        if retry_task is not None:
            retry_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await retry_task
        if leads_archive_task is not None:
            leads_archive_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await leads_archive_task
        for task in (analytics_prune_task, analytics_sync_task):
            if task is not None:
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await task
        if snapshot_file is not None:
            final_snapshot_result = await app.state.session_store.snapshot_to(
                snapshot_file,
                ttl_seconds=settings.session_ttl_seconds,
                operator_ttl_seconds=settings.operator_session_ttl_seconds,
            )
            # Тот же пробел, что и в цикле эвикции (см. _run_session_eviction_loop) — тут
            # особенно важно: это последний шанс архивировать CLOSED-сессию перед тем, как
            # процесс реально завершится и она пропадёт насовсем.
            if settings.conversations_archive_enabled:
                for session in final_snapshot_result.dropped:
                    try:
                        archive_session(settings.conversations_archive_file, session)
                    except Exception as error:
                        logger.warning(
                            "conversation archive failed session_id=%s error=%s",
                            session.session_id,
                            type(error).__name__,
                        )


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.postgres_lead_store = None
    app.state.background_tasks = {}
    app.state.analytics_service = None
    try:
        async with _lifespan(app):
            yield
    finally:
        try:
            if app.state.analytics_service is not None:
                await app.state.analytics_service.runner.close()
        finally:
            await close_lead_storage(app)


settings = get_settings()
configure_logging(settings.log_level)

app = FastAPI(
    title="AI Chat Widget MVP",
    lifespan=lifespan,
    docs_url="/docs" if settings.dev_mode else None,
    redoc_url="/redoc" if settings.dev_mode else None,
    openapi_url="/openapi.json" if settings.dev_mode else None,
)
app.add_exception_handler(LeadStorageError, lead_storage_error_handler)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins(),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(chat.router)
app.include_router(leads.router)
app.include_router(analytics.router)
app.include_router(debug.router)
app.include_router(delivery.router)
app.include_router(operator.router)
app.include_router(widget.router)
app.include_router(ws.router)
app.include_router(settings_routes.router)

class RevalidatedStaticFiles(StaticFiles):
    """виджет подключён на сайтах клиентов: без no-cache браузер держит старую копию
    часами после выкатки. no-cache = сверка по ETag на каждой загрузке, без изменений — 304."""

    async def get_response(self, path, scope):
        response = await super().get_response(path, scope)
        response.headers["Cache-Control"] = "no-cache"
        return response


app.mount("/static", RevalidatedStaticFiles(directory=str(settings.widget_path.parent)), name="static")


@app.api_route("/health", methods=["GET", "HEAD"])
async def healthcheck() -> JSONResponse:
    """Проверяет уже загруженное состояние компонентов — без сети и без чтения тяжёлых
    файлов повторно (внешний мониторинг типа Timeweb дёргает это раз в 1-5 минут).

    HTTP-статус: 200 — всё ок; 207 — что-то деградировало, но бот отвечает (mock LLM,
    пустой RAG, недоставленные события); 503 — критично, ни одного клиента не настроено.
    Сама логика проверок — в health_checks.py (общая с /api/debug/preflight).
    """

    checks = collect_health_checks(app, delivery_check=await delivery_health(app))
    overall, http_status = overall_status(checks)

    return JSONResponse(status_code=http_status, content={"status": overall, "checks": checks})


@app.get("/analytics")
async def analytics_page(request: Request):
    # Раньше жёстко требовал token в query (403 без него) — теперь при отсутствии валидной
    # куки/токена просто уводим на /login, а не отдаём голую JSON-ошибку на попытку открыть
    # страницу в браузере. verify_operator_token по-прежнему принимает header/query для
    # прямых API-вызовов — тут просто не даём ей кинуть исключение наружу.
    try:
        principal = await authenticate(request)
    except HTTPException as error:
        if error.status_code == 503:
            raise
        return RedirectResponse(url=f"/login?next={request.url.path}")
    resolver = request.app.state.knowledge_base_resolver
    company_ids = resolver.company_ids()
    default_company_id = settings.analytics_default_company_id
    if default_company_id not in company_ids:
        default_company_id = resolver.default_company_id
    if not principal.owner:
        default_company_id = principal.company_id
        company_ids = [principal.company_id]
    return HTMLResponse(
        render_analytics_panel(
            default_company_id=default_company_id,
            show_company_selector=False,
            known_company_ids=company_ids,
            company_contexts={cid: resolver.get(cid, fallback=False).company.model_dump(
                include={"company_name", "website_url", "allowed_domains"}) for cid in company_ids},
        )
    )


@app.get("/backstage")
async def backstage_page(request: Request):
    # Полный список нужен владельцу для переключения между зарегистрированными клиентами.
    try:
        principal = await authenticate(request)
    except HTTPException as error:
        if error.status_code == 503:
            raise
        return RedirectResponse(url=f"/login?next={request.url.path}")
    if not principal.owner:
        raise HTTPException(status_code=403, detail="Только для владельца")
    resolver = request.app.state.knowledge_base_resolver
    company_ids = resolver.company_ids()
    default_company_id = settings.backstage_default_company_id
    if default_company_id not in company_ids:
        default_company_id = resolver.default_company_id
    return HTMLResponse(
        render_analytics_panel(
            default_company_id=default_company_id,
            show_company_selector=True,
            known_company_ids=company_ids,
            company_contexts={cid: resolver.get(cid, fallback=False).company.model_dump(
                include={"company_name", "website_url", "allowed_domains"}) for cid in company_ids},
        )
    )


@app.get("/login", response_class=HTMLResponse)
async def login_page(request: Request) -> str:
    next_path = sanitize_next_path(request.query_params.get("next") or "/analytics")
    return render_login_page(next_path=next_path, client_login_enabled=settings.client_login_enabled)


@app.post("/login")
async def login_submit(request: Request):
    if not request.app.state.login_rate_limiter.allow(client_ip(request, trusted_proxy_count=settings.trusted_proxy_count)):
        raise HTTPException(status_code=429, detail="Слишком много попыток входа. Попробуйте позже.")
    if settings.client_login_enabled:
        require_same_origin(request)
    form = await request.form()
    password = str(form.get("password") or "")
    username = str(form.get("username") or "").strip()
    next_path = sanitize_next_path(str(form.get("next") or "/analytics"))
    token = None
    if username and settings.client_login_enabled:
        service = request.app.state.client_access
        if service is None:
            raise HTTPException(status_code=503, detail="Вход сотрудников временно недоступен")
        try:
            token = await service.login(username, password)
        except Exception:
            raise HTTPException(status_code=503, detail="Вход сотрудников временно недоступен") from None
        valid = token is not None
    else:
        valid = not username and bool(settings.operator_token) and hmac.compare_digest(password.encode(), settings.operator_token.encode())
    if not valid:
        return HTMLResponse(render_login_page(error=True, next_path=next_path,
                            client_login_enabled=settings.client_login_enabled), status_code=401)

    response = RedirectResponse(url="/analytics" if token else next_path, status_code=303)
    response.delete_cookie(OPERATOR_COOKIE_NAME if token else CLIENT_COOKIE_NAME)
    response.set_cookie(
        key=CLIENT_COOKIE_NAME if token else OPERATOR_COOKIE_NAME,
        value=token or settings.operator_token,
        httponly=True,
        samesite="lax",
        # secure только когда реально пришли по https (прод за nginx) — иначе локальный http
        # тест (localhost:8000) браузер бы просто тихо не принял куку, залогиниться нельзя.
        secure=(bool(token) and not settings.dev_mode) or request.url.scheme == "https" or request.headers.get("x-forwarded-proto") == "https",
        max_age=settings.client_login_hours * 3600 if token else 60 * 60 * 24 * 30,
    )
    return response


@app.post("/logout")
async def logout_submit(request: Request) -> RedirectResponse:
    if settings.client_login_enabled:
        require_same_origin(request)
    response = RedirectResponse(url="/login", status_code=303)
    token = request.cookies.get(CLIENT_COOKIE_NAME)
    if token and settings.client_login_enabled:
        try:
            if request.app.state.client_access is None:
                raise RuntimeError
            await request.app.state.client_access.logout(token)
        except Exception:
            response = JSONResponse(status_code=503, content={"detail": "Не удалось отозвать сессию. Попробуйте позже."})
    response.delete_cookie(OPERATOR_COOKIE_NAME)
    response.delete_cookie(CLIENT_COOKIE_NAME)
    return response


@app.get("/demo/demo.html")
async def demo_page() -> FileResponse:
    return FileResponse(Path(settings.demo_dir) / "demo.html")


@app.get("/demo/external-site.html")
async def external_demo_page() -> FileResponse:
    return FileResponse(Path(settings.demo_dir) / "external-site.html")
