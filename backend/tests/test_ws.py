"""вебсокет-канал живого чата (/ws/chat/{session_id}) — тот путь, которым виджет реально
шлёт сообщения клиента, пока статус HUMAN_ACTIVE и соединение открыто (см. widget.js
sendText). Живой баг (ручное тестирование пользователем, 2026-08-28): лид-детект для
HUMAN_ACTIVE был добавлен только в REST-ветку handle_message — через этот вебсокет
сообщения вообще не доходили до неё, контакт клиента терялся молча."""

from app.models import SessionStatus

from .test_chat_service import _FakeTelegramBridge


def test_ws_chat_captures_lead_when_client_gives_contact_while_human_active(test_client) -> None:
    fake_bridge = _FakeTelegramBridge()
    test_client.app.state.telegram_bridge_service = fake_bridge

    session_id = test_client.post(
        "/api/chat/message",
        json={"company_id": "rosh_demo", "session_id": None, "message": "привет"},
    ).json()["session_id"]
    test_client.app.state.session_store._sessions[session_id].status = SessionStatus.HUMAN_ACTIVE

    with test_client.websocket_connect(f"/ws/chat/{session_id}?company_id=rosh_demo") as ws:
        ws.send_text("Леха, 89991234567")

    stored_session = test_client.app.state.session_store._sessions[session_id]
    assert stored_session.lead_requested is True
    assert stored_session.status == SessionStatus.HUMAN_ACTIVE

    assert fake_bridge.forwarded == [(session_id, "Леха, 89991234567")]
    assert fake_bridge.queue_cards == []
    assert len(fake_bridge.client_cards) == 1
    assert "Леха" in fake_bridge.client_cards[0]

    session_response = test_client.get(f"/api/chat/session/{session_id}")
    messages = session_response.json()["messages"]
    assert messages[-1]["role"] == "user"
    assert messages[-1]["text"] == "Леха, 89991234567"


def test_ws_chat_does_not_duplicate_lead_on_repeated_contact(test_client) -> None:
    fake_bridge = _FakeTelegramBridge()
    test_client.app.state.telegram_bridge_service = fake_bridge

    session_id = test_client.post(
        "/api/chat/message",
        json={"company_id": "rosh_demo", "session_id": None, "message": "привет"},
    ).json()["session_id"]
    test_client.app.state.session_store._sessions[session_id].status = SessionStatus.HUMAN_ACTIVE

    with test_client.websocket_connect(f"/ws/chat/{session_id}?company_id=rosh_demo") as ws:
        ws.send_text("Леха, 89991234567")
        ws.send_text("мой номер 89991234567")

    assert len(fake_bridge.client_cards) == 1


def test_ws_chat_without_contact_does_not_create_lead(test_client) -> None:
    fake_bridge = _FakeTelegramBridge()
    test_client.app.state.telegram_bridge_service = fake_bridge

    session_id = test_client.post(
        "/api/chat/message",
        json={"company_id": "rosh_demo", "session_id": None, "message": "привет"},
    ).json()["session_id"]
    test_client.app.state.session_store._sessions[session_id].status = SessionStatus.HUMAN_ACTIVE

    with test_client.websocket_connect(f"/ws/chat/{session_id}?company_id=rosh_demo") as ws:
        ws.send_text("когда откроетесь?")

    stored_session = test_client.app.state.session_store._sessions[session_id]
    assert stored_session.lead_requested is False
    assert fake_bridge.client_cards == []


def test_ws_chat_rejects_closed_session_and_message_limit_on_handshake(test_client) -> None:
    """Регрессия #6: client_ws не должен пускать на handshake сессию в CLOSED или при
    достижении MAX_SESSION_MESSAGES."""

    import pytest
    from starlette.websockets import WebSocketDisconnect

    from app.routes.chat_utils import MAX_SESSION_MESSAGES

    session_id = test_client.post(
        "/api/chat/message",
        json={"company_id": "rosh_demo", "session_id": None, "message": "привет"},
    ).json()["session_id"]
    stored = test_client.app.state.session_store._sessions[session_id]
    stored.status = SessionStatus.CLOSED

    with pytest.raises(WebSocketDisconnect) as closed_err:
        with test_client.websocket_connect(f"/ws/chat/{session_id}?company_id=rosh_demo"):
            pass
    assert closed_err.value.code == 4404

    stored.status = SessionStatus.HUMAN_ACTIVE
    stored.message_count = MAX_SESSION_MESSAGES
    with pytest.raises(WebSocketDisconnect) as limit_err:
        with test_client.websocket_connect(f"/ws/chat/{session_id}?company_id=rosh_demo"):
            pass
    assert limit_err.value.code == 4404
    assert stored.status == SessionStatus.CLOSED


def test_ws_chat_closes_on_operator_close_and_blocks_post_close_or_limit_messages(test_client) -> None:
    """Регрессия #6: закрытие сессии оператором отправляет operator_left и закрывает WS
    клиента; сообщения в закрытую или исчерпавшую лимит сессию не сохраняются и не создают лид."""

    import pytest
    from starlette.websockets import WebSocketDisconnect

    from app.routes.chat_utils import MAX_SESSION_MESSAGES

    fake_bridge = _FakeTelegramBridge()
    test_client.app.state.telegram_bridge_service = fake_bridge

    session_id = test_client.post(
        "/api/chat/message",
        json={"company_id": "rosh_demo", "session_id": None, "message": "привет"},
    ).json()["session_id"]
    stored = test_client.app.state.session_store._sessions[session_id]
    stored.status = SessionStatus.HUMAN_ACTIVE

    with test_client.websocket_connect(f"/ws/chat/{session_id}?company_id=rosh_demo") as ws:
        token = test_client.app.state.settings.operator_token
        close_res = test_client.post(
            f"/api/operator/sessions/{session_id}/close",
            headers={"x-operator-token": token},
        )
        assert close_res.status_code == 200
        left_event = ws.receive_json()
        assert left_event["type"] == "operator_left"
        with pytest.raises(WebSocketDisconnect):
            ws.receive_text()

    assert stored.status == SessionStatus.CLOSED

    # Сессия переведена в HUMAN_ACTIVE и достигла MAX_SESSION_MESSAGES - 1; следующее сообщение
    # проходит, а последующее закрывает WS с 4404 без записи, пересылки в ТГ и лида.
    stored.status = SessionStatus.HUMAN_ACTIVE
    stored.message_count = MAX_SESSION_MESSAGES - 1
    messages_before = len(stored.messages)
    with test_client.websocket_connect(f"/ws/chat/{session_id}?company_id=rosh_demo") as ws:
        ws.send_text("предпоследнее сообщение")
        ws.send_text("Иван, 89991234567")
        with pytest.raises(WebSocketDisconnect) as err:
            ws.receive_text()
        assert err.value.code == 4404

    assert stored.status == SessionStatus.CLOSED
    assert len(stored.messages) == messages_before + 1
    assert stored.lead_requested is False
    assert fake_bridge.forwarded == [(session_id, "предпоследнее сообщение")]
    assert fake_bridge.client_cards == []
