"""Tests for the API layer (auth, client, websocket)."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.api.auth import AuthManager, AuthenticationError
from src.api.client import TradovateClient
from src.api.websocket import (
    MarketDataWebSocket,
    TradingWebSocket,
    TradovateWebSocket,
)
from src.config import AppConfig


def _make_config(**overrides) -> AppConfig:
    base = {
        "mode": "demo",
        "tradovate": {
            "name": "testuser",
            "password": "testpass",
            "cid": "8",
            "sec": "testsecret",
        },
        "claude": {"api_key": "sk-ant-test"},
        "symbols": [{"name": "ESH6", "product_name": "ES"}],
    }
    base.update(overrides)
    return AppConfig(**base)


def _mock_session_with_response(return_value: dict, status: int = 200):
    """Create a mock aiohttp session that returns a fixed response."""
    mock_resp = MagicMock()
    mock_resp.status = status
    mock_resp.json = AsyncMock(return_value=return_value)

    ctx = AsyncMock()
    ctx.__aenter__ = AsyncMock(return_value=mock_resp)
    ctx.__aexit__ = AsyncMock(return_value=False)

    mock_session = MagicMock()
    mock_session.closed = False
    mock_session.post = MagicMock(return_value=ctx)
    mock_session.request = MagicMock(return_value=ctx)
    return mock_session


# ── AuthManager Tests ───────────────────────────────────────


class TestAuthManager:
    def test_not_authenticated_initially(self):
        cfg = _make_config()
        auth = AuthManager(cfg)
        assert auth.is_authenticated is False

    def test_access_token_raises_when_not_authed(self):
        cfg = _make_config()
        auth = AuthManager(cfg)
        with pytest.raises(AuthenticationError):
            _ = auth.access_token

    def test_user_id_raises_when_not_authed(self):
        cfg = _make_config()
        auth = AuthManager(cfg)
        with pytest.raises(AuthenticationError):
            _ = auth.user_id

    @pytest.mark.asyncio
    async def test_authenticate_success(self):
        cfg = _make_config()
        auth = AuthManager(cfg)

        exp = (datetime.now(UTC) + timedelta(minutes=90)).isoformat()
        mock_session = _mock_session_with_response({
            "accessToken": "test-token-123",
            "mdAccessToken": "md-token-456",
            "userId": 42,
            "name": "testuser",
            "expirationTime": exp,
        })
        auth._session = mock_session

        await auth.authenticate()

        assert auth.is_authenticated
        assert auth.access_token == "test-token-123"
        assert auth.md_access_token == "md-token-456"
        assert auth.user_id == 42

    @pytest.mark.asyncio
    async def test_authenticate_error(self):
        cfg = _make_config()
        auth = AuthManager(cfg)

        mock_session = _mock_session_with_response(
            {"errorText": "Invalid credentials"}
        )
        auth._session = mock_session

        with pytest.raises(AuthenticationError):
            await auth.authenticate()

    def test_headers_property(self):
        cfg = _make_config()
        auth = AuthManager(cfg)
        auth._access_token = "my-token"
        headers = auth.headers
        assert headers["Authorization"] == "Bearer my-token"
        assert headers["Content-Type"] == "application/json"


# ── TradovateClient Tests ──────────────────────────────────


class TestTradovateClient:
    def _make_client(
        self, response: dict | None = None, status: int = 200
    ) -> tuple[TradovateClient, AuthManager]:
        cfg = _make_config()
        auth = AuthManager(cfg)
        auth._access_token = "test-token"
        client = TradovateClient(cfg, auth)
        if response is not None:
            client._session = _mock_session_with_response(response, status)
        return client, auth

    @pytest.mark.asyncio
    async def test_place_order_sets_is_automated(self):
        client, _ = self._make_client(
            {"orderId": 123, "failureReason": "Success"}
        )

        order = {
            "accountId": 1,
            "action": "Buy",
            "symbol": "ESH6",
            "orderQty": 1,
            "orderType": "Market",
        }
        result = await client.place_order(order)
        assert result["orderId"] == 123
        # isAutomated should have been set on the dict
        assert order["isAutomated"] is True

    @pytest.mark.asyncio
    async def test_cancel_order(self):
        client, _ = self._make_client({"commandId": 456})
        result = await client.cancel_order(order_id=789)
        assert result["commandId"] == 456

    @pytest.mark.asyncio
    async def test_get_accounts(self):
        client, _ = self._make_client([{"id": 1, "name": "DEMO123"}])
        result = await client.get_accounts()
        assert result[0]["name"] == "DEMO123"

    @pytest.mark.asyncio
    async def test_find_contract(self):
        client, _ = self._make_client({"id": 100, "name": "ESH6"})
        result = await client.find_contract("ESH6")
        assert result["name"] == "ESH6"

    @pytest.mark.asyncio
    async def test_base_url_from_config(self):
        client_demo, _ = self._make_client()
        assert "demo" in client_demo._base_url

        cfg_live = _make_config(mode="live")
        auth_live = AuthManager(cfg_live)
        auth_live._access_token = "t"
        client_live = TradovateClient(cfg_live, auth_live)
        assert "live" in client_live._base_url


# ── WebSocket Tests ─────────────────────────────────────────


class TestTradovateWebSocket:
    def test_event_handler_registration(self):
        ws = TradovateWebSocket("wss://test", "token", "test")
        handler = MagicMock()
        ws.on("props", handler)
        assert "props" in ws._event_handlers
        assert handler in ws._event_handlers["props"]

    def test_multiple_handlers_same_event(self):
        ws = TradovateWebSocket("wss://test", "token", "test")
        h1 = MagicMock()
        h2 = MagicMock()
        ws.on("md", h1)
        ws.on("md", h2)
        assert len(ws._event_handlers["md"]) == 2

    @pytest.mark.asyncio
    async def test_handle_response_message(self):
        ws = TradovateWebSocket("wss://test", "token", "test")
        future: asyncio.Future = asyncio.get_event_loop().create_future()
        ws._pending[5] = future

        await ws._handle_message({"i": 5, "s": 200, "d": {"orderId": 999}})

        assert future.done()
        assert future.result() == {"orderId": 999}

    @pytest.mark.asyncio
    async def test_handle_response_error(self):
        ws = TradovateWebSocket("wss://test", "token", "test")
        future: asyncio.Future = asyncio.get_event_loop().create_future()
        ws._pending[6] = future

        await ws._handle_message({"i": 6, "s": 400, "d": "Bad request"})

        assert future.done()
        with pytest.raises(Exception):
            future.result()

    @pytest.mark.asyncio
    async def test_handle_event_dispatches(self):
        ws = TradovateWebSocket("wss://test", "token", "test")
        received = []
        ws.on("props", lambda d: received.append(d))

        await ws._handle_message(
            {"e": "props", "d": {"entityType": "order", "entity": {"id": 1}}}
        )

        assert len(received) == 1
        assert received[0]["entityType"] == "order"

    @pytest.mark.asyncio
    async def test_close_cancels_pending(self):
        ws = TradovateWebSocket("wss://test", "token", "test")
        future: asyncio.Future = asyncio.get_event_loop().create_future()
        ws._pending[7] = future

        await ws.close()

        assert future.cancelled()
        assert len(ws._pending) == 0

    def test_update_auth_token(self):
        ws = TradovateWebSocket("wss://test", "token1", "test")
        assert ws._auth_token == "token1"
        ws.update_auth_token("token2")
        assert ws._auth_token == "token2"


class TestMarketDataWebSocket:
    def test_chart_subscription_tracking(self):
        ws = MarketDataWebSocket("wss://test", "token")
        ws._chart_subscriptions["ESH6"] = 42
        assert "ESH6" in ws._chart_subscriptions

    @pytest.mark.asyncio
    async def test_cancel_chart_removes_subscription(self):
        ws = MarketDataWebSocket("wss://test", "token")
        ws._chart_subscriptions["ESH6"] = 42

        with patch.object(ws, "send_request", new_callable=AsyncMock, return_value={}):
            await ws.cancel_chart("ESH6")

        assert "ESH6" not in ws._chart_subscriptions

    @pytest.mark.asyncio
    async def test_cancel_chart_nonexistent(self):
        ws = MarketDataWebSocket("wss://test", "token")
        result = await ws.cancel_chart("UNKNOWN")
        assert result is None


class TestTradingWebSocket:
    def test_instantiation(self):
        ws = TradingWebSocket("wss://test", "token")
        assert ws._name == "trading"
