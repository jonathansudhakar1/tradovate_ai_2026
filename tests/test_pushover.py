"""Tests for Pushover notification integration."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.utils.pushover import PushoverNotifier


@pytest.fixture
def notifier():
    return PushoverNotifier(token="test_token", user="test_user")


class TestNotifySignal:

    @pytest.mark.asyncio
    async def test_buy_signal(self, notifier):
        """Buy signal sends green-colored HTML with correct title."""
        with patch.object(notifier, "_send", new_callable=AsyncMock) as mock_send:
            await notifier.notify_signal(
                symbol="MGCJ6",
                action="buy",
                confidence=0.85,
                reasoning="Strong uptrend with support at 2050",
                current_price=2065.5,
            )

            mock_send.assert_called_once()
            title, message = mock_send.call_args.args
            assert title == "Signal: BUY MGCJ6"
            assert '<font color="#2ecc71"><b>BUY</b></font>' in message
            assert "2065.5" in message
            assert "85%" in message
            assert "Strong uptrend" in message

    @pytest.mark.asyncio
    async def test_sell_signal(self, notifier):
        """Sell signal sends red-colored HTML."""
        with patch.object(notifier, "_send", new_callable=AsyncMock) as mock_send:
            await notifier.notify_signal(
                symbol="ESH6",
                action="sell",
                confidence=0.72,
                reasoning="Bearish reversal",
                current_price=5100.25,
            )

            title, message = mock_send.call_args.args
            assert title == "Signal: SELL ESH6"
            assert '<font color="#e74c3c"><b>SELL</b></font>' in message

    @pytest.mark.asyncio
    async def test_close_position_signal(self, notifier):
        """Close position signal sends amber-colored HTML."""
        with patch.object(notifier, "_send", new_callable=AsyncMock) as mock_send:
            await notifier.notify_signal(
                symbol="MNQH6",
                action="close_position",
                confidence=0.9,
                reasoning="Take profit",
                current_price=20100.0,
            )

            title, message = mock_send.call_args.args
            assert title == "Signal: CLOSE MNQH6"
            assert '<font color="#f39c12"><b>CLOSE</b></font>' in message

    @pytest.mark.asyncio
    async def test_long_reasoning_truncated(self, notifier):
        """Reasoning longer than 200 chars is truncated."""
        with patch.object(notifier, "_send", new_callable=AsyncMock) as mock_send:
            long_reasoning = "A" * 300
            await notifier.notify_signal(
                symbol="MGCJ6",
                action="buy",
                confidence=0.8,
                reasoning=long_reasoning,
                current_price=2065.0,
            )

            _, message = mock_send.call_args.args
            assert "..." in message
            # Should contain first 200 chars but not all 300
            assert "A" * 200 in message
            assert "A" * 300 not in message


class TestNotifyFill:

    @pytest.mark.asyncio
    async def test_opening_fill(self, notifier):
        """Opening fill (no PnL) shows qty and price."""
        with patch.object(notifier, "_send", new_callable=AsyncMock) as mock_send:
            await notifier.notify_fill(
                symbol="MGCJ6",
                action="Buy",
                qty=1,
                price=2065.5,
                pnl=None,
            )

            title, message = mock_send.call_args.args
            assert title == "Fill: BUY MGCJ6"
            assert "1x" in message
            assert "2065.5" in message
            # No PnL in opening fill
            assert "Profit" not in message
            assert "Loss" not in message

    @pytest.mark.asyncio
    async def test_closing_fill_profit(self, notifier):
        """Closing fill with profit shows green PnL."""
        with patch.object(notifier, "_send", new_callable=AsyncMock) as mock_send:
            await notifier.notify_fill(
                symbol="MGCJ6",
                action="Sell",
                qty=1,
                price=2070.0,
                pnl=45.0,
            )

            title, message = mock_send.call_args.args
            assert title == "Closed: SELL MGCJ6"
            assert '<font color="#2ecc71">' in message
            assert "Profit" in message
            assert "+45.00" in message

    @pytest.mark.asyncio
    async def test_closing_fill_loss(self, notifier):
        """Closing fill with loss shows red PnL."""
        with patch.object(notifier, "_send", new_callable=AsyncMock) as mock_send:
            await notifier.notify_fill(
                symbol="ESH6",
                action="Buy",
                qty=1,
                price=5095.0,
                pnl=-62.5,
            )

            title, message = mock_send.call_args.args
            assert title == "Closed: BUY ESH6"
            assert '<font color="#e74c3c">' in message
            assert "Loss" in message
            assert "-62.50" in message


class TestNotifyEodFlatten:

    @pytest.mark.asyncio
    async def test_eod_flatten_long(self, notifier):
        """EOD flatten notification for a long position."""
        with patch.object(notifier, "_send", new_callable=AsyncMock) as mock_send:
            await notifier.notify_eod_flatten(symbol="MGCJ6", net_pos=2)

            title, message = mock_send.call_args.args
            assert title == "EOD Flatten: MGCJ6"
            assert "LONG" in message
            assert "2 contract" in message
            assert "EOD FLATTEN" in message
            assert '<font color="#e74c3c">' in message

    @pytest.mark.asyncio
    async def test_eod_flatten_short(self, notifier):
        """EOD flatten notification for a short position."""
        with patch.object(notifier, "_send", new_callable=AsyncMock) as mock_send:
            await notifier.notify_eod_flatten(symbol="ESH6", net_pos=-1)

            title, message = mock_send.call_args.args
            assert title == "EOD Flatten: ESH6"
            assert "SHORT" in message
            assert "1 contract" in message


class TestSend:

    @pytest.mark.asyncio
    async def test_successful_send(self, notifier):
        """Successful POST to Pushover API."""
        mock_resp = AsyncMock()
        mock_resp.status = 200

        mock_session = AsyncMock()
        mock_session.post.return_value.__aenter__.return_value = mock_resp

        notifier._session = mock_session

        await notifier._send("Test Title", "Test message")

        mock_session.post.assert_called_once()
        call_kwargs = mock_session.post.call_args
        payload = call_kwargs.kwargs.get("data") or call_kwargs.args[1] if len(call_kwargs.args) > 1 else call_kwargs.kwargs["data"]
        assert payload["token"] == "test_token"
        assert payload["user"] == "test_user"
        assert payload["html"] == "1"

    @pytest.mark.asyncio
    async def test_api_error_does_not_raise(self, notifier):
        """Non-200 response logs warning but doesn't raise."""
        mock_resp = AsyncMock()
        mock_resp.status = 400
        mock_resp.text = AsyncMock(return_value="invalid token")

        mock_session = AsyncMock()
        mock_session.post.return_value.__aenter__.return_value = mock_resp

        notifier._session = mock_session

        # Should not raise
        await notifier._send("Test", "msg")

    @pytest.mark.asyncio
    async def test_network_error_does_not_raise(self, notifier):
        """Network exception is caught, doesn't propagate."""
        mock_session = AsyncMock()
        mock_session.post.side_effect = Exception("Connection refused")

        notifier._session = mock_session

        # Should not raise
        await notifier._send("Test", "msg")

    @pytest.mark.asyncio
    async def test_lazy_session_creation(self):
        """Session is created lazily on first _send() call."""
        notifier = PushoverNotifier(token="t", user="u")
        assert notifier._session is None

        with patch("src.utils.pushover.aiohttp.ClientSession") as mock_cls:
            mock_session = AsyncMock()
            mock_resp = AsyncMock()
            mock_resp.status = 200
            mock_session.post.return_value.__aenter__.return_value = mock_resp
            mock_cls.return_value = mock_session

            await notifier._send("Test", "msg")

            mock_cls.assert_called_once()
            assert notifier._session is mock_session


class TestClose:

    @pytest.mark.asyncio
    async def test_close_with_session(self, notifier):
        """close() closes the aiohttp session."""
        mock_session = AsyncMock()
        notifier._session = mock_session

        await notifier.close()

        mock_session.close.assert_called_once()
        assert notifier._session is None

    @pytest.mark.asyncio
    async def test_close_without_session(self, notifier):
        """close() is safe when no session exists."""
        await notifier.close()  # Should not raise
