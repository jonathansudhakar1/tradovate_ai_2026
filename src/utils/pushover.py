"""Pushover push notification integration."""

from __future__ import annotations

import aiohttp

from src.utils.logging import get_logger

log = get_logger("trader.pushover")

PUSHOVER_API_URL = "https://api.pushover.net/1/messages.json"

_ACTION_COLORS = {
    "buy": ("#2ecc71", "BUY"),
    "sell": ("#e74c3c", "SELL"),
    "close_position": ("#f39c12", "CLOSE"),
}


class PushoverNotifier:
    """Fire-and-forget Pushover notifications for trade signals and fills.

    All public methods catch exceptions internally — notifications must
    never disrupt the trading loop.
    """

    def __init__(self, token: str, user: str) -> None:
        self._token = token
        self._user = user
        self._session: aiohttp.ClientSession | None = None

    async def notify_signal(
        self,
        symbol: str,
        action: str,
        confidence: float,
        reasoning: str,
        current_price: float,
    ) -> None:
        """Send a notification for a trade signal (buy/sell/close)."""
        color, label = _ACTION_COLORS.get(action, ("#999999", action.upper()))
        title = f"Signal: {label} {symbol}"

        truncated = reasoning[:200] + ("..." if len(reasoning) > 200 else "")
        message = (
            f"<font color=\"{color}\"><b>{label}</b></font> {symbol}\n"
            f"<b>Price:</b> {current_price}\n"
            f"<b>Confidence:</b> {confidence:.0%}\n"
            f"<b>Reasoning:</b> {truncated}"
        )
        await self._send(title, message)

    async def notify_fill(
        self,
        symbol: str,
        action: str,
        qty: int,
        price: float,
        pnl: float | None = None,
    ) -> None:
        """Send a notification for an order fill."""
        action_upper = action.upper() if action else "FILL"

        if pnl is not None:
            title = f"Closed: {action_upper} {symbol}"
            pnl_color = "#2ecc71" if pnl >= 0 else "#e74c3c"
            pnl_label = "Profit" if pnl >= 0 else "Loss"
            message = (
                f"<b>{action_upper}</b> {qty}x {symbol} @ {price}\n"
                f"<font color=\"{pnl_color}\"><b>{pnl_label}:</b> ${pnl:+.2f}</font>"
            )
        else:
            title = f"Fill: {action_upper} {symbol}"
            message = f"<b>{action_upper}</b> {qty}x {symbol} @ {price}"

        await self._send(title, message)

    async def notify_eod_flatten(
        self,
        symbol: str,
        net_pos: int,
    ) -> None:
        """Send a notification when a position is force-flattened at EOD."""
        direction = "LONG" if net_pos > 0 else "SHORT"
        title = f"EOD Flatten: {symbol}"
        message = (
            f"<font color=\"#e74c3c\"><b>EOD FLATTEN</b></font> {symbol}\n"
            f"<b>Position:</b> {direction} {abs(net_pos)} contract(s)\n"
            f"<b>Reason:</b> Automatic end-of-day position close"
        )
        await self._send(title, message)

    async def _send(self, title: str, message: str) -> None:
        """POST to Pushover API. Logs warnings on failure, never raises."""
        try:
            if self._session is None:
                self._session = aiohttp.ClientSession()

            payload = {
                "token": self._token,
                "user": self._user,
                "title": title,
                "message": message,
                "html": "1",
            }
            async with self._session.post(PUSHOVER_API_URL, data=payload) as resp:
                if resp.status != 200:
                    body = await resp.text()
                    log.warning(
                        "pushover_send_failed",
                        status=resp.status,
                        body=body[:200],
                    )
                else:
                    log.debug("pushover_sent", title=title)
        except Exception as e:
            log.warning("pushover_error", error=str(e))

    async def close(self) -> None:
        """Close the underlying HTTP session."""
        if self._session:
            await self._session.close()
            self._session = None
