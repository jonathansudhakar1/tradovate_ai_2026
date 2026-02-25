"""Tradovate market data provider.

Wraps MarketDataWebSocket and translates events into MarketDataCollector
updates.  Extracted from TradingBot to share a common interface with
SchwabMarketDataProvider.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Coroutine
from typing import Any

from src.api.websocket import MarketDataWebSocket
from src.data.market_data import MarketDataCollector
from src.utils.logging import get_logger

log = get_logger("trader.tradovate_md")


class TradovateMarketDataProvider:
    """Streams Tradovate market data (quotes + charts) into MarketDataCollector."""

    def __init__(
        self,
        md_ws_url: str,
        md_token: str,
        market_data: MarketDataCollector,
        timeframes: dict[str, int],
    ) -> None:
        self._md_ws_url = md_ws_url
        self._md_token = md_token
        self._market_data = market_data
        self._timeframes = timeframes
        self._ws: MarketDataWebSocket | None = None

        self._on_new_bar: Callable[[str], Coroutine[Any, Any, None]] | None = None

    def set_on_new_bar_callback(
        self, callback: Callable[[str], Coroutine[Any, Any, None]]
    ) -> None:
        """Register callback invoked when a new primary (5min) bar completes."""
        self._on_new_bar = callback

    @property
    def ws(self) -> MarketDataWebSocket | None:
        """The underlying WebSocket (for reconnect token updates, etc.)."""
        return self._ws

    async def connect(self) -> None:
        """Connect and authorize the market data WebSocket."""
        self._ws = MarketDataWebSocket(self._md_ws_url, self._md_token)
        await self._ws.connect_with_retry()
        log.info("tradovate_market_ws_connected")

        # Register event handlers
        self._ws.on("md", self._handle_quote_event)
        self._ws.on("chart", self._handle_chart_event)

    async def subscribe(
        self,
        symbol: str,
        primary_interval: int,
        additional_timeframes: dict[str, int],
    ) -> None:
        """Subscribe to quotes and charts for a symbol."""
        if not self._ws:
            raise RuntimeError("Not connected. Call connect() first.")

        # Subscribe to quotes
        await self._ws.subscribe_quote(symbol)

        # Subscribe to primary timeframe chart (e.g. 5min)
        result = await self._ws.subscribe_chart(
            symbol,
            bar_interval=primary_interval,
            bar_unit="MinuteBar",
            lookback_bars=200,
        )
        rt_id = result.get("realtimeId", 0)
        self._market_data.set_chart_subscription(symbol, "5min", rt_id)

        # Subscribe to additional timeframes
        for tf_name, tf_minutes in additional_timeframes.items():
            if tf_minutes >= 1440:
                unit = "DailyBar"
                interval_val = 1
            else:
                unit = "MinuteBar"
                interval_val = tf_minutes

            result = await self._ws.subscribe_chart(
                symbol,
                bar_interval=interval_val,
                bar_unit=unit,
                lookback_bars=200,
            )
            rt_id = result.get("realtimeId", 0)
            self._market_data.set_chart_subscription(symbol, tf_name, rt_id)

        log.info("tradovate_subscribed", symbol=symbol)

    async def unsubscribe(self, symbol: str) -> None:
        """Cancel subscriptions for a symbol."""
        if not self._ws:
            return

        # Cancel chart subscriptions
        subs_to_cancel = [
            (sym, tf, rt_id)
            for (sym, tf), rt_id
            in list(self._market_data._chart_subscriptions.items())
            if sym == symbol
        ]
        for sym, tf, rt_id in subs_to_cancel:
            try:
                await self._ws.send_request(
                    "md/cancelChart", {"subscriptionId": rt_id}
                )
            except Exception as e:
                log.warning(
                    "tradovate_cancel_chart_failed",
                    symbol=symbol,
                    timeframe=tf,
                    error=str(e),
                )
            self._market_data._chart_subscriptions.pop((sym, tf), None)

        # Unsubscribe quote
        try:
            await self._ws.unsubscribe_quote(symbol)
        except Exception as e:
            log.warning(
                "tradovate_unsubscribe_quote_failed",
                symbol=symbol,
                error=str(e),
            )

    async def resubscribe(
        self,
        symbol: str,
        primary_interval: int,
        additional_timeframes: dict[str, int],
    ) -> None:
        """Re-subscribe after reconnect or rollover."""
        await self.subscribe(symbol, primary_interval, additional_timeframes)

    def update_auth_token(self, token: str) -> None:
        """Update the auth token (after renewal or reconnect)."""
        self._md_token = token
        if self._ws:
            self._ws.update_auth_token(token)

    async def close(self) -> None:
        """Close the WebSocket."""
        if self._ws:
            try:
                await self._ws.cancel_all_subscriptions()
                await self._ws.close()
            except Exception:
                pass
        log.info("tradovate_market_ws_closed")

    def set_on_reconnect(
        self, callback: Callable[[], Coroutine[Any, Any, None]]
    ) -> None:
        """Register a reconnect callback."""
        if self._ws:
            self._ws.on_reconnect(callback)

    # ── Event handlers ───────────────────────────────────────

    def _handle_quote_event(self, data: dict) -> None:
        """Handle market data quote events."""
        self._market_data.handle_quote_event(data)

    def _handle_chart_event(self, data: dict) -> None:
        """Handle market data chart events.

        Routes chart data to the correct symbol/timeframe based on
        realtimeId subscription tracking.
        """
        charts = data.get("charts", [data])
        for chart in charts:
            rt_id = chart.get("id", 0)
            for (symbol, tf), sub_id in self._market_data._chart_subscriptions.items():
                if sub_id == rt_id:
                    new_bar = self._market_data.handle_chart_event(chart, symbol, tf)
                    if new_bar and tf == "5min" and self._on_new_bar:
                        asyncio.get_event_loop().create_task(
                            self._on_new_bar(symbol)
                        )
                    break
