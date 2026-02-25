"""WebSocket clients for Tradovate real-time trading and market data."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable
from typing import Any

from websockets.asyncio.client import ClientConnection, connect as ws_connect
from websockets.exceptions import ConnectionClosed, InvalidStatus

from src.utils.logging import get_logger

log = get_logger("trader.ws")


class WebSocketError(Exception):
    pass


class TradovateWebSocket:
    """Base WebSocket client implementing the Tradovate frame protocol.

    Frame types:
        o  - connection opened
        h  - heartbeat from server
        a[...] - array of JSON messages
        c[code, "reason"] - connection closed
    """

    def __init__(self, url: str, auth_token: str, name: str = "ws") -> None:
        self._url = url
        self._auth_token = auth_token
        self._name = name
        self._ws: ClientConnection | None = None
        self._request_id: int = 0
        self._pending: dict[int, asyncio.Future[dict]] = {}
        self._event_handlers: dict[str, list[Callable]] = {}
        self._heartbeat_task: asyncio.Task[None] | None = None
        self._listener_task: asyncio.Task[None] | None = None
        self._connected = asyncio.Event()
        self._shutdown = False
        self._reconnect_callback: Callable | None = None
        self._reconnecting = False
        self._reconnect_attempts = 0
        self._max_reconnect_attempts = 10

    def update_auth_token(self, token: str) -> None:
        """Update the auth token for reconnections."""
        self._auth_token = token

    def on(self, event_type: str, handler: Callable) -> None:
        """Register an event handler for a specific event type."""
        self._event_handlers.setdefault(event_type, []).append(handler)

    def on_reconnect(self, callback: Callable) -> None:
        """Register a callback for post-reconnection setup."""
        self._reconnect_callback = callback

    async def connect(self) -> None:
        """Open WebSocket connection and wait for the 'o' frame."""
        log.info("ws_connecting", name=self._name, url=self._url)
        self._ws = await ws_connect(
            self._url,
            additional_headers={"Content-Type": "application/json"},
            ping_interval=None,  # We handle heartbeats ourselves
            close_timeout=5,
        )

        # Wait for open frame
        msg = await self._ws.recv()
        if isinstance(msg, bytes):
            msg = msg.decode()
        if msg.strip() != "o":
            raise WebSocketError(f"Expected 'o' frame, got: {msg!r}")

        log.info("ws_connected", name=self._name)
        self._connected.set()

        # Start background tasks
        self._heartbeat_task = asyncio.create_task(self._heartbeat_loop())
        self._listener_task = asyncio.create_task(self._listener_loop())

    async def authorize(self) -> dict:
        """Send authorization request."""
        result = await self.send_request("authorize", body=self._auth_token)
        log.info("ws_authorized", name=self._name)
        return result

    async def connect_with_retry(self, max_attempts: int = 10) -> dict:
        """Connect and authorize with retry + 429-aware backoff.

        Returns the authorize result on success.  Raises after *max_attempts*.
        """
        backoff = 1
        max_backoff = 60
        for attempt in range(1, max_attempts + 1):
            try:
                await self.connect()
                result = await self.authorize()
                return result
            except InvalidStatus as e:
                await self._cleanup_tasks()
                status = e.response.status_code
                if status == 429:
                    backoff = max(backoff, 30)
                log.warning(
                    "ws_connect_retry",
                    name=self._name,
                    attempt=attempt,
                    max_attempts=max_attempts,
                    http_status=status,
                    backoff=backoff,
                )
                if attempt == max_attempts:
                    raise
                await asyncio.sleep(backoff)
                backoff = min(backoff * 2, max_backoff)
            except Exception as e:
                await self._cleanup_tasks()
                log.warning(
                    "ws_connect_retry",
                    name=self._name,
                    attempt=attempt,
                    max_attempts=max_attempts,
                    error=str(e),
                    backoff=backoff,
                )
                if attempt == max_attempts:
                    raise
                await asyncio.sleep(backoff)
                backoff = min(backoff * 2, max_backoff)
        # Should not be reachable, but satisfy type checker
        raise WebSocketError("connect_with_retry: unreachable")

    async def send_request(
        self,
        endpoint: str,
        body: Any = None,
        query: str = "",
    ) -> dict:
        """Send a request and await the response.

        Automatically handles Tradovate's ``p-ticket`` / ``p-time`` penalty
        responses by waiting the required duration and retrying with the
        penalty ticket attached to the body.
        """
        max_penalty_retries = 3
        current_body = body

        for _penalty_attempt in range(max_penalty_retries + 1):
            if not self._ws:
                raise WebSocketError("Not connected")

            self._request_id += 1
            req_id = self._request_id

            # Format: endpoint\nid\nquery\nbody
            if isinstance(current_body, str):
                body_str = current_body
            elif current_body is not None:
                body_str = json.dumps(current_body)
            else:
                body_str = ""

            message = f"{endpoint}\n{req_id}\n{query}\n{body_str}"

            future: asyncio.Future[dict] = asyncio.get_event_loop().create_future()
            self._pending[req_id] = future

            await self._ws.send(message)
            log.debug("ws_sent", name=self._name, endpoint=endpoint, id=req_id)

            try:
                result = await asyncio.wait_for(future, timeout=30)
            except asyncio.TimeoutError:
                self._pending.pop(req_id, None)
                raise WebSocketError(
                    f"Request timeout: {endpoint} (id={req_id})"
                ) from None

            # ── Penalty handling ────────────────────────────────────
            if not isinstance(result, dict) or "p-ticket" not in result:
                return result

            p_time = result.get("p-time", 5)
            p_ticket = result["p-ticket"]

            if "p-captcha" in result:
                raise WebSocketError(
                    f"Captcha penalty on {endpoint} — "
                    "manual login required (wait ~1 hour)"
                )

            log.warning(
                "ws_penalty",
                name=self._name,
                endpoint=endpoint,
                p_time=p_time,
            )
            await asyncio.sleep(p_time)

            # Retry with p-ticket added to body
            if isinstance(current_body, dict):
                current_body = {**current_body, "p-ticket": p_ticket}
            elif current_body is None:
                current_body = {"p-ticket": p_ticket}
            # String body (e.g. authorize token) — cannot attach p-ticket,
            # just retry as-is.

        raise WebSocketError(f"Penalty retry exhausted for {endpoint}")

    async def _listener_loop(self) -> None:
        """Process incoming WebSocket messages."""
        try:
            while self._ws and not self._shutdown:
                try:
                    raw = await self._ws.recv()
                except ConnectionClosed as e:
                    log.warning(
                        "ws_connection_closed",
                        name=self._name,
                        code=e.code,
                        reason=e.reason,
                    )
                    if not self._shutdown:
                        await self._reconnect()
                    return

                if isinstance(raw, bytes):
                    raw = raw.decode()

                raw = raw.strip()
                if not raw:
                    continue

                frame_type = raw[0]

                if frame_type == "h":
                    # Server heartbeat - acknowledged
                    continue

                elif frame_type == "a":
                    # Data frame - array of JSON messages
                    try:
                        messages = json.loads(raw[1:])
                    except json.JSONDecodeError:
                        log.warning("ws_invalid_json", raw=raw[:200])
                        continue

                    for msg in messages:
                        await self._handle_message(msg)

                elif frame_type == "c":
                    # Close frame
                    try:
                        close_data = json.loads(raw[1:])
                        log.warning(
                            "ws_close_frame",
                            name=self._name,
                            data=close_data,
                        )
                    except json.JSONDecodeError:
                        log.warning("ws_close_frame", name=self._name, raw=raw)
                    if not self._shutdown:
                        await self._reconnect()
                    return

                elif frame_type == "o":
                    # Re-open (shouldn't normally happen mid-session)
                    log.info("ws_reopen_frame", name=self._name)

        except asyncio.CancelledError:
            return
        except Exception as e:
            log.error("ws_listener_error", name=self._name, error=str(e))
            if not self._shutdown:
                await self._reconnect()

    async def _handle_message(self, msg: dict) -> None:
        """Route a parsed message to the right handler."""
        # Response to a request
        if "i" in msg:
            req_id = msg["i"]
            future = self._pending.pop(req_id, None)
            if future and not future.done():
                if msg.get("s", 200) == 200:
                    d = msg.get("d", {})
                    # Tradovate sometimes returns s:200 with an error payload
                    if isinstance(d, dict) and d.get("errorText"):
                        future.set_exception(
                            WebSocketError(
                                f"Server error: {d['errorText']} "
                                f"(code={d.get('errorCode')})"
                            )
                        )
                    else:
                        future.set_result(d)
                else:
                    future.set_exception(
                        WebSocketError(
                            f"Request {req_id} failed: s={msg.get('s')} d={msg.get('d')}"
                        )
                    )
            return

        # Event push
        event_type = msg.get("e", "")
        if event_type:
            handlers = self._event_handlers.get(event_type, [])
            for handler in handlers:
                try:
                    result = handler(msg.get("d", {}))
                    if asyncio.iscoroutine(result):
                        await result
                except Exception as e:
                    log.error(
                        "ws_handler_error",
                        name=self._name,
                        event=event_type,
                        error=str(e),
                    )

    async def _heartbeat_loop(self) -> None:
        """Send heartbeats to keep the connection alive."""
        try:
            while self._ws and not self._shutdown:
                await asyncio.sleep(2.5)
                if self._ws:
                    try:
                        await self._ws.send("[]")
                    except Exception:
                        break
        except asyncio.CancelledError:
            return

    async def _reconnect(self) -> None:
        """Reconnect with exponential backoff, concurrency guard, and 429 handling."""
        if self._reconnecting:
            return
        self._reconnecting = True
        self._connected.clear()
        backoff = 1
        max_backoff = 60

        try:
            while not self._shutdown:
                self._reconnect_attempts += 1
                if self._reconnect_attempts > self._max_reconnect_attempts:
                    log.warning(
                        "ws_reconnect_cooldown",
                        name=self._name,
                        attempts=self._reconnect_attempts,
                        cooldown=120,
                    )
                    await asyncio.sleep(120)
                    self._reconnect_attempts = 1

                log.info(
                    "ws_reconnecting",
                    name=self._name,
                    attempt=self._reconnect_attempts,
                    backoff=backoff,
                )
                await asyncio.sleep(backoff)

                try:
                    await self._cleanup_tasks()
                    await self.connect()
                    try:
                        await self.authorize()
                        if self._reconnect_callback:
                            result = self._reconnect_callback()
                            if asyncio.iscoroutine(result):
                                await result
                    except Exception:
                        # Kill orphaned listener/heartbeat tasks from connect()
                        await self._cleanup_tasks()
                        raise

                    log.info("ws_reconnected", name=self._name)
                    self._reconnect_attempts = 0
                    return

                except InvalidStatus as e:
                    status = e.response.status_code
                    log.error(
                        "ws_reconnect_failed",
                        name=self._name,
                        error=str(e),
                        http_status=status,
                    )
                    if status == 429:
                        backoff = max(backoff, 30)
                    backoff = min(backoff * 2, max_backoff)

                except Exception as e:
                    log.error(
                        "ws_reconnect_failed",
                        name=self._name,
                        error=str(e),
                    )
                    backoff = min(backoff * 2, max_backoff)
        finally:
            self._reconnecting = False

    async def _cleanup_tasks(self) -> None:
        """Cancel background tasks and close WebSocket before reconnection."""
        for task in (self._heartbeat_task, self._listener_task):
            if task and not task.done():
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass
        self._heartbeat_task = None
        self._listener_task = None
        if self._ws:
            try:
                await self._ws.close()
            except Exception:
                pass
            self._ws = None

    async def close(self) -> None:
        """Close the WebSocket connection."""
        self._shutdown = True
        self._reconnecting = False
        self._reconnect_attempts = 0
        self._connected.clear()
        await self._cleanup_tasks()

        # Cancel all pending futures
        for future in self._pending.values():
            if not future.done():
                future.cancel()
        self._pending.clear()

    async def wait_connected(self, timeout: float = 30) -> None:
        """Wait until the WebSocket is connected and authorized."""
        await asyncio.wait_for(self._connected.wait(), timeout=timeout)


class TradingWebSocket(TradovateWebSocket):
    """WebSocket for trading operations (orders, positions, balances)."""

    def __init__(self, url: str, auth_token: str) -> None:
        super().__init__(url, auth_token, name="trading")

    async def sync_request(self, user_id: int) -> dict:
        """Send user/syncrequest to get initial state and subscribe to updates."""
        return await self.send_request(
            "user/syncrequest",
            body={"users": [user_id]},
        )


class MarketDataWebSocket(TradovateWebSocket):
    """WebSocket for market data (quotes, charts, DOM)."""

    def __init__(self, url: str, auth_token: str) -> None:
        super().__init__(url, auth_token, name="marketdata")
        self._chart_subscriptions: dict[str, int] = {}  # symbol -> realtimeId

    async def subscribe_quote(self, symbol: str) -> dict:
        return await self.send_request(
            "md/subscribeQuote",
            body={"symbol": symbol},
        )

    async def unsubscribe_quote(self, symbol: str) -> dict:
        return await self.send_request(
            "md/unsubscribeQuote",
            body={"symbol": symbol},
        )

    async def subscribe_chart(
        self,
        symbol: str,
        bar_interval: int = 5,
        bar_unit: str = "MinuteBar",
        lookback_bars: int = 200,
    ) -> dict:
        """Subscribe to chart data (historical + real-time bars).

        Args:
            symbol: Contract symbol (e.g. "ESH6")
            bar_interval: Bar size (e.g. 5 for 5-minute bars)
            bar_unit: "MinuteBar" or "DailyBar" (Tradovate underlyingType)
            lookback_bars: Number of historical bars to request
        """
        body = {
            "symbol": symbol,
            "chartDescription": {
                "underlyingType": bar_unit,
                "elementSize": bar_interval,
                "elementSizeUnit": "UnderlyingUnits",
                "withHistogram": False,
            },
            "timeRange": {
                "asFarAsTimestamp": None,
                "closestTimestamp": None,
                "closestTickId": None,
                "asMuchAsElements": lookback_bars,
            },
        }
        result = await self.send_request("md/getChart", body=body)
        if "realtimeId" in result:
            self._chart_subscriptions[symbol] = result["realtimeId"]
        log.info(
            "chart_subscribed",
            symbol=symbol,
            interval=f"{bar_interval}{bar_unit}",
            realtime_id=result.get("realtimeId"),
        )
        return result

    async def cancel_chart(self, symbol: str) -> dict | None:
        sub_id = self._chart_subscriptions.pop(symbol, None)
        if sub_id is not None:
            return await self.send_request(
                "md/cancelChart",
                body={"subscriptionId": sub_id},
            )
        return None

    async def subscribe_dom(self, symbol: str) -> dict:
        return await self.send_request(
            "md/subscribeDOM",
            body={"symbol": symbol},
        )

    async def cancel_all_subscriptions(self) -> None:
        """Cancel all chart subscriptions."""
        for symbol in list(self._chart_subscriptions.keys()):
            try:
                await self.cancel_chart(symbol)
            except Exception as e:
                log.warning(
                    "cancel_chart_failed", symbol=symbol, error=str(e)
                )
