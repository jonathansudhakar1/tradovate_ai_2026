"""Schwab market data provider.

Streams LEVELONE_FUTURES (quotes) and CHART_FUTURES (1-min bars) via
schwab-py StreamClient.  1-min bars are aggregated into 5min/1h/1d
using BarAggregator and fed into MarketDataCollector.

On startup, attempts to warm-start from /pricehistory REST endpoint.
Falls back to CSV cache if futures aren't supported for price history.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Coroutine
from datetime import UTC, datetime
from typing import Any

import schwab
from schwab.streaming import StreamClient

from src.api.schwab_auth import SchwabAuth
from src.api.symbol_mapper import SymbolMapper
from src.data.bar_aggregator import BarAggregator
from src.data.market_data import MarketDataCollector
from src.data.models import BarData, QuoteData
from src.utils.logging import get_logger

log = get_logger("trader.schwab_md")

# Schwab LEVELONE_FUTURES field names (relabeled by schwab-py)
_LV1_BID = "BID_PRICE"
_LV1_ASK = "ASK_PRICE"
_LV1_LAST = "LAST_PRICE"
_LV1_BID_SIZE = "BID_SIZE"
_LV1_ASK_SIZE = "ASK_SIZE"
_LV1_VOLUME = "TOTAL_VOLUME"
_LV1_LAST_SIZE = "LAST_SIZE"
_LV1_HIGH = "HIGH_PRICE"
_LV1_LOW = "LOW_PRICE"
_LV1_CLOSE = "CLOSE_PRICE"
_LV1_OPEN = "OPEN_PRICE"
_LV1_TICK = "TICK"
_LV1_MULTIPLIER = "FUTURE_MULTIPLIER"


class SchwabMarketDataProvider:
    """Streams Schwab futures market data into MarketDataCollector."""

    def __init__(
        self,
        auth: SchwabAuth,
        symbol_mapper: SymbolMapper,
        market_data: MarketDataCollector,
        timeframes: dict[str, int],
    ) -> None:
        self._auth = auth
        self._mapper = symbol_mapper
        self._market_data = market_data
        self._timeframes = timeframes
        self._stream: StreamClient | None = None
        self._listen_task: asyncio.Task | None = None
        self._bar_timer_task: asyncio.Task | None = None
        self._shutdown = False

        # Quote-based bar synthesis state per (schwab_symbol)
        # Tracks OHLCV for the current 1-min window from quote ticks
        self._quote_bars: dict[str, dict] = {}

        # Bar aggregators per (schwab_symbol, timeframe_name)
        self._aggregators: dict[tuple[str, str], BarAggregator] = {}

        # Cached product metadata from LEVELONE_FUTURES
        self._tick_sizes: dict[str, float] = {}
        self._multipliers: dict[str, float] = {}

        # Callback when a new primary-timeframe bar completes
        self._on_new_bar: Callable[[str], Coroutine[Any, Any, None]] | None = None

        # Diagnostic counters
        self._chart_msg_count: int = 0
        self._quote_msg_count: int = 0
        self._last_chart_time: dict[str, datetime] = {}
        self._last_quote_time: dict[str, datetime] = {}

    def set_on_new_bar_callback(
        self, callback: Callable[[str], Coroutine[Any, Any, None]]
    ) -> None:
        """Register callback invoked when a new primary (5min) bar completes.

        The callback receives the Tradovate symbol name (e.g. "ESH6").
        """
        self._on_new_bar = callback

    async def connect(self) -> None:
        """Create StreamClient, login, and start listening."""
        self._stream = await self._auth.create_stream_client()
        await self._stream.login()
        log.info("schwab_stream_logged_in")

    async def subscribe(self, schwab_symbols: list[str]) -> None:
        """Subscribe to LEVELONE_FUTURES + CHART_FUTURES for each symbol.

        Also attempts /pricehistory warm-start before subscribing.
        """
        if not self._stream:
            raise RuntimeError("Not connected. Call connect() first.")

        # Initialize aggregators for each symbol and timeframe
        for sch_sym in schwab_symbols:
            for tf_name, tf_minutes in self._timeframes.items():
                self._aggregators[(sch_sym, tf_name)] = BarAggregator(tf_minutes)

        # Register stream handlers before warm-start to avoid missing data
        self._stream.add_level_one_futures_handler(self._handle_level_one)
        self._stream.add_chart_futures_handler(self._handle_chart)

        # Attempt historical warm-start via REST
        for sch_sym in schwab_symbols:
            await self._warm_start_from_rest(sch_sym)

        # Subscribe LEVELONE_FUTURES
        await self._subscribe_symbols(schwab_symbols)

        log.info("schwab_subscribed", symbols=schwab_symbols)

        # Start listen loop
        self._listen_task = asyncio.create_task(
            self._listen_loop(), name="schwab_stream_listen"
        )

        # Start quote-based bar synthesis fallback
        self._bar_timer_task = asyncio.create_task(
            self._bar_timer_loop(schwab_symbols), name="schwab_bar_timer"
        )

    async def _subscribe_symbols(self, schwab_symbols: list[str]) -> None:
        """Send subscription requests for the given symbols."""
        fields = StreamClient.LevelOneFuturesFields
        await self._stream.level_one_futures_subs(
            schwab_symbols,
            fields=[
                fields.SYMBOL,
                fields.BID_PRICE,
                fields.ASK_PRICE,
                fields.LAST_PRICE,
                fields.BID_SIZE,
                fields.ASK_SIZE,
                fields.TOTAL_VOLUME,
                fields.LAST_SIZE,
                fields.HIGH_PRICE,
                fields.LOW_PRICE,
                fields.CLOSE_PRICE,
                fields.OPEN_PRICE,
                fields.TICK,
                fields.FUTURE_MULTIPLIER,
            ],
        )
        await self._stream.chart_futures_subs(schwab_symbols)

    async def unsubscribe(self, schwab_symbol: str) -> None:
        """Unsubscribe a symbol and remove its aggregators."""
        # Remove aggregators for this symbol
        keys_to_remove = [
            k for k in self._aggregators if k[0] == schwab_symbol
        ]
        for k in keys_to_remove:
            del self._aggregators[k]
        log.info("schwab_unsubscribed", symbol=schwab_symbol)

    async def subscribe_additional(self, schwab_symbol: str) -> None:
        """Subscribe a new symbol to an already-running stream."""
        if not self._stream:
            raise RuntimeError("Not connected. Call connect() first.")

        # Initialize aggregators
        for tf_name, tf_minutes in self._timeframes.items():
            self._aggregators[(schwab_symbol, tf_name)] = BarAggregator(tf_minutes)

        # Warm-start from REST
        await self._warm_start_from_rest(schwab_symbol)

        # Subscribe (adds to existing stream subscriptions)
        await self._subscribe_symbols([schwab_symbol])

        log.info("schwab_subscribed_additional", symbol=schwab_symbol)

    async def close(self) -> None:
        """Shutdown streaming."""
        self._shutdown = True
        for task in (self._listen_task, self._bar_timer_task):
            if task:
                task.cancel()
                try:
                    await task
                except (asyncio.CancelledError, Exception):
                    pass
        if self._stream:
            try:
                await self._stream.logout()
            except Exception:
                pass
        log.info("schwab_stream_closed")

    # ── Stream handlers ──────────────────────────────────────

    def _handle_level_one(self, msg: dict) -> None:
        """Process LEVELONE_FUTURES stream messages -> QuoteData.

        Schwab sends incremental updates — each message only contains
        fields that changed.  We merge updates into the existing quote
        so that unchanged fields retain their previous values.
        """
        contents = msg.get("content", [])
        for entry in contents:
            sch_sym = entry.get("key", "")
            product = self._mapper.product_from_schwab(sch_sym)
            if not product:
                continue
            tv_sym = self._mapper.get_tradovate_symbol(product)

            # Cache tick size and multiplier if present
            tick = entry.get(_LV1_TICK)
            if tick is not None:
                self._tick_sizes[tv_sym] = float(tick)
            mult = entry.get(_LV1_MULTIPLIER)
            if mult is not None:
                self._multipliers[tv_sym] = float(mult)

            # Get existing quote or create a new one
            prev = self._market_data._latest_quotes.get(tv_sym)

            quote = QuoteData(
                timestamp=datetime.now(UTC),
                contract_id=0,  # Schwab doesn't use Tradovate contract IDs
                bid=float(entry[_LV1_BID]) if _LV1_BID in entry else (prev.bid if prev else 0),
                bid_size=float(entry[_LV1_BID_SIZE]) if _LV1_BID_SIZE in entry else (prev.bid_size if prev else 0),
                ask=float(entry[_LV1_ASK]) if _LV1_ASK in entry else (prev.ask if prev else 0),
                ask_size=float(entry[_LV1_ASK_SIZE]) if _LV1_ASK_SIZE in entry else (prev.ask_size if prev else 0),
                last=float(entry[_LV1_LAST]) if _LV1_LAST in entry else (prev.last if prev else 0),
                last_size=float(entry[_LV1_LAST_SIZE]) if _LV1_LAST_SIZE in entry else (prev.last_size if prev else 0),
                total_volume=float(entry[_LV1_VOLUME]) if _LV1_VOLUME in entry else (prev.total_volume if prev else 0),
                high=float(entry[_LV1_HIGH]) if _LV1_HIGH in entry else (prev.high if prev else 0),
                low=float(entry[_LV1_LOW]) if _LV1_LOW in entry else (prev.low if prev else 0),
                open=float(entry[_LV1_OPEN]) if _LV1_OPEN in entry else (prev.open if prev else 0),
            )

            # Store by Tradovate symbol so the rest of the bot can look it up
            self._market_data._latest_quotes[tv_sym] = quote

            self._last_quote_time[sch_sym] = datetime.now(UTC)
            self._quote_msg_count += 1
            if self._quote_msg_count <= 3 or self._quote_msg_count % 500 == 0:
                log.info(
                    "quote_update",
                    symbol=tv_sym,
                    last=quote.last,
                    bid=quote.bid,
                    ask=quote.ask,
                    total_msgs=self._quote_msg_count,
                )

            # Track quote ticks for synthetic bar building
            price = quote.last
            if price and price > 0:
                qbar = self._quote_bars.get(sch_sym)
                if qbar is None:
                    self._quote_bars[sch_sym] = {
                        "open": price, "high": price,
                        "low": price, "close": price,
                        "volume": quote.total_volume or 0,
                        "prev_volume": quote.total_volume or 0,
                    }
                else:
                    qbar["high"] = max(qbar["high"], price)
                    qbar["low"] = min(qbar["low"], price)
                    qbar["close"] = price
                    qbar["volume"] = quote.total_volume or 0

    def _handle_chart(self, msg: dict) -> None:
        """Process CHART_FUTURES stream messages -> 1-min bars -> aggregate."""
        contents = msg.get("content", [])
        if not contents:
            return
        for entry in contents:
            sch_sym = entry.get("key", "")
            product = self._mapper.product_from_schwab(sch_sym)
            if not product:
                log.debug("chart_unknown_symbol", schwab_symbol=sch_sym)
                continue
            tv_sym = self._mapper.get_tradovate_symbol(product)

            # Parse 1-minute bar (schwab-py relabels keys to enum names)
            chart_time = entry.get("CHART_TIME_MILLIS", 0)
            try:
                ts = datetime.fromtimestamp(int(chart_time) / 1000, tz=UTC)
            except (ValueError, TypeError, OSError):
                log.warning("chart_bad_timestamp", symbol=sch_sym, raw=chart_time)
                continue

            one_min = BarData(
                timestamp=ts,
                open=float(entry.get("OPEN_PRICE", 0)),
                high=float(entry.get("HIGH_PRICE", 0)),
                low=float(entry.get("LOW_PRICE", 0)),
                close=float(entry.get("CLOSE_PRICE", 0)),
                volume=float(entry.get("VOLUME", 0)),
                up_volume=0,
                down_volume=0,
            )

            self._last_chart_time[sch_sym] = datetime.now(UTC)
            self._chart_msg_count += 1
            if self._chart_msg_count <= 3 or self._chart_msg_count % 100 == 0:
                log.info(
                    "chart_1min_bar",
                    symbol=tv_sym,
                    ts=ts.strftime("%H:%M"),
                    close=one_min.close,
                    volume=one_min.volume,
                    total_msgs=self._chart_msg_count,
                )

            # Feed through aggregators for each timeframe
            for tf_name in self._timeframes:
                agg = self._aggregators.get((sch_sym, tf_name))
                if not agg:
                    continue

                completed = agg.add_bar(one_min)
                if completed:
                    self._store_bar(tv_sym, tf_name, completed)
                    log.info(
                        "bar_completed",
                        symbol=tv_sym,
                        timeframe=tf_name,
                        ts=completed.timestamp.strftime("%H:%M"),
                        open=completed.open,
                        close=completed.close,
                        volume=completed.volume,
                    )

                    # Fire new-bar callback for primary timeframe
                    if tf_name == "5min" and self._on_new_bar:
                        asyncio.get_event_loop().create_task(
                            self._on_new_bar(tv_sym)
                        )
                elif agg.current_bar:
                    # Update in-progress bar so live indicators reflect latest data
                    self._update_live_bar(tv_sym, tf_name, agg.current_bar)

    def _store_bar(self, tv_sym: str, tf_name: str, bar: BarData) -> None:
        """Store a completed bar in MarketDataCollector."""
        self._market_data.register_symbol(tv_sym)
        buf = self._market_data._bars.get(tv_sym, {}).get(tf_name)
        if buf is not None:
            # Avoid duplicates
            if buf and buf[-1].timestamp == bar.timestamp:
                buf[-1] = bar
            else:
                buf.append(bar)

    def _update_live_bar(self, tv_sym: str, tf_name: str, bar: BarData) -> None:
        """Update the in-progress (partial) bar in MarketDataCollector."""
        self._market_data.register_symbol(tv_sym)
        buf = self._market_data._bars.get(tv_sym, {}).get(tf_name)
        if buf is not None:
            if buf and buf[-1].timestamp == bar.timestamp:
                buf[-1] = bar
            else:
                buf.append(bar)

    # ── Listen loop ──────────────────────────────────────────

    async def _listen_loop(self) -> None:
        """Continuously read messages from the stream."""
        backoff = 1
        while not self._shutdown:
            try:
                await self._stream.handle_message()
                backoff = 1  # Reset on success
            except asyncio.CancelledError:
                break
            except Exception as e:
                if self._shutdown:
                    break
                log.warning(
                    "schwab_stream_error",
                    error=str(e),
                    backoff=backoff,
                )
                await asyncio.sleep(backoff)
                backoff = min(backoff * 2, 60)

                # Attempt reconnect
                try:
                    await self._reconnect()
                except Exception as re:
                    log.error("schwab_reconnect_failed", error=str(re))

    async def _bar_timer_loop(self, schwab_symbols: list[str]) -> None:
        """Fallback: synthesize 1-min bars from quotes if CHART_FUTURES is absent.

        Some futures products don't stream CHART_FUTURES data through Schwab.
        This timer fires every 60 seconds, checks whether any chart messages
        were received for each symbol, and if not, creates a synthetic 1-min
        bar from the accumulated quote ticks and feeds it through the
        aggregator.  This ensures the strategy callback still fires at the
        correct 5-min cadence.
        """
        # Wait for first minute to pass before checking
        await asyncio.sleep(90)

        while not self._shutdown:
            try:
                now = datetime.now(UTC)
                # Align to the next minute boundary
                seconds_to_wait = 60 - now.second
                await asyncio.sleep(seconds_to_wait)

                now = datetime.now(UTC)
                bar_ts = now.replace(second=0, microsecond=0)

                for sch_sym in schwab_symbols:
                    # Skip if we're getting real CHART_FUTURES data
                    last_chart = self._last_chart_time.get(sch_sym)
                    if last_chart and (now - last_chart).total_seconds() < 120:
                        continue

                    # Build synthetic 1-min bar from quote data
                    qbar = self._quote_bars.get(sch_sym)
                    if not qbar or qbar["close"] <= 0:
                        continue

                    product = self._mapper.product_from_schwab(sch_sym)
                    if not product:
                        continue
                    tv_sym = self._mapper.get_tradovate_symbol(product)

                    # Compute bar volume as delta in cumulative volume
                    bar_volume = max(
                        0, qbar["volume"] - qbar.get("prev_volume", 0)
                    )

                    one_min = BarData(
                        timestamp=bar_ts,
                        open=qbar["open"],
                        high=qbar["high"],
                        low=qbar["low"],
                        close=qbar["close"],
                        volume=float(bar_volume),
                        up_volume=0,
                        down_volume=0,
                    )

                    log.info(
                        "synthetic_1min_bar",
                        symbol=tv_sym,
                        ts=bar_ts.strftime("%H:%M"),
                        open=one_min.open,
                        close=one_min.close,
                        volume=one_min.volume,
                    )

                    # Feed through aggregators
                    for tf_name in self._timeframes:
                        agg = self._aggregators.get((sch_sym, tf_name))
                        if not agg:
                            continue

                        completed = agg.add_bar(one_min)
                        if completed:
                            self._store_bar(tv_sym, tf_name, completed)
                            log.info(
                                "bar_completed",
                                symbol=tv_sym,
                                timeframe=tf_name,
                                ts=completed.timestamp.strftime("%H:%M"),
                                open=completed.open,
                                close=completed.close,
                                volume=completed.volume,
                                source="synthetic",
                            )
                            if tf_name == "5min" and self._on_new_bar:
                                asyncio.get_event_loop().create_task(
                                    self._on_new_bar(tv_sym)
                                )
                        elif agg.current_bar:
                            self._update_live_bar(
                                tv_sym, tf_name, agg.current_bar
                            )

                    # Reset quote bar for next minute
                    price = qbar["close"]
                    self._quote_bars[sch_sym] = {
                        "open": price, "high": price,
                        "low": price, "close": price,
                        "volume": qbar["volume"],
                        "prev_volume": qbar["volume"],
                    }

            except asyncio.CancelledError:
                break
            except Exception as e:
                log.warning("bar_timer_error", error=str(e))
                await asyncio.sleep(10)

    async def _reconnect(self) -> None:
        """Reconnect the stream, warm-start, and re-subscribe."""
        log.info("schwab_stream_reconnecting")
        self._stream = await self._auth.create_stream_client()
        await self._stream.login()

        # Gather all subscribed symbols
        schwab_symbols = list({
            sym for (sym, _) in self._aggregators.keys()
        })

        if schwab_symbols:
            self._stream.add_level_one_futures_handler(self._handle_level_one)
            self._stream.add_chart_futures_handler(self._handle_chart)

            # Warm-start to fill any gaps from the disconnection
            for sch_sym in schwab_symbols:
                await self._warm_start_from_rest(sch_sym)

            await self._subscribe_symbols(schwab_symbols)

        log.info("schwab_stream_reconnected", symbols=schwab_symbols)

    # ── Historical warm-start ────────────────────────────────

    async def _warm_start_from_rest(self, schwab_symbol: str) -> None:
        """Try to load historical bars via /pricehistory REST endpoint.

        Attempts 5-min bars (10 days), aggregates 5-min into 1h, and daily bars.
        Falls back silently if futures aren't supported.
        """
        product = self._mapper.product_from_schwab(schwab_symbol)
        if not product:
            return
        tv_sym = self._mapper.get_tradovate_symbol(product)

        # Try 5-minute bars
        five_min_candles: list[dict] = []
        try:
            resp = await self._auth.client.get_price_history(
                schwab_symbol,
                period_type=schwab.client.Client.PriceHistory.PeriodType.DAY,
                period=schwab.client.Client.PriceHistory.Period.TEN_DAYS,
                frequency_type=schwab.client.Client.PriceHistory.FrequencyType.MINUTE,
                frequency=schwab.client.Client.PriceHistory.Frequency.EVERY_FIVE_MINUTES,
            )
            if resp.status_code == 200:
                data = resp.json()
                five_min_candles = data.get("candles", [])
                count = self._load_candles(tv_sym, "5min", five_min_candles)
                log.info(
                    "schwab_warmstart_5min",
                    symbol=schwab_symbol,
                    bars=count,
                )
                self._market_data._history_loaded[(tv_sym, "5min")] = True
            else:
                log.info(
                    "schwab_warmstart_5min_unsupported",
                    symbol=schwab_symbol,
                    status=resp.status_code,
                )
        except Exception as e:
            log.info(
                "schwab_warmstart_5min_failed",
                symbol=schwab_symbol,
                error=str(e),
            )

        # Aggregate 5-min candles into 1h bars if we have 1h timeframe
        if five_min_candles and "1h" in self._timeframes:
            count = self._aggregate_candles_to_timeframe(
                tv_sym, "1h", 60, five_min_candles
            )
            if count > 0:
                log.info(
                    "schwab_warmstart_1h",
                    symbol=schwab_symbol,
                    bars=count,
                )
                self._market_data._history_loaded[(tv_sym, "1h")] = True

        # Try daily bars
        try:
            resp = await self._auth.client.get_price_history(
                schwab_symbol,
                period_type=schwab.client.Client.PriceHistory.PeriodType.MONTH,
                period=schwab.client.Client.PriceHistory.Period.THREE_MONTHS,
                frequency_type=schwab.client.Client.PriceHistory.FrequencyType.DAILY,
                frequency=schwab.client.Client.PriceHistory.Frequency.DAILY,
            )
            if resp.status_code == 200:
                data = resp.json()
                candles = data.get("candles", [])
                count = self._load_candles(tv_sym, "1d", candles)
                log.info(
                    "schwab_warmstart_daily",
                    symbol=schwab_symbol,
                    bars=count,
                )
                self._market_data._history_loaded[(tv_sym, "1d")] = True
            else:
                log.info(
                    "schwab_warmstart_daily_unsupported",
                    symbol=schwab_symbol,
                    status=resp.status_code,
                )
        except Exception as e:
            log.info(
                "schwab_warmstart_daily_failed",
                symbol=schwab_symbol,
                error=str(e),
            )

    def _load_candles(
        self, tv_sym: str, tf_name: str, candles: list[dict]
    ) -> int:
        """Load candle data from /pricehistory response into MarketDataCollector."""
        self._market_data.register_symbol(tv_sym)
        buf = self._market_data._bars.get(tv_sym, {}).get(tf_name)
        if buf is None:
            return 0

        count = 0
        for c in candles:
            try:
                ts = datetime.fromtimestamp(c["datetime"] / 1000, tz=UTC)
                bar = BarData(
                    timestamp=ts,
                    open=float(c["open"]),
                    high=float(c["high"]),
                    low=float(c["low"]),
                    close=float(c["close"]),
                    volume=float(c.get("volume", 0)),
                    up_volume=0,
                    down_volume=0,
                )
                buf.append(bar)
                count += 1
            except (KeyError, ValueError, TypeError):
                continue
        return count

    def _aggregate_candles_to_timeframe(
        self,
        tv_sym: str,
        tf_name: str,
        target_minutes: int,
        candles: list[dict],
    ) -> int:
        """Aggregate raw candles into a higher timeframe using BarAggregator."""
        self._market_data.register_symbol(tv_sym)
        buf = self._market_data._bars.get(tv_sym, {}).get(tf_name)
        if buf is None:
            return 0

        agg = BarAggregator(target_minutes)
        count = 0
        for c in candles:
            try:
                ts = datetime.fromtimestamp(c["datetime"] / 1000, tz=UTC)
                bar = BarData(
                    timestamp=ts,
                    open=float(c["open"]),
                    high=float(c["high"]),
                    low=float(c["low"]),
                    close=float(c["close"]),
                    volume=float(c.get("volume", 0)),
                    up_volume=0,
                    down_volume=0,
                )
                completed = agg.add_bar(bar)
                if completed:
                    buf.append(completed)
                    count += 1
            except (KeyError, ValueError, TypeError):
                continue

        # Don't append the in-progress bar — only completed bars for warm-start
        return count

    def get_tick_size(self, tv_symbol: str) -> float | None:
        """Get cached tick size from LEVELONE_FUTURES."""
        return self._tick_sizes.get(tv_symbol)

    def get_multiplier(self, tv_symbol: str) -> float | None:
        """Get cached multiplier from LEVELONE_FUTURES."""
        return self._multipliers.get(tv_symbol)
