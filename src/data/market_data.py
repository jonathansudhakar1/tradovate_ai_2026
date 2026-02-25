"""Market data collection, buffering, and CSV caching.

Supports multiple timeframes per symbol (e.g., 5min, 60min, 1440min/daily).
"""

from __future__ import annotations

import csv
import os
from collections import deque
from datetime import UTC, datetime

import numpy as np

from src.data.models import BarData, QuoteData
from src.utils.logging import get_logger

log = get_logger("trader.data")

# Standard timeframes in minutes
TIMEFRAMES = {
    "5min": 5,
    "1h": 60,
    "1d": 1440,
}


class MarketDataCollector:
    """Collects real-time market data from WebSocket and maintains bar buffers.

    Supports multiple timeframes per symbol for multi-timeframe analysis.
    """

    def __init__(
        self,
        data_dir: str = "/app/data/cache",
        max_bars: int = 500,
        timeframes: dict[str, int] | None = None,
    ) -> None:
        self._data_dir = data_dir
        self._max_bars = max_bars
        self._timeframes = timeframes or TIMEFRAMES
        os.makedirs(data_dir, exist_ok=True)

        # bars[symbol][timeframe_name] -> deque of BarData
        self._bars: dict[str, dict[str, deque[BarData]]] = {}
        self._latest_quotes: dict[str, QuoteData] = {}
        # Track chart subscription IDs: (symbol, timeframe) -> realtimeId
        self._chart_subscriptions: dict[tuple[str, str], int] = {}
        # Track which timeframes have finished loading history
        self._history_loaded: dict[tuple[str, str], bool] = {}

    def register_symbol(self, symbol: str) -> None:
        """Initialize bar buffers for a symbol across all timeframes."""
        if symbol not in self._bars:
            self._bars[symbol] = {}
            for tf_name in self._timeframes:
                self._bars[symbol][tf_name] = deque(maxlen=self._max_bars)

    def set_chart_subscription(
        self, symbol: str, timeframe: str, realtime_id: int
    ) -> None:
        self._chart_subscriptions[(symbol, timeframe)] = realtime_id

    def handle_quote_event(self, data: dict) -> None:
        """Process a market data quote event from WebSocket."""
        quotes = data.get("quotes", [])
        for q in quotes:
            contract_id = q.get("contractId", 0)
            entries = q.get("entries", {})

            bid = entries.get("Bid", {})
            offer = entries.get("Offer", {})
            trade = entries.get("Trade", {})

            # Find symbol by contract_id (we need a reverse map)
            # For now, store by contract_id and let caller resolve
            ts = q.get("timestamp", "")
            try:
                timestamp = datetime.fromisoformat(ts.replace("Z", "+00:00"))
            except (ValueError, AttributeError):
                timestamp = datetime.now(UTC)

            quote = QuoteData(
                timestamp=timestamp,
                contract_id=contract_id,
                bid=bid.get("price", 0),
                bid_size=bid.get("size", 0),
                ask=offer.get("price", 0),
                ask_size=offer.get("size", 0),
                last=trade.get("price", 0),
                last_size=trade.get("size", 0),
                total_volume=entries.get("TotalTradeVolume", {}).get("size", 0),
                high=entries.get("HighPrice", {}).get("price", 0),
                low=entries.get("LowPrice", {}).get("price", 0),
                open=entries.get("OpeningPrice", {}).get("price", 0),
            )

            # Store by contract_id string as key (caller maps to symbol)
            self._latest_quotes[str(contract_id)] = quote

    def handle_chart_event(
        self, data: dict, symbol: str, timeframe: str
    ) -> bool:
        """Process a chart event from WebSocket. Returns True if new bar added.

        Chart events contain historical bars and real-time bar updates.
        """
        self.register_symbol(symbol)
        bars_data = data.get("bars", [])
        eoh = data.get("eoh", False)  # End of history flag
        new_bar = False

        for bar_raw in bars_data:
            try:
                ts = bar_raw.get("timestamp", "")
                timestamp = datetime.fromisoformat(ts.replace("Z", "+00:00"))
            except (ValueError, AttributeError):
                continue

            up_vol = bar_raw.get("upVolume", 0)
            down_vol = bar_raw.get("downVolume", 0)

            bar = BarData(
                timestamp=timestamp,
                open=bar_raw.get("open", 0),
                high=bar_raw.get("high", 0),
                low=bar_raw.get("low", 0),
                close=bar_raw.get("close", 0),
                volume=up_vol + down_vol,
                up_volume=up_vol,
                down_volume=down_vol,
            )

            buf = self._bars[symbol][timeframe]

            # Avoid duplicates: check if this bar updates the last one or is new
            if buf and buf[-1].timestamp == bar.timestamp:
                buf[-1] = bar  # Update existing bar (real-time update)
            else:
                buf.append(bar)
                new_bar = True

        if eoh:
            self._history_loaded[(symbol, timeframe)] = True
            log.info(
                "history_loaded",
                symbol=symbol,
                timeframe=timeframe,
                bars=len(self._bars[symbol][timeframe]),
            )

        return new_bar

    def get_bars(
        self, symbol: str, timeframe: str = "5min", count: int = 200
    ) -> list[BarData]:
        """Get the last N bars for a symbol and timeframe."""
        if symbol not in self._bars or timeframe not in self._bars[symbol]:
            return []
        buf = self._bars[symbol][timeframe]
        return list(buf)[-count:]

    def update_last_bar_price(
        self, symbol: str, timeframe: str, current_price: float
    ) -> None:
        """Update the last bar of a higher timeframe with the current price.

        Between bar closes, the last HTF bar only reflects the price at
        its own last chart event. This method patches the live bar so that
        indicators computed from HTF data reflect the most recent price
        action (close, high, low updated accordingly).
        """
        if symbol not in self._bars or timeframe not in self._bars[symbol]:
            return
        buf = self._bars[symbol][timeframe]
        if not buf:
            return

        last_bar = buf[-1]
        # Update close to current price; adjust high/low if exceeded
        buf[-1] = BarData(
            timestamp=last_bar.timestamp,
            open=last_bar.open,
            high=max(last_bar.high, current_price),
            low=min(last_bar.low, current_price),
            close=current_price,
            volume=last_bar.volume,
            up_volume=last_bar.up_volume,
            down_volume=last_bar.down_volume,
        )

    def get_latest_quote(self, symbol_or_contract_id: str) -> QuoteData | None:
        return self._latest_quotes.get(symbol_or_contract_id)

    def is_history_loaded(self, symbol: str, timeframe: str = "5min") -> bool:
        return self._history_loaded.get((symbol, timeframe), False)

    def bars_to_numpy(
        self, symbol: str, timeframe: str = "5min", count: int = 200
    ) -> dict[str, np.ndarray] | None:
        """Convert bars to numpy arrays for indicator computation."""
        bars = self.get_bars(symbol, timeframe, count)
        if not bars:
            return None

        return {
            "opens": np.array([b.open for b in bars], dtype=np.float64),
            "highs": np.array([b.high for b in bars], dtype=np.float64),
            "lows": np.array([b.low for b in bars], dtype=np.float64),
            "closes": np.array([b.close for b in bars], dtype=np.float64),
            "volumes": np.array([b.volume for b in bars], dtype=np.float64),
        }

    def bars_to_enriched_dicts(
        self,
        symbol: str,
        timeframe: str = "5min",
        count: int = 50,
        indicators: dict | None = None,
    ) -> list[dict]:
        """Convert last N bars to dicts enriched with per-bar indicator values.

        Each dict: {ts, o, h, l, c, v, ema20, ema50, sma50, sma100,
                     rsi, stoch_k, stoch_d, vwap, ha_color}

        The indicator arrays must be aligned with the full bar buffer.
        We slice the last `count` values from each indicator array.
        """
        bars = self.get_bars(symbol, timeframe, count)
        if not bars:
            return []

        # We need the bar count from the full buffer to slice indicator arrays correctly
        total = len(self._bars.get(symbol, {}).get(timeframe, []))
        offset = total - len(bars)  # start index in indicator arrays

        result = []
        for i, b in enumerate(bars):
            idx = offset + i  # index into indicator arrays
            row: dict = {
                "ts": b.timestamp.strftime("%Y-%m-%dT%H:%M"),
                "o": b.open,
                "h": b.high,
                "l": b.low,
                "c": b.close,
                "v": b.volume,
            }
            if indicators:
                row.update(_extract_bar_indicators(indicators, idx))
            result.append(row)
        return result

    def get_multi_timeframe_data(
        self, symbol: str, count: int = 200
    ) -> dict[str, dict[str, np.ndarray] | None]:
        """Get numpy arrays for all timeframes of a symbol."""
        result = {}
        for tf_name in self._timeframes:
            result[tf_name] = self.bars_to_numpy(symbol, tf_name, count)
        return result

    async def save_bars_to_csv(self, symbol: str, timeframe: str = "5min") -> str | None:
        """Save bars to CSV file. Returns the file path."""
        bars = self.get_bars(symbol, timeframe, self._max_bars)
        if not bars:
            return None

        date_str = datetime.now(UTC).strftime("%Y%m%d")
        filename = f"{symbol}_{timeframe}_{date_str}.csv"
        filepath = os.path.join(self._data_dir, filename)

        with open(filepath, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                "timestamp", "open", "high", "low", "close",
                "volume", "up_volume", "down_volume",
            ])
            for bar in bars:
                writer.writerow([
                    bar.timestamp.isoformat(),
                    bar.open,
                    bar.high,
                    bar.low,
                    bar.close,
                    bar.volume,
                    bar.up_volume,
                    bar.down_volume,
                ])

        log.info("bars_saved_csv", filepath=filepath, bars=len(bars))
        return filepath

    async def load_bars_from_csv(
        self, filepath: str, symbol: str, timeframe: str
    ) -> int:
        """Load bars from a CSV file into the buffer. Returns count loaded."""
        self.register_symbol(symbol)
        if not os.path.exists(filepath):
            return 0

        count = 0
        with open(filepath, newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                try:
                    bar = BarData(
                        timestamp=datetime.fromisoformat(row["timestamp"]),
                        open=float(row["open"]),
                        high=float(row["high"]),
                        low=float(row["low"]),
                        close=float(row["close"]),
                        volume=float(row.get("volume", 0)),
                        up_volume=float(row.get("up_volume", 0)),
                        down_volume=float(row.get("down_volume", 0)),
                    )
                    self._bars[symbol][timeframe].append(bar)
                    count += 1
                except (ValueError, KeyError) as e:
                    log.warning("csv_parse_error", file=filepath, error=str(e))
                    continue

        log.info("bars_loaded_csv", filepath=filepath, bars=count)
        return count


def _safe_val(arr, idx: int) -> float | None:
    """Safely extract value from numpy array at index, returning None for NaN/OOB."""
    if arr is None or idx < 0 or idx >= len(arr):
        return None
    val = arr[idx]
    try:
        if np.isnan(val):
            return None
    except (TypeError, ValueError):
        pass
    return round(float(val), 2)


def _extract_bar_indicators(indicators: dict, idx: int) -> dict:
    """Extract per-bar indicator values at the given array index."""
    row: dict = {}

    # EMAs (keyed by period int)
    emas = indicators.get("emas", {})
    for period in [20, 50]:
        arr = emas.get(period)
        val = _safe_val(arr, idx)
        if val is not None:
            row[f"ema{period}"] = val

    # SMAs
    smas = indicators.get("smas", {})
    for period in [50, 100]:
        arr = smas.get(period)
        val = _safe_val(arr, idx)
        if val is not None:
            row[f"sma{period}"] = val

    # RSI
    val = _safe_val(indicators.get("rsi"), idx)
    if val is not None:
        row["rsi"] = val

    # StochRSI K, D
    val = _safe_val(indicators.get("stoch_rsi_k"), idx)
    if val is not None:
        row["stoch_k"] = val
    val = _safe_val(indicators.get("stoch_rsi_d"), idx)
    if val is not None:
        row["stoch_d"] = val

    # VWAP
    val = _safe_val(indicators.get("vwap"), idx)
    if val is not None:
        row["vwap"] = val

    # Bollinger Bands
    val = _safe_val(indicators.get("bb_upper"), idx)
    if val is not None:
        row["bb_up"] = val
    val = _safe_val(indicators.get("bb_lower"), idx)
    if val is not None:
        row["bb_lo"] = val

    # Heikin-Ashi color
    ha_colors = indicators.get("ha_colors")
    if ha_colors is not None and 0 <= idx < len(ha_colors):
        c = int(ha_colors[idx])
        row["ha"] = "G" if c == 1 else "R" if c == -1 else "D"

    return row
