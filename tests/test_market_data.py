"""Tests for the market data collector."""

from __future__ import annotations

import os
import tempfile
from datetime import UTC, datetime

import numpy as np
import pytest

from src.data.market_data import MarketDataCollector


class TestMarketDataCollector:
    def test_register_symbol(self):
        collector = MarketDataCollector(data_dir=tempfile.mkdtemp())
        collector.register_symbol("ESH6")
        assert "ESH6" in collector._bars
        assert "5min" in collector._bars["ESH6"]
        assert "1h" in collector._bars["ESH6"]
        assert "1d" in collector._bars["ESH6"]

    def test_handle_chart_event_adds_bars(self):
        collector = MarketDataCollector(data_dir=tempfile.mkdtemp())
        collector.register_symbol("ESH6")

        data = {
            "bars": [
                {
                    "timestamp": "2026-02-14T15:00:00.000Z",
                    "open": 5100.0,
                    "high": 5102.0,
                    "low": 5099.0,
                    "close": 5101.0,
                    "upVolume": 1000,
                    "downVolume": 500,
                },
                {
                    "timestamp": "2026-02-14T15:05:00.000Z",
                    "open": 5101.0,
                    "high": 5103.0,
                    "low": 5100.0,
                    "close": 5102.5,
                    "upVolume": 800,
                    "downVolume": 600,
                },
            ],
            "eoh": True,
        }

        new_bar = collector.handle_chart_event(data, "ESH6", "5min")
        assert new_bar is True
        assert collector.is_history_loaded("ESH6", "5min")

        bars = collector.get_bars("ESH6", "5min")
        assert len(bars) == 2
        assert bars[0].open == 5100.0
        assert bars[1].close == 5102.5
        assert bars[0].volume == 1500

    def test_handle_chart_event_updates_last_bar(self):
        collector = MarketDataCollector(data_dir=tempfile.mkdtemp())
        collector.register_symbol("ESH6")

        # First bar
        collector.handle_chart_event(
            {"bars": [{"timestamp": "2026-02-14T15:00:00.000Z", "open": 5100, "high": 5102, "low": 5099, "close": 5101, "upVolume": 100, "downVolume": 50}]},
            "ESH6",
            "5min",
        )

        # Update same bar (real-time update)
        collector.handle_chart_event(
            {"bars": [{"timestamp": "2026-02-14T15:00:00.000Z", "open": 5100, "high": 5105, "low": 5098, "close": 5104, "upVolume": 200, "downVolume": 100}]},
            "ESH6",
            "5min",
        )

        bars = collector.get_bars("ESH6", "5min")
        assert len(bars) == 1
        assert bars[0].high == 5105  # Updated
        assert bars[0].close == 5104

    def test_bars_to_numpy(self):
        collector = MarketDataCollector(data_dir=tempfile.mkdtemp())
        collector.register_symbol("ESH6")

        for i in range(10):
            collector.handle_chart_event(
                {"bars": [{
                    "timestamp": f"2026-02-14T15:{i:02d}:00.000Z",
                    "open": 5100 + i,
                    "high": 5102 + i,
                    "low": 5099 + i,
                    "close": 5101 + i,
                    "upVolume": 100,
                    "downVolume": 50,
                }]},
                "ESH6",
                "5min",
            )

        arrays = collector.bars_to_numpy("ESH6", "5min")
        assert arrays is not None
        assert len(arrays["opens"]) == 10
        assert arrays["opens"][0] == 5100
        assert arrays["closes"][-1] == 5110

    def test_bars_to_numpy_empty(self):
        collector = MarketDataCollector(data_dir=tempfile.mkdtemp())
        result = collector.bars_to_numpy("UNKNOWN", "5min")
        assert result is None

    def test_get_multi_timeframe_data(self):
        collector = MarketDataCollector(data_dir=tempfile.mkdtemp())
        collector.register_symbol("ESH6")

        # Add data to 5min
        for i in range(5):
            collector.handle_chart_event(
                {"bars": [{
                    "timestamp": f"2026-02-14T15:{i:02d}:00.000Z",
                    "open": 5100 + i,
                    "high": 5102 + i,
                    "low": 5099 + i,
                    "close": 5101 + i,
                    "upVolume": 100,
                    "downVolume": 50,
                }]},
                "ESH6",
                "5min",
            )

        mtf = collector.get_multi_timeframe_data("ESH6")
        assert "5min" in mtf
        assert mtf["5min"] is not None
        assert "1h" in mtf
        assert mtf["1h"] is None  # No 1h data yet

    def test_handle_quote_event(self):
        collector = MarketDataCollector(data_dir=tempfile.mkdtemp())
        data = {
            "quotes": [{
                "contractId": 12345,
                "timestamp": "2026-02-14T15:30:00.000Z",
                "entries": {
                    "Bid": {"price": 5100.25, "size": 50},
                    "Offer": {"price": 5100.50, "size": 30},
                    "Trade": {"price": 5100.25, "size": 2},
                    "TotalTradeVolume": {"size": 500000},
                    "HighPrice": {"price": 5120.00},
                    "LowPrice": {"price": 5080.00},
                },
            }],
        }
        collector.handle_quote_event(data)
        quote = collector.get_latest_quote("12345")
        assert quote is not None
        assert quote.bid == 5100.25
        assert quote.ask == 5100.50
        assert quote.last == 5100.25

    @pytest.mark.asyncio
    async def test_save_and_load_csv(self):
        tmpdir = tempfile.mkdtemp()
        collector = MarketDataCollector(data_dir=tmpdir)
        collector.register_symbol("ESH6")

        # Add bars
        for i in range(5):
            collector.handle_chart_event(
                {"bars": [{
                    "timestamp": f"2026-02-14T15:{i:02d}:00.000Z",
                    "open": 5100 + i,
                    "high": 5102 + i,
                    "low": 5099 + i,
                    "close": 5101 + i,
                    "upVolume": 100,
                    "downVolume": 50,
                }]},
                "ESH6",
                "5min",
            )

        filepath = await collector.save_bars_to_csv("ESH6", "5min")
        assert filepath is not None
        assert os.path.exists(filepath)

        # Load into a new collector
        collector2 = MarketDataCollector(data_dir=tmpdir)
        collector2.register_symbol("ESH6")
        count = await collector2.load_bars_from_csv(filepath, "ESH6", "5min")
        assert count == 5

        bars = collector2.get_bars("ESH6", "5min")
        assert len(bars) == 5
        assert bars[0].open == 5100

    def test_bars_to_enriched_dicts(self):
        collector = MarketDataCollector(data_dir=tempfile.mkdtemp())
        collector.register_symbol("ESH6")

        for i in range(10):
            collector.handle_chart_event(
                {"bars": [{
                    "timestamp": f"2026-02-14T15:{i:02d}:00.000Z",
                    "open": 5100 + i,
                    "high": 5102 + i,
                    "low": 5099 + i,
                    "close": 5101 + i,
                    "upVolume": 100,
                    "downVolume": 50,
                }]},
                "ESH6",
                "5min",
            )

        # Without indicators
        dicts = collector.bars_to_enriched_dicts("ESH6", "5min", 5)
        assert len(dicts) == 5
        assert dicts[0]["o"] == 5105  # 6th bar (index 5)
        assert dicts[-1]["c"] == 5110  # last bar close
        assert "ts" in dicts[0]
        assert "v" in dicts[0]
        assert dicts[0]["v"] == 150.0  # 100 + 50

    def test_bars_to_enriched_dicts_with_indicators(self):
        import numpy as np
        collector = MarketDataCollector(data_dir=tempfile.mkdtemp())
        collector.register_symbol("ESH6")

        for i in range(10):
            collector.handle_chart_event(
                {"bars": [{
                    "timestamp": f"2026-02-14T15:{i:02d}:00.000Z",
                    "open": 5100 + i,
                    "high": 5102 + i,
                    "low": 5099 + i,
                    "close": 5101 + i,
                    "upVolume": 100,
                    "downVolume": 50,
                }]},
                "ESH6",
                "5min",
            )

        # Create mock indicator arrays of length 10
        indicators = {
            "emas": {20: np.arange(10, dtype=np.float64) + 5090},
            "smas": {50: np.full(10, np.nan)},  # All NaN
            "rsi": np.arange(10, dtype=np.float64) + 50,
            "vwap": np.arange(10, dtype=np.float64) + 5095,
            "stoch_rsi_k": np.arange(10, dtype=np.float64) + 30,
            "stoch_rsi_d": np.arange(10, dtype=np.float64) + 25,
            "ha_colors": np.array([1, 1, -1, 1, 1, -1, 1, 1, 1, -1], dtype=np.int8),
        }

        dicts = collector.bars_to_enriched_dicts("ESH6", "5min", 3, indicators)
        assert len(dicts) == 3

        # Last bar should have indicator values from index 9
        last = dicts[-1]
        assert "ema20" in last
        assert last["ema20"] == pytest.approx(5099.0)  # 5090 + 9
        assert "rsi" in last
        assert last["rsi"] == pytest.approx(59.0)  # 50 + 9
        assert "vwap" in last
        assert last["ha"] == "R"  # ha_colors[-1] = -1

        # SMA50 is all NaN, should not appear
        assert "sma50" not in last

    def test_bars_to_enriched_dicts_empty(self):
        collector = MarketDataCollector(data_dir=tempfile.mkdtemp())
        dicts = collector.bars_to_enriched_dicts("UNKNOWN", "5min", 50)
        assert dicts == []

    def test_update_last_bar_price_updates_close(self):
        """update_last_bar_price should update close to current price."""
        collector = MarketDataCollector(data_dir=tempfile.mkdtemp())
        collector.register_symbol("ESH6")

        collector.handle_chart_event(
            {"bars": [{
                "timestamp": "2026-02-14T14:00:00.000Z",
                "open": 5100, "high": 5110, "low": 5095,
                "close": 5105, "upVolume": 100, "downVolume": 50,
            }]},
            "ESH6", "1h",
        )

        # Current price is above previous high
        collector.update_last_bar_price("ESH6", "1h", 5115.0)
        bars = collector.get_bars("ESH6", "1h")
        assert len(bars) == 1
        assert bars[0].close == 5115.0
        assert bars[0].high == 5115.0  # Updated to new high
        assert bars[0].low == 5095  # Unchanged
        assert bars[0].open == 5100  # Unchanged

    def test_update_last_bar_price_updates_low(self):
        """update_last_bar_price should update low if price is below current low."""
        collector = MarketDataCollector(data_dir=tempfile.mkdtemp())
        collector.register_symbol("ESH6")

        collector.handle_chart_event(
            {"bars": [{
                "timestamp": "2026-02-14T14:00:00.000Z",
                "open": 5100, "high": 5110, "low": 5095,
                "close": 5105, "upVolume": 100, "downVolume": 50,
            }]},
            "ESH6", "1h",
        )

        collector.update_last_bar_price("ESH6", "1h", 5090.0)
        bars = collector.get_bars("ESH6", "1h")
        assert bars[0].close == 5090.0
        assert bars[0].low == 5090.0  # Updated
        assert bars[0].high == 5110  # Unchanged

    def test_update_last_bar_price_no_bars(self):
        """update_last_bar_price should be a no-op when no bars exist."""
        collector = MarketDataCollector(data_dir=tempfile.mkdtemp())
        collector.register_symbol("ESH6")
        # Should not raise
        collector.update_last_bar_price("ESH6", "1h", 5100.0)
        bars = collector.get_bars("ESH6", "1h")
        assert len(bars) == 0

    def test_update_last_bar_price_unknown_symbol(self):
        """update_last_bar_price should be a no-op for unknown symbol."""
        collector = MarketDataCollector(data_dir=tempfile.mkdtemp())
        # Should not raise
        collector.update_last_bar_price("UNKNOWN", "1h", 5100.0)
