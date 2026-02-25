"""Tests for SchwabMarketDataProvider."""

from __future__ import annotations

from datetime import UTC, datetime
from unittest.mock import AsyncMock, MagicMock

import pytest

from src.api.schwab_market_provider import SchwabMarketDataProvider
from src.api.symbol_mapper import SymbolMapper
from src.data.market_data import MarketDataCollector


def _make_provider() -> tuple[SchwabMarketDataProvider, MarketDataCollector, SymbolMapper]:
    mapper = SymbolMapper()
    mapper.register("ES", "ESH6")

    collector = MarketDataCollector(
        data_dir="/tmp/test_schwab_cache",
        timeframes={"5min": 5, "1h": 60, "1d": 1440},
    )

    auth = MagicMock()
    auth.client = AsyncMock()

    provider = SchwabMarketDataProvider(
        auth=auth,
        symbol_mapper=mapper,
        market_data=collector,
        timeframes={"5min": 5, "1h": 60, "1d": 1440},
    )
    return provider, collector, mapper


class TestLevelOneHandler:
    def test_quote_stored_by_tradovate_symbol(self):
        provider, collector, _ = _make_provider()

        # schwab-py relabels numeric keys to enum names
        msg = {
            "content": [{
                "key": "/ESH26",
                "BID_PRICE": 5100.0,
                "ASK_PRICE": 5100.50,
                "LAST_PRICE": 5100.25,
                "BID_SIZE": 10,
                "ASK_SIZE": 8,
                "TOTAL_VOLUME": 500000,
                "LAST_SIZE": 1,
                "HIGH_PRICE": 5150.0,
                "LOW_PRICE": 5050.0,
                "OPEN_PRICE": 5080.0,
            }],
        }

        provider._handle_level_one(msg)

        quote = collector.get_latest_quote("ESH6")
        assert quote is not None
        assert quote.bid == 5100.0
        assert quote.ask == 5100.50
        assert quote.last == 5100.25
        assert quote.total_volume == 500000
        assert quote.high == 5150.0

    def test_unknown_symbol_ignored(self):
        provider, collector, _ = _make_provider()

        msg = {
            "content": [{
                "key": "/NQM27",
                "BID_PRICE": 18000.0,
                "ASK_PRICE": 18001.0,
                "LAST_PRICE": 18000.50,
            }],
        }

        provider._handle_level_one(msg)
        assert collector.get_latest_quote("NQM7") is None

    def test_tick_size_cached(self):
        provider, _, _ = _make_provider()

        msg = {
            "content": [{
                "key": "/ESH26",
                "LAST_PRICE": 5100.0,
                "TICK": 0.25,
                "FUTURE_MULTIPLIER": 50.0,
            }],
        }

        provider._handle_level_one(msg)
        assert provider.get_tick_size("ESH6") == 0.25
        assert provider.get_multiplier("ESH6") == 50.0


class TestChartHandler:
    def test_one_min_bar_aggregated_to_5min(self):
        provider, collector, _ = _make_provider()

        # Initialize aggregators (normally done in subscribe())
        from src.data.bar_aggregator import BarAggregator
        for tf_name, tf_minutes in {"5min": 5, "1h": 60, "1d": 1440}.items():
            provider._aggregators[("/ESH26", tf_name)] = BarAggregator(tf_minutes)

        # Send 5 one-minute bars covering :00 to :04
        for m in range(5):
            msg = {
                "content": [{
                    "key": "/ESH26",
                    "CHART_TIME_MILLIS": int(
                        datetime(2026, 2, 14, 10, m, 0, tzinfo=UTC).timestamp() * 1000
                    ),
                    "OPEN_PRICE": 5100.0 + m,
                    "HIGH_PRICE": 5102.0 + m,
                    "LOW_PRICE": 5098.0 + m,
                    "CLOSE_PRICE": 5101.0 + m,
                    "VOLUME": 100,
                }],
            }
            provider._handle_chart(msg)

        # Send :05 to trigger completion
        msg = {
            "content": [{
                "key": "/ESH26",
                "CHART_TIME_MILLIS": int(
                    datetime(2026, 2, 14, 10, 5, 0, tzinfo=UTC).timestamp() * 1000
                ),
                "OPEN_PRICE": 5110.0,
                "HIGH_PRICE": 5112.0,
                "LOW_PRICE": 5108.0,
                "CLOSE_PRICE": 5111.0,
                "VOLUME": 100,
            }],
        }
        provider._handle_chart(msg)

        # Should have a completed 5min bar in collector
        bars = collector.get_bars("ESH6", "5min")
        assert len(bars) >= 1
        completed = bars[0]
        assert completed.timestamp.minute == 0
        assert completed.open == 5100.0
        assert completed.volume == 500  # 5 * 100

    @pytest.mark.asyncio
    async def test_new_bar_callback_fired(self):
        provider, collector, _ = _make_provider()

        # Initialize aggregators
        from src.data.bar_aggregator import BarAggregator
        for tf_name, tf_minutes in {"5min": 5, "1h": 60, "1d": 1440}.items():
            provider._aggregators[("/ESH26", tf_name)] = BarAggregator(tf_minutes)

        callback = AsyncMock()
        provider.set_on_new_bar_callback(callback)

        import asyncio

        # Send 5 bars to fill :00 period
        for m in range(5):
            msg = {
                "content": [{
                    "key": "/ESH26",
                    "CHART_TIME_MILLIS": int(
                        datetime(2026, 2, 14, 10, m, 0, tzinfo=UTC).timestamp() * 1000
                    ),
                    "OPEN_PRICE": 5100.0,
                    "HIGH_PRICE": 5102.0,
                    "LOW_PRICE": 5098.0,
                    "CLOSE_PRICE": 5101.0,
                    "VOLUME": 100,
                }],
            }
            provider._handle_chart(msg)

        # Send :05 to trigger completion and callback
        msg = {
            "content": [{
                "key": "/ESH26",
                "CHART_TIME_MILLIS": int(
                    datetime(2026, 2, 14, 10, 5, 0, tzinfo=UTC).timestamp() * 1000
                ),
                "OPEN_PRICE": 5110.0,
                "HIGH_PRICE": 5112.0,
                "LOW_PRICE": 5108.0,
                "CLOSE_PRICE": 5111.0,
                "VOLUME": 100,
            }],
        }
        provider._handle_chart(msg)

        # Let the event loop process the created task
        await asyncio.sleep(0.01)

        callback.assert_called_once_with("ESH6")


class TestLoadCandles:
    def test_load_candles_from_price_history(self):
        provider, collector, _ = _make_provider()

        candles = [
            {
                "datetime": int(datetime(2026, 2, 14, 10, 0, 0, tzinfo=UTC).timestamp() * 1000),
                "open": 5100.0,
                "high": 5110.0,
                "low": 5090.0,
                "close": 5105.0,
                "volume": 1000,
            },
            {
                "datetime": int(datetime(2026, 2, 14, 10, 5, 0, tzinfo=UTC).timestamp() * 1000),
                "open": 5105.0,
                "high": 5115.0,
                "low": 5095.0,
                "close": 5108.0,
                "volume": 1200,
            },
        ]

        count = provider._load_candles("ESH6", "5min", candles)
        assert count == 2

        bars = collector.get_bars("ESH6", "5min")
        assert len(bars) == 2
        assert bars[0].open == 5100.0
        assert bars[1].close == 5108.0

    def test_load_candles_skips_invalid(self):
        provider, collector, _ = _make_provider()

        candles = [
            {"datetime": "not_a_number", "open": 1, "high": 2, "low": 0.5, "close": 1.5},
            {
                "datetime": int(datetime(2026, 2, 14, 10, 0, 0, tzinfo=UTC).timestamp() * 1000),
                "open": 5100.0,
                "high": 5110.0,
                "low": 5090.0,
                "close": 5105.0,
            },
        ]

        count = provider._load_candles("ESH6", "5min", candles)
        assert count == 1  # Only second one loaded
