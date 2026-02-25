"""Tests for BarAggregator."""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from src.data.bar_aggregator import BarAggregator
from src.data.models import BarData


def _bar(minute: int, price: float = 100.0, volume: float = 10.0, hour: int = 10, day: int = 14) -> BarData:
    """Create a 1-minute bar at the given minute."""
    return BarData(
        timestamp=datetime(2026, 2, day, hour, minute, 0, tzinfo=timezone.utc),
        open=price,
        high=price + 1,
        low=price - 1,
        close=price + 0.5,
        volume=volume,
        up_volume=0,
        down_volume=0,
    )


class TestBarAggregator5Min:
    def test_first_bar_returns_none(self):
        agg = BarAggregator(target_minutes=5)
        result = agg.add_bar(_bar(0))
        assert result is None
        assert agg.current_bar is not None

    def test_five_bars_complete_period(self):
        agg = BarAggregator(target_minutes=5)
        # Bars at :00, :01, :02, :03, :04 — all same period
        for m in range(5):
            result = agg.add_bar(_bar(m, price=100 + m))
            if m < 4:
                assert result is None

        # Bar at :05 triggers completion of :00 period
        completed = agg.add_bar(_bar(5, price=110))
        assert completed is not None
        assert completed.timestamp.minute == 0
        assert completed.open == 100  # First bar's open
        assert completed.close == 104.5  # Last bar in period's close (bar at :04, price=104, close=104.5)
        assert completed.high == 105  # max high across 5 bars
        assert completed.low == 99  # min low across 5 bars
        assert completed.volume == 50  # 5 * 10

    def test_clock_alignment(self):
        """Bars align to clock boundaries: :00, :05, :10, etc."""
        agg = BarAggregator(target_minutes=5)

        # Bar at :07 starts a period aligned to :05
        agg.add_bar(_bar(7))
        assert agg.current_bar.timestamp.minute == 5

        # Bar at :10 completes the :05 period
        completed = agg.add_bar(_bar(10))
        assert completed is not None
        assert completed.timestamp.minute == 5

    def test_gap_in_minutes(self):
        """Missing minutes don't break aggregation."""
        agg = BarAggregator(target_minutes=5)
        agg.add_bar(_bar(0))
        agg.add_bar(_bar(2))  # :01 missing
        # Skip to :05
        completed = agg.add_bar(_bar(5))
        assert completed is not None
        assert completed.volume == 20  # Only 2 bars in period

    def test_current_bar_updates(self):
        agg = BarAggregator(target_minutes=5)
        agg.add_bar(_bar(0, price=100))
        agg.add_bar(_bar(1, price=110))
        cur = agg.current_bar
        assert cur.high == 111  # max(101, 111)
        assert cur.low == 99  # min(99, 109)
        assert cur.close == 110.5  # Latest close

    def test_reset(self):
        agg = BarAggregator(target_minutes=5)
        agg.add_bar(_bar(0))
        agg.reset()
        assert agg.current_bar is None


class TestBarAggregator1Hour:
    def test_hourly_boundary(self):
        agg = BarAggregator(target_minutes=60)
        # Add bars at 10:00 through 10:59
        for m in range(60):
            result = agg.add_bar(_bar(m, price=100 + m, hour=10))

        # Bar at 11:00 should complete the 10:00 period
        completed = agg.add_bar(_bar(0, price=200, hour=11))
        assert completed is not None
        assert completed.timestamp.hour == 10
        assert completed.timestamp.minute == 0
        assert completed.volume == 600  # 60 * 10


class TestBarAggregatorDaily:
    def test_daily_boundary(self):
        agg = BarAggregator(target_minutes=1440)
        # Add bars on day 14
        agg.add_bar(_bar(0, price=100, hour=9, day=14))
        agg.add_bar(_bar(30, price=105, hour=15, day=14))

        # Bar on day 15 completes day 14
        completed = agg.add_bar(_bar(0, price=110, hour=9, day=15))
        assert completed is not None
        assert completed.timestamp.day == 14
        assert completed.timestamp.hour == 0
        assert completed.timestamp.minute == 0

    def test_multiple_days(self):
        agg = BarAggregator(target_minutes=1440)
        agg.add_bar(_bar(0, price=100, hour=9, day=14))

        # Day 15 completes day 14
        completed1 = agg.add_bar(_bar(0, price=200, hour=9, day=15))
        assert completed1 is not None
        assert completed1.timestamp.day == 14

        # Day 16 completes day 15
        completed2 = agg.add_bar(_bar(0, price=300, hour=9, day=16))
        assert completed2 is not None
        assert completed2.timestamp.day == 15


class TestBarAggregatorOHLCV:
    def test_ohlcv_correctness(self):
        """Open from first bar, close from last, high/low are extremes, volume sums."""
        agg = BarAggregator(target_minutes=5)

        bars = [
            BarData(
                timestamp=datetime(2026, 2, 14, 10, m, 0, tzinfo=timezone.utc),
                open=100 + m, high=110 + m, low=90 + m,
                close=105 + m, volume=10 + m,
                up_volume=0, down_volume=0,
            )
            for m in range(5)
        ]

        for b in bars:
            agg.add_bar(b)

        # Trigger completion
        completed = agg.add_bar(BarData(
            timestamp=datetime(2026, 2, 14, 10, 5, 0, tzinfo=timezone.utc),
            open=200, high=201, low=199, close=200,
            volume=1, up_volume=0, down_volume=0,
        ))

        assert completed.open == 100  # First bar's open
        assert completed.close == 109  # Last bar's close (105 + 4)
        assert completed.high == 114  # max(110, 111, 112, 113, 114)
        assert completed.low == 90  # min(90, 91, 92, 93, 94)
        assert completed.volume == 60  # sum(10,11,12,13,14)
