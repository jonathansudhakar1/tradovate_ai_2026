"""Aggregates 1-minute bars into higher timeframes (5min, 1h, 1d).

Used by the Schwab market data provider since CHART_FUTURES only
streams 1-minute OHLCV bars.
"""

from __future__ import annotations

from datetime import datetime

from src.data.models import BarData


class BarAggregator:
    """Aggregates 1-minute bars into a target timeframe.

    Bars are clock-aligned: 5-min bars start at :00, :05, :10, etc.
    Daily bars use calendar date boundaries.

    Usage::

        agg = BarAggregator(target_minutes=5)
        for one_min in stream:
            completed = agg.add_bar(one_min)
            if completed:
                # A full 5-min bar is ready
                store(completed)
            else:
                # In-progress bar available via agg.current_bar
                update_live(agg.current_bar)
    """

    def __init__(self, target_minutes: int) -> None:
        self._target_minutes = target_minutes
        self._current: BarData | None = None
        self._last_date: object | None = None  # For daily bars

    @property
    def current_bar(self) -> BarData | None:
        """The in-progress (partial) bar, or None if no data yet."""
        return self._current

    def add_bar(self, one_min: BarData) -> BarData | None:
        """Add a 1-minute bar. Returns a completed bar when a period boundary is crossed."""
        if self._target_minutes >= 1440:
            return self._add_daily(one_min)
        return self._add_intraday(one_min)

    def reset(self) -> None:
        """Clear all state."""
        self._current = None
        self._last_date = None

    def _add_intraday(self, one_min: BarData) -> BarData | None:
        new_period = self._align_to_period(one_min.timestamp)

        if self._current is None:
            self._current = self._new_bar(new_period, one_min)
            return None

        current_period = self._align_to_period(self._current.timestamp)

        if new_period > current_period:
            completed = self._current
            self._current = self._new_bar(new_period, one_min)
            return completed

        # Same period -- merge into current
        self._merge(one_min)
        return None

    def _add_daily(self, one_min: BarData) -> BarData | None:
        bar_date = one_min.timestamp.date()

        if self._current is None:
            self._current = self._new_bar(
                one_min.timestamp.replace(hour=0, minute=0, second=0, microsecond=0),
                one_min,
            )
            self._last_date = bar_date
            return None

        if bar_date != self._last_date:
            completed = self._current
            self._current = self._new_bar(
                one_min.timestamp.replace(hour=0, minute=0, second=0, microsecond=0),
                one_min,
            )
            self._last_date = bar_date
            return completed

        self._merge(one_min)
        return None

    def _align_to_period(self, ts: datetime) -> datetime:
        """Align timestamp to the start of its containing period."""
        minutes_since_midnight = ts.hour * 60 + ts.minute
        period_start = (
            minutes_since_midnight // self._target_minutes
        ) * self._target_minutes
        return ts.replace(
            hour=period_start // 60,
            minute=period_start % 60,
            second=0,
            microsecond=0,
        )

    @staticmethod
    def _new_bar(timestamp: datetime, one_min: BarData) -> BarData:
        return BarData(
            timestamp=timestamp,
            open=one_min.open,
            high=one_min.high,
            low=one_min.low,
            close=one_min.close,
            volume=one_min.volume,
            up_volume=0,
            down_volume=0,
        )

    def _merge(self, one_min: BarData) -> None:
        """Merge a 1-min bar into the current in-progress bar."""
        cur = self._current
        assert cur is not None
        self._current = BarData(
            timestamp=cur.timestamp,
            open=cur.open,
            high=max(cur.high, one_min.high),
            low=min(cur.low, one_min.low),
            close=one_min.close,
            volume=cur.volume + one_min.volume,
            up_volume=0,
            down_volume=0,
        )
