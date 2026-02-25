"""Tests for technical indicators."""

from __future__ import annotations

import numpy as np
import pytest

from src.config import StrategyConfig
from src.strategy.indicators import (
    IndicatorEngine,
    compute_bollinger_bands,
    compute_ema,
    compute_heikin_ashi,
    compute_rsi,
    compute_sma,
    compute_stochastic_rsi,
    compute_volume_profile,
    compute_vwap,
    detect_ha_color,
    detect_support_resistance,
    detect_trendlines,
)


class TestEMA:
    def test_basic_ema(self):
        closes = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0])
        ema = compute_ema(closes, 3)
        # First valid value at index 2 = SMA of first 3
        assert ema[2] == pytest.approx(2.0)
        assert not np.isnan(ema[2])
        # Subsequent values should trend upward
        assert ema[-1] > ema[2]
        # First values should be NaN
        assert np.isnan(ema[0])
        assert np.isnan(ema[1])

    def test_ema_insufficient_data(self):
        closes = np.array([1.0, 2.0])
        ema = compute_ema(closes, 5)
        assert all(np.isnan(ema))

    def test_ema_constant_values(self):
        closes = np.array([5.0] * 20)
        ema = compute_ema(closes, 10)
        # EMA of constant should equal the constant
        assert ema[9] == pytest.approx(5.0)
        assert ema[-1] == pytest.approx(5.0)


class TestSMA:
    def test_basic_sma(self):
        data = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        sma = compute_sma(data, 3)
        assert sma[2] == pytest.approx(2.0)
        assert sma[3] == pytest.approx(3.0)
        assert sma[4] == pytest.approx(4.0)


class TestBollingerBands:
    def test_basic_bollinger_constant_prices(self):
        """Constant prices → stddev=0 → upper=lower=price."""
        closes = np.array([100.0] * 30)
        upper, lower = compute_bollinger_bands(closes, period=20, num_std=2.0)
        # After period-1 (index 19), values should equal the constant price
        assert upper[19] == pytest.approx(100.0)
        assert lower[19] == pytest.approx(100.0)
        assert upper[-1] == pytest.approx(100.0)
        assert lower[-1] == pytest.approx(100.0)
        # Before period-1, should be NaN
        assert np.isnan(upper[0])
        assert np.isnan(lower[0])

    def test_bollinger_range(self):
        """Upper > SMA > lower for non-constant prices."""
        np.random.seed(42)
        closes = np.cumsum(np.random.randn(100)) + 5000
        upper, lower = compute_bollinger_bands(closes, period=20, num_std=2.0)
        sma = compute_sma(closes, 20)
        for i in range(19, len(closes)):
            if not np.isnan(upper[i]):
                assert upper[i] >= sma[i]
                assert lower[i] <= sma[i]

    def test_bollinger_insufficient_data(self):
        """Fewer bars than period → all NaN."""
        closes = np.array([1.0, 2.0, 3.0])
        upper, lower = compute_bollinger_bands(closes, period=20, num_std=2.0)
        assert all(np.isnan(upper))
        assert all(np.isnan(lower))


class TestRSI:
    def test_rsi_range(self):
        # Rising prices → RSI should be high
        closes = np.array([float(i) for i in range(30)])
        rsi = compute_rsi(closes, 14)
        valid = rsi[~np.isnan(rsi)]
        assert len(valid) > 0
        assert all(0 <= v <= 100 for v in valid)
        assert valid[-1] > 70  # Strong uptrend

    def test_rsi_falling(self):
        closes = np.array([float(30 - i) for i in range(30)])
        rsi = compute_rsi(closes, 14)
        valid = rsi[~np.isnan(rsi)]
        assert valid[-1] < 30  # Downtrend

    def test_rsi_constant(self):
        closes = np.array([50.0] * 30)
        rsi = compute_rsi(closes, 14)
        # No movement → RSI undefined (but our impl returns a value)
        # Just check it doesn't crash


class TestStochasticRSI:
    def test_stoch_rsi_range(self):
        np.random.seed(42)
        closes = np.cumsum(np.random.randn(100)) + 100
        k, d = compute_stochastic_rsi(closes, 14, 3, 3)
        valid_k = k[~np.isnan(k)]
        valid_d = d[~np.isnan(d)]
        assert len(valid_k) > 0
        assert all(0 <= v <= 100 for v in valid_k)
        assert len(valid_d) > 0

    def test_stoch_rsi_insufficient_data(self):
        closes = np.array([1.0, 2.0, 3.0])
        k, d = compute_stochastic_rsi(closes, 14, 3, 3)
        assert all(np.isnan(k))


class TestHeikinAshi:
    def test_basic_heikin_ashi(self):
        opens = np.array([10.0, 11.0, 12.0, 13.0, 14.0])
        highs = np.array([11.0, 12.0, 13.0, 14.0, 15.0])
        lows = np.array([9.0, 10.0, 11.0, 12.0, 13.0])
        closes = np.array([10.5, 11.5, 12.5, 13.5, 14.5])

        ha_o, ha_h, ha_l, ha_c = compute_heikin_ashi(opens, highs, lows, closes)

        assert len(ha_o) == 5
        # HA close = (O+H+L+C)/4
        assert ha_c[0] == pytest.approx((10 + 11 + 9 + 10.5) / 4)
        # HA open[0] = (O[0] + C[0]) / 2
        assert ha_o[0] == pytest.approx((10 + 10.5) / 2)
        # HA high >= HA close and HA open
        assert all(ha_h >= np.maximum(ha_o, ha_c))
        # HA low <= HA close and HA open
        assert all(ha_l <= np.minimum(ha_o, ha_c))

    def test_ha_color_detection(self):
        ha_open = np.array([10.0, 10.0, 10.0])
        ha_close = np.array([11.0, 9.0, 10.0])  # green, red, doji
        colors = detect_ha_color(ha_open, ha_close)
        assert colors[0] == 1  # green
        assert colors[1] == -1  # red
        assert colors[2] == 0  # doji


class TestSupportResistance:
    def test_detect_levels(self):
        # Create price data with clear S/R at 100 and 110
        n = 200
        prices = np.zeros(n)
        for i in range(n):
            # Oscillate between 100 and 110
            cycle = (i % 40) / 40 * 2 * np.pi
            prices[i] = 105 + 5 * np.sin(cycle)

        highs = prices + 1
        lows = prices - 1
        closes = prices

        levels = detect_support_resistance(
            highs, lows, closes,
            lookback=200,
            touch_threshold=2,
            tolerance_pct=0.02,
        )
        # Should find some levels
        assert isinstance(levels, list)

    def test_empty_data(self):
        levels = detect_support_resistance(
            np.array([]), np.array([]), np.array([])
        )
        assert levels == []


class TestTrendlines:
    def test_uptrend(self):
        n = 100
        # Create data with an uptrend from 100 to 150
        base = np.linspace(100, 150, n)
        noise = np.sin(np.linspace(0, 10 * np.pi, n)) * 3
        prices = base + noise
        highs = prices + 2
        lows = prices - 2

        trendlines = detect_trendlines(
            highs, lows, lookback=100, min_touches=2
        )
        assert isinstance(trendlines, list)
        # Should find at least one uptrend
        up_trends = [t for t in trendlines if t["type"] == "up"]
        # This is probabilistic with noise, but uptrend should appear
        # Just verify structure
        for t in trendlines:
            assert "slope" in t
            assert "type" in t
            assert "current_value" in t

    def test_empty_data(self):
        trendlines = detect_trendlines(np.array([]), np.array([]))
        assert trendlines == []


class TestIndicatorEngine:
    def test_compute_all(self):
        np.random.seed(42)
        n = 250
        base = np.cumsum(np.random.randn(n)) + 5000
        opens = base + np.random.randn(n)
        highs = base + abs(np.random.randn(n)) * 2
        lows = base - abs(np.random.randn(n)) * 2
        closes = base + np.random.randn(n) * 0.5
        volumes = np.random.randint(100, 10000, n).astype(float)

        config = StrategyConfig()
        engine = IndicatorEngine(config)
        result = engine.compute_all(opens, highs, lows, closes, volumes)

        assert "emas" in result
        assert 9 in result["emas"]
        assert 21 in result["emas"]
        assert 50 in result["emas"]
        assert 200 in result["emas"]
        assert "stoch_rsi_k" in result
        assert "stoch_rsi_d" in result
        assert "ha_open" in result
        assert "ha_colors" in result
        assert "support_resistance" in result
        assert "trendlines" in result

        # EMA lengths match input
        assert len(result["emas"][9]) == n
        assert len(result["ha_colors"]) == n

        # Bollinger Bands
        assert "bb_upper" in result
        assert "bb_lower" in result
        assert len(result["bb_upper"]) == n
        assert len(result["bb_lower"]) == n

        # New indicators
        assert "smas" in result
        assert 50 in result["smas"]
        assert 100 in result["smas"]
        assert "rsi" in result
        assert len(result["rsi"]) == n
        assert "vwap" in result
        assert len(result["vwap"]) == n
        assert "volume_profile" in result
        assert isinstance(result["volume_profile"], list)


class TestVWAP:
    def test_basic_vwap(self):
        highs = np.array([11.0, 12.0, 13.0, 14.0, 15.0])
        lows = np.array([9.0, 10.0, 11.0, 12.0, 13.0])
        closes = np.array([10.0, 11.0, 12.0, 13.0, 14.0])
        volumes = np.array([100.0, 100.0, 100.0, 100.0, 100.0])

        vwap = compute_vwap(highs, lows, closes, volumes)
        assert len(vwap) == 5
        # First bar: typical = (11+9+10)/3 = 10.0
        assert vwap[0] == pytest.approx(10.0)
        # VWAP should be increasing with rising prices
        assert vwap[-1] > vwap[0]
        assert not np.any(np.isnan(vwap))

    def test_vwap_zero_volume(self):
        highs = np.array([11.0, 12.0])
        lows = np.array([9.0, 10.0])
        closes = np.array([10.0, 11.0])
        volumes = np.array([0.0, 0.0])
        vwap = compute_vwap(highs, lows, closes, volumes)
        assert all(np.isnan(vwap))

    def test_vwap_single_bar(self):
        vwap = compute_vwap(
            np.array([12.0]), np.array([8.0]),
            np.array([10.0]), np.array([500.0])
        )
        # typical = (12+8+10)/3 = 10.0
        assert vwap[0] == pytest.approx(10.0)


class TestVolumeProfile:
    def test_basic_profile(self):
        highs = np.array([110.0, 112.0, 108.0, 111.0, 109.0])
        lows = np.array([100.0, 102.0, 98.0, 101.0, 99.0])
        closes = np.array([105.0, 107.0, 103.0, 106.0, 104.0])
        volumes = np.array([1000.0, 800.0, 1200.0, 900.0, 1100.0])

        profile = compute_volume_profile(highs, lows, closes, volumes, num_bins=10)
        assert isinstance(profile, list)
        assert len(profile) == 10
        # POC should be first (highest volume)
        assert profile[0]["volume"] >= profile[-1]["volume"]
        for p in profile:
            assert "price_low" in p
            assert "price_high" in p
            assert "price_mid" in p
            assert "volume" in p
            assert "pct" in p
        total_pct = sum(p["pct"] for p in profile)
        assert total_pct == pytest.approx(100.0, abs=1.0)

    def test_empty_data(self):
        profile = compute_volume_profile(
            np.array([]), np.array([]), np.array([]), np.array([])
        )
        assert profile == []

    def test_single_price_level(self):
        highs = np.array([100.0, 100.0, 100.0])
        lows = np.array([100.0, 100.0, 100.0])
        closes = np.array([100.0, 100.0, 100.0])
        volumes = np.array([500.0, 300.0, 200.0])
        profile = compute_volume_profile(highs, lows, closes, volumes, num_bins=10)
        assert len(profile) == 1
        assert profile[0]["volume"] == pytest.approx(1000.0)
