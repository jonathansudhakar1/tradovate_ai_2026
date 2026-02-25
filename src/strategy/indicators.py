"""Technical indicators for trading strategy.

All functions operate on numpy arrays and return numpy arrays.
"""

from __future__ import annotations

import numpy as np

from src.config import StrategyConfig


def compute_ema(closes: np.ndarray, period: int) -> np.ndarray:
    """Exponential Moving Average."""
    result = np.full_like(closes, np.nan, dtype=np.float64)
    if len(closes) < period:
        return result

    multiplier = 2.0 / (period + 1)
    # Seed with SMA
    result[period - 1] = np.mean(closes[:period])
    for i in range(period, len(closes)):
        result[i] = (closes[i] - result[i - 1]) * multiplier + result[i - 1]
    return result


def compute_sma(data: np.ndarray, period: int) -> np.ndarray:
    """Simple Moving Average (handles NaN by requiring full window of valid values)."""
    result = np.full_like(data, np.nan, dtype=np.float64)
    if len(data) < period:
        return result
    for i in range(period - 1, len(data)):
        window = data[i - period + 1 : i + 1]
        if np.any(np.isnan(window)):
            continue
        result[i] = np.mean(window)
    return result


def compute_bollinger_bands(
    closes: np.ndarray, period: int = 20, num_std: float = 2.0
) -> tuple[np.ndarray, np.ndarray]:
    """Bollinger Bands (upper, lower).

    Middle band = SMA(period), then upper/lower = middle ± num_std × rolling stddev.
    Returns NaN for indices before period-1.
    """
    middle = compute_sma(closes, period)
    std = np.full_like(closes, np.nan, dtype=np.float64)
    if len(closes) >= period:
        for i in range(period - 1, len(closes)):
            window = closes[i - period + 1 : i + 1]
            if np.any(np.isnan(window)):
                continue
            std[i] = np.std(window, ddof=0)
    upper = middle + num_std * std
    lower = middle - num_std * std
    return upper, lower


def compute_rsi(closes: np.ndarray, period: int = 14) -> np.ndarray:
    """Relative Strength Index using Wilder's smoothing."""
    result = np.full(len(closes), np.nan, dtype=np.float64)
    if len(closes) < period + 1:
        return result

    deltas = np.diff(closes)
    gains = np.where(deltas > 0, deltas, 0.0)
    losses = np.where(deltas < 0, -deltas, 0.0)

    avg_gain = np.mean(gains[:period])
    avg_loss = np.mean(losses[:period])

    if avg_loss == 0:
        result[period] = 100.0
    else:
        rs = avg_gain / avg_loss
        result[period] = 100.0 - (100.0 / (1.0 + rs))

    for i in range(period, len(deltas)):
        avg_gain = (avg_gain * (period - 1) + gains[i]) / period
        avg_loss = (avg_loss * (period - 1) + losses[i]) / period
        if avg_loss == 0:
            result[i + 1] = 100.0
        else:
            rs = avg_gain / avg_loss
            result[i + 1] = 100.0 - (100.0 / (1.0 + rs))

    return result


def compute_stochastic_rsi(
    closes: np.ndarray,
    rsi_period: int = 14,
    k_period: int = 3,
    d_period: int = 3,
    stoch_period: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Stochastic RSI returning (%K smoothed, %D) in range 0-100.

    Standard StochRSI:
        1. Compute RSI(rsi_period)
        2. Apply stochastic formula over stoch_period (defaults to rsi_period)
        3. Smooth raw stochastic with SMA(k_period) → %K
        4. SMA(%K, d_period) → %D
    """
    if stoch_period is None:
        stoch_period = rsi_period

    rsi = compute_rsi(closes, rsi_period)
    n = len(rsi)
    raw_stoch = np.full(n, np.nan, dtype=np.float64)

    # First valid RSI is at index rsi_period
    start = rsi_period + stoch_period - 1
    for i in range(start, n):
        window = rsi[i - stoch_period + 1 : i + 1]
        valid = window[~np.isnan(window)]
        if len(valid) < 2:
            continue
        lo = np.min(valid)
        hi = np.max(valid)
        if hi == lo:
            raw_stoch[i] = 50.0
        else:
            raw_stoch[i] = ((rsi[i] - lo) / (hi - lo)) * 100.0

    stoch_k = compute_sma(raw_stoch, k_period)
    stoch_d = compute_sma(stoch_k, d_period)
    return stoch_k, stoch_d


def compute_heikin_ashi(
    opens: np.ndarray,
    highs: np.ndarray,
    lows: np.ndarray,
    closes: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute Heikin-Ashi OHLC candles."""
    n = len(opens)
    ha_close = (opens + highs + lows + closes) / 4.0
    ha_open = np.empty(n, dtype=np.float64)
    ha_open[0] = (opens[0] + closes[0]) / 2.0
    for i in range(1, n):
        ha_open[i] = (ha_open[i - 1] + ha_close[i - 1]) / 2.0

    ha_high = np.maximum(highs, np.maximum(ha_open, ha_close))
    ha_low = np.minimum(lows, np.minimum(ha_open, ha_close))

    return ha_open, ha_high, ha_low, ha_close


def detect_ha_color(ha_open: np.ndarray, ha_close: np.ndarray) -> np.ndarray:
    """Detect Heikin-Ashi candle colors: 1=green, -1=red, 0=doji."""
    colors = np.zeros(len(ha_open), dtype=np.int8)
    colors[ha_close > ha_open] = 1
    colors[ha_close < ha_open] = -1
    return colors


def compute_vwap(
    highs: np.ndarray,
    lows: np.ndarray,
    closes: np.ndarray,
    volumes: np.ndarray,
) -> np.ndarray:
    """Running Volume Weighted Average Price.

    VWAP = cumulative(typical_price * volume) / cumulative(volume)
    where typical_price = (high + low + close) / 3
    """
    typical_price = (highs + lows + closes) / 3.0
    cum_tp_vol = np.cumsum(typical_price * volumes)
    cum_vol = np.cumsum(volumes)
    result = np.where(cum_vol > 0, cum_tp_vol / cum_vol, np.nan)
    return result


def compute_volume_profile(
    highs: np.ndarray,
    lows: np.ndarray,
    closes: np.ndarray,
    volumes: np.ndarray,
    num_bins: int = 20,
) -> list[dict]:
    """Session volume profile: volume distribution across price levels.

    Divides the price range into `num_bins` equal-width bins.
    Each bar's volume is distributed proportionally to the bins it spans.

    Returns list sorted by volume descending (POC first):
        [{"price_low", "price_high", "price_mid", "volume", "pct"}, ...]
    """
    if len(highs) == 0 or num_bins <= 0:
        return []

    price_min = float(np.min(lows))
    price_max = float(np.max(highs))

    if price_max == price_min:
        return [{
            "price_low": price_min,
            "price_high": price_max,
            "price_mid": price_min,
            "volume": round(float(np.sum(volumes)), 1),
            "pct": 100.0,
        }]

    bin_width = (price_max - price_min) / num_bins
    bin_volumes = np.zeros(num_bins, dtype=np.float64)

    for i in range(len(highs)):
        bar_low = lows[i]
        bar_high = highs[i]
        bar_vol = volumes[i]

        if bar_high <= bar_low or bar_vol <= 0:
            continue

        first_bin = max(0, int((bar_low - price_min) / bin_width))
        last_bin = min(num_bins - 1, int((bar_high - price_min) / bin_width))

        if first_bin == last_bin:
            bin_volumes[first_bin] += bar_vol
        else:
            bar_range = bar_high - bar_low
            for b in range(first_bin, last_bin + 1):
                b_low = price_min + b * bin_width
                b_high = b_low + bin_width
                overlap_low = max(bar_low, b_low)
                overlap_high = min(bar_high, b_high)
                overlap = max(0.0, overlap_high - overlap_low)
                bin_volumes[b] += bar_vol * (overlap / bar_range)

    total_vol = float(np.sum(bin_volumes))
    if total_vol == 0:
        total_vol = 1.0

    result = []
    for b in range(num_bins):
        p_low = price_min + b * bin_width
        p_high = p_low + bin_width
        result.append({
            "price_low": round(p_low, 2),
            "price_high": round(p_high, 2),
            "price_mid": round((p_low + p_high) / 2, 2),
            "volume": round(float(bin_volumes[b]), 1),
            "pct": round(float(bin_volumes[b]) / total_vol * 100.0, 1),
        })

    result.sort(key=lambda x: x["volume"], reverse=True)
    return result


def _find_swing_highs(highs: np.ndarray, order: int = 2) -> list[tuple[int, float]]:
    """Find local maxima (swing highs)."""
    swings = []
    for i in range(order, len(highs) - order):
        if all(highs[i] >= highs[i - j] for j in range(1, order + 1)) and all(
            highs[i] >= highs[i + j] for j in range(1, order + 1)
        ):
            swings.append((i, highs[i]))
    return swings


def _find_swing_lows(lows: np.ndarray, order: int = 2) -> list[tuple[int, float]]:
    """Find local minima (swing lows)."""
    swings = []
    for i in range(order, len(lows) - order):
        if all(lows[i] <= lows[i - j] for j in range(1, order + 1)) and all(
            lows[i] <= lows[i + j] for j in range(1, order + 1)
        ):
            swings.append((i, lows[i]))
    return swings


def detect_support_resistance(
    highs: np.ndarray,
    lows: np.ndarray,
    closes: np.ndarray,
    lookback: int = 200,
    touch_threshold: int = 3,
    tolerance_pct: float = 0.002,
) -> list[dict]:
    """Detect support and resistance levels by clustering swing points.

    Returns list of {"price", "type", "touches", "strength"}.
    """
    n = len(highs)
    start = max(0, n - lookback)
    h = highs[start:]
    l = lows[start:]
    c = closes[start:]

    swing_highs = _find_swing_highs(h)
    swing_lows = _find_swing_lows(l)

    # Collect all price levels
    levels: list[tuple[float, str]] = []
    for _, price in swing_highs:
        levels.append((price, "resistance"))
    for _, price in swing_lows:
        levels.append((price, "support"))

    if not levels:
        return []

    # Sort and cluster nearby levels
    levels.sort(key=lambda x: x[0])
    clusters: list[dict] = []
    current_cluster: list[tuple[float, str]] = [levels[0]]

    for i in range(1, len(levels)):
        prev_price = current_cluster[-1][0]
        curr_price = levels[i][0]
        if abs(curr_price - prev_price) / prev_price < tolerance_pct:
            current_cluster.append(levels[i])
        else:
            _add_cluster(clusters, current_cluster)
            current_cluster = [levels[i]]
    _add_cluster(clusters, current_cluster)

    # Filter by touch threshold
    result = [c for c in clusters if c["touches"] >= touch_threshold]

    # Compute strength relative to most touches
    if result:
        max_touches = max(c["touches"] for c in result)
        for c in result:
            c["strength"] = c["touches"] / max_touches

    return result


def _add_cluster(clusters: list[dict], points: list[tuple[float, str]]) -> None:
    if not points:
        return
    prices = [p for p, _ in points]
    types = [t for _, t in points]
    # Use majority type
    sr_type = "resistance" if types.count("resistance") >= types.count("support") else "support"
    clusters.append({
        "price": float(np.mean(prices)),
        "type": sr_type,
        "touches": len(points),
        "strength": 0.0,
    })


def detect_trendlines(
    highs: np.ndarray,
    lows: np.ndarray,
    lookback: int = 100,
    min_touches: int = 2,
    tolerance_pct: float = 0.003,
) -> list[dict]:
    """Detect trendlines from swing points.

    Returns list of {"slope", "intercept", "type", "touches", "current_value"}.
    """
    n = len(highs)
    start = max(0, n - lookback)
    h = highs[start:]
    l = lows[start:]

    results: list[dict] = []

    # Uptrend lines from swing lows
    swing_lows = _find_swing_lows(l)
    _find_trend_lines(swing_lows, "up", len(h) - 1, tolerance_pct, min_touches, results)

    # Downtrend lines from swing highs
    swing_highs = _find_swing_highs(h)
    _find_trend_lines(swing_highs, "down", len(h) - 1, tolerance_pct, min_touches, results)

    return results


def _find_trend_lines(
    swings: list[tuple[int, float]],
    line_type: str,
    last_idx: int,
    tolerance_pct: float,
    min_touches: int,
    results: list[dict],
) -> None:
    """Find trend lines through swing points."""
    if len(swings) < 2:
        return

    seen: set[tuple[int, int]] = set()

    for i in range(len(swings)):
        for j in range(i + 1, len(swings)):
            idx_i, price_i = swings[i]
            idx_j, price_j = swings[j]

            if idx_i == idx_j:
                continue

            key = (idx_i, idx_j)
            if key in seen:
                continue
            seen.add(key)

            slope = (price_j - price_i) / (idx_j - idx_i)
            intercept = price_i - slope * idx_i

            # Check direction consistency
            if line_type == "up" and slope <= 0:
                continue
            if line_type == "down" and slope >= 0:
                continue

            # Count touches
            touches = 0
            for idx_k, price_k in swings:
                projected = slope * idx_k + intercept
                if projected == 0:
                    continue
                if abs(price_k - projected) / abs(projected) < tolerance_pct:
                    touches += 1

            if touches >= min_touches:
                current_value = slope * last_idx + intercept
                results.append({
                    "slope": slope,
                    "intercept": intercept,
                    "type": line_type,
                    "touches": touches,
                    "current_value": current_value,
                })

    # Deduplicate similar lines
    if len(results) > 10:
        results.sort(key=lambda x: x["touches"], reverse=True)
        del results[10:]


class IndicatorEngine:
    """Computes all technical indicators from OHLCV bar data."""

    def __init__(self, config: StrategyConfig) -> None:
        self._config = config

    def compute_all(
        self,
        opens: np.ndarray,
        highs: np.ndarray,
        lows: np.ndarray,
        closes: np.ndarray,
        volumes: np.ndarray,
    ) -> dict:
        """Compute all indicators and return a dict of results."""
        # EMAs
        emas = {}
        for period in self._config.ema_periods:
            emas[period] = compute_ema(closes, period)

        # SMAs (50, 100) for AI context
        smas = {
            50: compute_sma(closes, 50),
            100: compute_sma(closes, 100),
        }

        # Bollinger Bands
        bb_upper, bb_lower = compute_bollinger_bands(
            closes, self._config.bollinger_period, self._config.bollinger_std
        )

        # RSI (raw, for AI context alongside StochRSI)
        rsi = compute_rsi(closes, self._config.stoch_rsi_period)

        # Stochastic RSI
        stoch_k, stoch_d = compute_stochastic_rsi(
            closes,
            rsi_period=self._config.stoch_rsi_period,
            k_period=self._config.stoch_rsi_k,
            d_period=self._config.stoch_rsi_d,
        )

        # VWAP
        vwap = compute_vwap(highs, lows, closes, volumes)

        # Volume Profile (over last 50 bars)
        profile_count = min(50, len(highs))
        volume_profile = compute_volume_profile(
            highs[-profile_count:],
            lows[-profile_count:],
            closes[-profile_count:],
            volumes[-profile_count:],
            num_bins=20,
        )

        # Heikin-Ashi
        ha_open, ha_high, ha_low, ha_close = compute_heikin_ashi(
            opens, highs, lows, closes
        )
        ha_colors = detect_ha_color(ha_open, ha_close)

        # Support & Resistance
        sr_levels = detect_support_resistance(
            highs,
            lows,
            closes,
            lookback=self._config.sr_lookback_bars,
            touch_threshold=self._config.sr_touch_threshold,
        )

        # Trendlines
        trendlines = detect_trendlines(
            highs,
            lows,
            lookback=self._config.trendline_lookback_bars,
            min_touches=self._config.trendline_min_touches,
        )

        return {
            "emas": emas,
            "smas": smas,
            "bb_upper": bb_upper,
            "bb_lower": bb_lower,
            "rsi": rsi,
            "stoch_rsi_k": stoch_k,
            "stoch_rsi_d": stoch_d,
            "vwap": vwap,
            "volume_profile": volume_profile,
            "ha_open": ha_open,
            "ha_high": ha_high,
            "ha_low": ha_low,
            "ha_close": ha_close,
            "ha_colors": ha_colors,
            "support_resistance": sr_levels,
            "trendlines": trendlines,
        }
