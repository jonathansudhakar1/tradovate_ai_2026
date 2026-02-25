"""Strategy engine that combines technical indicators with AI for trade decisions."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, time, timedelta
from zoneinfo import ZoneInfo

import numpy as np

from src.config import StrategyConfig, SymbolConfig, TradingHoursConfig
from src.data.models import FinalSignal, MarketContext, TechnicalSignal
from src.strategy.base_advisor import BaseAIAdvisor
from src.strategy.indicators import IndicatorEngine
from src.utils.logging import get_logger

log = get_logger("trader.strategy")

# US market hours in UTC (Eastern: 9:30-16:00)
US_MARKET_OPEN = time(14, 30)  # 9:30 AM ET = 14:30 UTC
US_MARKET_CLOSE = time(21, 0)  # 4:00 PM ET = 21:00 UTC


class StrategyEngine:
    """Per-symbol strategy engine. Evaluates technicals + AI to produce signals."""

    def __init__(
        self,
        symbol_config: SymbolConfig,
        strategy_config: StrategyConfig,
        trading_hours_config: TradingHoursConfig,
        indicator_engine: IndicatorEngine,
        ai_advisor: BaseAIAdvisor,
    ) -> None:
        self._sym = symbol_config
        self._strat = strategy_config
        self._hours = trading_hours_config
        self._indicators = indicator_engine
        self._ai = ai_advisor
        self._last_bar_time: datetime | None = None
        self._lock = asyncio.Lock()

    def _local_to_utc_time(self, local_time_str: str) -> time:
        """Convert a 'HH:MM' local time string to a UTC time for today."""
        h, m = local_time_str.split(":")
        tz = ZoneInfo(self._hours.timezone)
        now_utc = datetime.now(UTC)
        local_dt = datetime.combine(
            now_utc.astimezone(tz).date(),
            time(int(h), int(m)),
            tzinfo=tz,
        )
        return local_dt.astimezone(UTC).time()

    def is_within_trading_hours(self) -> bool:
        """Check if current time is within configured trading hours."""
        now = datetime.now(UTC)
        now_time = now.time()

        if self._hours.mode == "24h":
            return True

        if self._hours.mode == "us_market":
            open_time = US_MARKET_OPEN
            close_time = US_MARKET_CLOSE
        elif self._hours.mode == "custom" and self._hours.custom_start and self._hours.custom_end:
            open_time = self._local_to_utc_time(self._hours.custom_start)
            close_time = self._local_to_utc_time(self._hours.custom_end)
        else:
            return True

        # Buffer after open
        if self._hours.no_trade_before_minutes > 0:
            dt_open = datetime.combine(now.date(), open_time, tzinfo=UTC)
            buffered_open = (dt_open + timedelta(minutes=self._hours.no_trade_before_minutes)).time()
        else:
            buffered_open = open_time

        return buffered_open <= now_time <= close_time

    def should_flatten(self) -> bool:
        """Check if we should flatten positions (near market close)."""
        now = datetime.now(UTC)
        now_time = now.time()

        if self._hours.mode == "24h":
            return False

        if self._hours.mode == "us_market":
            close_time = US_MARKET_CLOSE
        elif self._hours.mode == "custom" and self._hours.custom_end:
            close_time = self._local_to_utc_time(self._hours.custom_end)
        else:
            return False

        dt_close = datetime.combine(now.date(), close_time, tzinfo=UTC)
        flatten_time = (dt_close - timedelta(minutes=self._hours.flatten_before_close_minutes)).time()

        return now_time >= flatten_time

    def should_stop_entries(self) -> bool:
        """Check if we should stop opening new positions (near market close).

        Returns True when in the no-new-entries window. This is a wider
        window than should_flatten() — it starts earlier. Buy/sell signals
        should be blocked, but close_position signals should still be allowed.
        """
        now = datetime.now(UTC)
        now_time = now.time()

        if self._hours.mode == "24h":
            return False

        if self._hours.mode == "us_market":
            close_time = US_MARKET_CLOSE
        elif self._hours.mode == "custom" and self._hours.custom_end:
            close_time = self._local_to_utc_time(self._hours.custom_end)
        else:
            return False

        dt_close = datetime.combine(now.date(), close_time, tzinfo=UTC)
        stop_entries_time = (
            dt_close - timedelta(minutes=self._hours.no_new_entries_before_close_minutes)
        ).time()

        return now_time >= stop_entries_time

    def is_new_bar(self, latest_bar_time: datetime) -> bool:
        """Check if a new bar has formed since last evaluation."""
        if self._last_bar_time is None or latest_bar_time > self._last_bar_time:
            self._last_bar_time = latest_bar_time
            return True
        return False

    def evaluate_technicals(
        self, indicators: dict, current_price: float
    ) -> TechnicalSignal:
        """Score technical indicators to produce a signal.

        Each component contributes a signed weight:
            positive = bullish, negative = bearish
        The sum is normalized to a direction and strength.
        """
        components: dict[str, float] = {}
        total = 0.0

        # 1. EMA alignment and crossover
        emas = indicators.get("emas", {})
        ema_score = self._score_emas(emas, current_price)
        components["ema_alignment"] = ema_score
        total += ema_score

        # 2. EMA crossover (fast crossing slow)
        ema_cross = self._score_ema_crossover(emas)
        components["ema_crossover"] = ema_cross
        total += ema_cross

        # 3. Stochastic RSI
        stoch_score = self._score_stoch_rsi(
            indicators.get("stoch_rsi_k"),
            indicators.get("stoch_rsi_d"),
        )
        components["stoch_rsi"] = stoch_score
        total += stoch_score

        # 4. Heikin-Ashi color streak
        ha_score = self._score_heikin_ashi(indicators.get("ha_colors"))
        components["heikin_ashi"] = ha_score
        total += ha_score

        # 5. Support/Resistance proximity
        sr_score = self._score_support_resistance(
            indicators.get("support_resistance", []),
            current_price,
        )
        components["support_resistance"] = sr_score
        total += sr_score

        # 6. Trendline position
        tl_score = self._score_trendlines(
            indicators.get("trendlines", []),
            current_price,
        )
        components["trendlines"] = tl_score
        total += tl_score

        # Determine direction and strength
        strength = min(abs(total), 1.0)
        if total > 0 and strength >= self._strat.min_signal_strength:
            direction = "buy"
        elif total < 0 and strength >= self._strat.min_signal_strength:
            direction = "sell"
        else:
            direction = "hold"

        return TechnicalSignal(
            direction=direction,
            strength=strength,
            components=components,
        )

    def combine_signals(
        self, technical: TechnicalSignal, ai_rec=None, has_position: bool = False
    ) -> FinalSignal:
        """Combine technical signal with AI recommendation."""
        # Priority 1: AI recommends closing an open position
        if ai_rec and ai_rec.action == "close_position" and has_position:
            return FinalSignal(
                action="close_position",
                confidence=ai_rec.confidence,
                reasoning=f"AI recommends closing position: {ai_rec.reasoning}",
                entry_price=ai_rec.entry_price,
                target_price=ai_rec.target_price,
                stop_price=ai_rec.stop_price,
            )

        # Ignore close_position when there is no position
        if ai_rec and ai_rec.action == "close_position" and not has_position:
            return FinalSignal(
                action="hold",
                confidence=0.0,
                reasoning="AI suggested close_position but no position open",
            )

        # In ai_only_mode, use AI decision directly (no tech gate)
        if self._strat.ai_only_mode and ai_rec is not None:
            if ai_rec.action in ("buy", "sell"):
                return FinalSignal(
                    action=ai_rec.action,
                    confidence=ai_rec.confidence,
                    reasoning=f"AI-only mode: {ai_rec.reasoning}",
                    entry_price=ai_rec.entry_price,
                    target_price=ai_rec.target_price,
                    stop_price=ai_rec.stop_price,
                )
            return FinalSignal(
                action="hold",
                confidence=0.0,
                reasoning=f"AI-only mode: {ai_rec.reasoning}",
            )

        if technical.direction == "hold":
            # Allow high-confidence AI to override neutral technicals
            if (
                ai_rec is not None
                and self._strat.ai_confirmation_required
                and ai_rec.action in ("buy", "sell")
                and ai_rec.confidence >= self._strat.ai_min_confidence
            ):
                return FinalSignal(
                    action=ai_rec.action,
                    confidence=ai_rec.confidence,
                    reasoning=f"AI override (confidence {ai_rec.confidence:.2f}): {ai_rec.reasoning}",
                    entry_price=ai_rec.entry_price,
                    target_price=ai_rec.target_price,
                    stop_price=ai_rec.stop_price,
                )
            hold_reason = "Technical signal is hold"
            if ai_rec and ai_rec.action in ("buy", "sell"):
                hold_reason += (
                    f" (AI suggested {ai_rec.action} but confidence "
                    f"{ai_rec.confidence:.2f} < {self._strat.ai_min_confidence})"
                )
            return FinalSignal(
                action="hold",
                confidence=0.0,
                reasoning=hold_reason,
            )

        if ai_rec is None or not self._strat.ai_confirmation_required:
            return FinalSignal(
                action=technical.direction,
                confidence=technical.strength,
                reasoning=f"Technical signal: {technical.direction} (strength={technical.strength:.2f})",
            )

        # Both agree — propagate AI price suggestions
        if ai_rec.action == technical.direction:
            combined_conf = (technical.strength + ai_rec.confidence) / 2
            return FinalSignal(
                action=technical.direction,
                confidence=combined_conf,
                reasoning=(
                    f"Technical ({technical.direction}, {technical.strength:.2f}) + "
                    f"AI ({ai_rec.action}, {ai_rec.confidence:.2f}) agree. "
                    f"{ai_rec.reasoning}"
                ),
                entry_price=ai_rec.entry_price,
                target_price=ai_rec.target_price,
                stop_price=ai_rec.stop_price,
            )

        # AI says hold but technical is strong
        if ai_rec.action == "hold" and technical.strength >= 0.8:
            return FinalSignal(
                action=technical.direction,
                confidence=technical.strength * 0.7,
                reasoning=(
                    f"Strong technical ({technical.strength:.2f}) overrides AI hold. "
                    f"AI reasoning: {ai_rec.reasoning}"
                ),
            )

        # Disagree
        return FinalSignal(
            action="hold",
            confidence=0.0,
            reasoning=(
                f"Technical ({technical.direction}) and AI ({ai_rec.action}) disagree. "
                f"Holding. AI: {ai_rec.reasoning}"
            ),
        )

    async def evaluate(
        self,
        opens: np.ndarray,
        highs: np.ndarray,
        lows: np.ndarray,
        closes: np.ndarray,
        volumes: np.ndarray,
        current_price: float,
        bid: float,
        ask: float,
        current_position: int,
        unrealized_pnl: float,
        daily_pnl: float,
        trades_today: int,
        recent_trades: list[dict] | None = None,
        mtf_indicators: dict[str, dict] | None = None,
        ohlcv_bars: dict[str, list[dict]] | None = None,
        entry_price: float = 0.0,
        position_direction: str = "flat",
    ) -> FinalSignal:
        """Full evaluation: compute indicators, get AI advice, combine.

        When ai_only_mode is True, the AI is always consulted and the
        technical score is informational only.  When there is an open
        position, the AI is consulted even if technicals say "hold" so
        that it can recommend close_position.
        """
        if self._lock.locked():
            log.warning("strategy_locked_skipping", symbol=self._sym.name)
            return FinalSignal(
                action="hold", confidence=0.0, reasoning="Strategy engine is busy (locked)"
            )

        async with self._lock:
            # Compute indicators
            indicators = self._indicators.compute_all(
                opens, highs, lows, closes, volumes
            )

            # Evaluate technicals
            tech_signal = self.evaluate_technicals(indicators, current_price)
            log.info(
                "technical_signal",
                symbol=self._sym.name,
                direction=tech_signal.direction,
                strength=tech_signal.strength,
                components=tech_signal.components,
            )

            has_position = current_position != 0

            # In standard mode: if no signal AND no position AND AI not required,
            # skip AI entirely.  When ai_confirmation_required is True, always
            # consult the AI so every evaluation is logged.
            if (
                tech_signal.direction == "hold"
                and not has_position
                and not self._strat.ai_only_mode
                and not self._strat.ai_confirmation_required
            ):
                return FinalSignal(
                    action="hold", confidence=0.0,
                    reasoning="No technical signal and no position",
                )

            # Get AI recommendation
            ai_rec = None
            if self._strat.ai_confirmation_required or self._strat.ai_only_mode:
                try:
                    context = MarketContext(
                        symbol=self._sym.name,
                        current_price=current_price,
                        bid=bid,
                        ask=ask,
                        indicators=indicators,
                        current_position=current_position,
                        unrealized_pnl=unrealized_pnl,
                        entry_price=entry_price,
                        position_direction=position_direction,
                        daily_pnl=daily_pnl,
                        trades_today=trades_today,
                        recent_trades=recent_trades or [],
                        mtf_indicators=mtf_indicators or {},
                        ohlcv_bars=ohlcv_bars or {},
                    )
                    ai_rec = await self._ai.get_trade_recommendation(context)
                except Exception as e:
                    log.error(
                        "ai_advisor_failed",
                        symbol=self._sym.name,
                        error=str(e),
                    )
                    # Continue with ai_rec=None — combine_signals handles this gracefully

            return self.combine_signals(tech_signal, ai_rec, has_position=has_position)

    # ── Private scoring methods ─────────────────────────────

    def _score_emas(self, emas: dict, price: float) -> float:
        """Score EMA alignment: +0.15 bullish, -0.15 bearish."""
        sorted_periods = sorted(emas.keys())
        if len(sorted_periods) < 2:
            return 0.0

        vals = []
        for p in sorted_periods:
            arr = emas[p]
            if len(arr) > 0 and not _isnan(arr[-1]):
                vals.append(arr[-1])
            else:
                return 0.0

        # Check if price is above all EMAs (bullish) or below (bearish)
        if price > vals[0] and all(vals[i] > vals[i + 1] for i in range(len(vals) - 1)):
            return 0.15
        elif price < vals[0] and all(vals[i] < vals[i + 1] for i in range(len(vals) - 1)):
            return -0.15
        return 0.0

    def _score_ema_crossover(self, emas: dict) -> float:
        """Score recent EMA crossover: +0.20 bullish cross, -0.20 bearish."""
        sorted_periods = sorted(emas.keys())
        if len(sorted_periods) < 2:
            return 0.0

        fast = emas[sorted_periods[0]]
        slow = emas[sorted_periods[1]]

        if len(fast) < 4 or len(slow) < 4:
            return 0.0

        # Check last 3 bars for crossover
        for i in range(-3, 0):
            try:
                if _isnan(fast[i - 1]) or _isnan(slow[i - 1]) or _isnan(fast[i]) or _isnan(slow[i]):
                    continue
                if fast[i - 1] < slow[i - 1] and fast[i] > slow[i]:
                    return 0.20  # Bullish cross
                if fast[i - 1] > slow[i - 1] and fast[i] < slow[i]:
                    return -0.20  # Bearish cross
            except IndexError:
                continue
        return 0.0

    def _score_stoch_rsi(
        self, k: np.ndarray | None, d: np.ndarray | None
    ) -> float:
        """Score StochRSI: +0.20 bullish crossover from oversold, etc."""
        if k is None or d is None or len(k) < 2 or len(d) < 2:
            return 0.0

        k_curr, d_curr = k[-1], d[-1]
        k_prev, d_prev = k[-2], d[-2]

        if _isnan(k_curr) or _isnan(d_curr) or _isnan(k_prev) or _isnan(d_prev):
            return 0.0

        # Bullish: K crosses above D from oversold zone
        if k_prev < d_prev and k_curr > d_curr and k_curr < 30:
            return 0.20
        # Bearish: K crosses below D from overbought zone
        if k_prev > d_prev and k_curr < d_curr and k_curr > 70:
            return -0.20
        # Mild signals
        if k_curr < 20:
            return 0.10  # Oversold
        if k_curr > 80:
            return -0.10  # Overbought
        return 0.0

    def _score_heikin_ashi(self, ha_colors: np.ndarray | None) -> float:
        """Score Heikin-Ashi candle streak: +0.15 for 3+ green, etc."""
        if ha_colors is None or len(ha_colors) < 3:
            return 0.0

        last_n = ha_colors[-self._strat.heikin_ashi_lookback :]
        greens = sum(1 for c in last_n if c == 1)
        reds = sum(1 for c in last_n if c == -1)

        threshold = max(3, len(last_n) * 0.6)
        if greens >= threshold:
            return 0.15
        elif reds >= threshold:
            return -0.15
        return 0.0

    def _score_support_resistance(
        self, levels: list[dict], price: float
    ) -> float:
        """Score proximity to S/R: +0.15 bounce off support, etc."""
        if not levels:
            return 0.0

        supports = [l for l in levels if l["type"] == "support"]
        resistances = [l for l in levels if l["type"] == "resistance"]

        score = 0.0
        proximity_pct = 0.003  # 0.3%

        # Near support and price above it = bullish
        for s in supports:
            if s["price"] > 0 and abs(price - s["price"]) / s["price"] < proximity_pct:
                if price >= s["price"]:
                    score += 0.15
                    break

        # Near resistance and price below it = bearish
        for r in resistances:
            if r["price"] > 0 and abs(price - r["price"]) / r["price"] < proximity_pct:
                if price <= r["price"]:
                    score -= 0.15
                    break

        return score

    def _score_trendlines(
        self, trendlines: list[dict], price: float
    ) -> float:
        """Score trendline proximity: +0.15 above uptrend, -0.15 below downtrend."""
        if not trendlines:
            return 0.0

        score = 0.0
        for tl in trendlines[:3]:  # Top 3
            cv = tl["current_value"]
            if cv == 0:
                continue
            proximity = abs(price - cv) / abs(cv)
            if proximity < 0.005:  # Within 0.5%
                if tl["type"] == "up" and price >= cv:
                    score += 0.15
                    break
                elif tl["type"] == "down" and price <= cv:
                    score -= 0.15
                    break
        return score


def _isnan(val) -> bool:
    try:
        return np.isnan(val)
    except (TypeError, ValueError):
        return False
