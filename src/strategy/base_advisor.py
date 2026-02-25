"""Base AI advisor with shared prompt-building and response parsing logic.

Provides the abstract base class for provider-specific implementations
(Claude, Gemini, etc.) and shared utilities: prompt construction,
structured output schema, JSON fallback parsing, and DB logging.
"""

from __future__ import annotations

import json
import os
import threading
from abc import ABC, abstractmethod
from datetime import UTC, datetime
from typing import Literal

from pydantic import BaseModel, Field

from src.data.database import Database
from src.data.models import MarketContext, TradeRecommendation
from src.utils.logging import get_logger

log = get_logger("trader.ai")


class TradeRecommendationSchema(BaseModel):
    """Structured output schema for AI trade recommendations."""

    action: Literal["buy", "sell", "hold", "close_position"] = Field(
        description="The recommended trade action. Use 'close_position' to recommend "
        "closing an existing position when market conditions have changed."
    )
    confidence: float = Field(
        ge=0.0,
        le=1.0,
        description="Confidence level from 0.0 to 1.0",
    )
    reasoning: str = Field(
        description="Brief explanation of the analysis and recommendation",
    )
    entry_price: float | None = Field(
        default=None,
        description="Suggested entry price, or null for market orders",
    )
    target_price: float | None = Field(
        default=None,
        description="Suggested profit target price",
    )
    stop_price: float | None = Field(
        default=None,
        description="Suggested stop loss price",
    )


class BaseAIAdvisor(ABC):
    """Abstract base for AI advisors (Claude, Gemini, etc.)."""

    def __init__(
        self,
        db: Database,
        data_dir: str = "./app/data",
        search_provider: object | None = None,
    ) -> None:
        self._db = db
        self._search = search_provider  # BraveSearchProvider or None
        self._jsonl_path = os.path.join(data_dir, "ai_recommendations.jsonl")
        self._jsonl_lock = threading.Lock()  # Thread-safe for concurrent AI evaluations

        # Ensure directory exists
        os.makedirs(os.path.dirname(self._jsonl_path), exist_ok=True)

        # Load system prompt from skill.md (co-located in strategy/)
        skill_path = os.path.join(os.path.dirname(__file__), "skill.md")
        try:
            with open(skill_path) as f:
                self._system_prompt = f.read()
            log.info("skill_prompt_loaded", path=skill_path)
        except FileNotFoundError:
            log.warning("skill_prompt_not_found", path=skill_path)
            self._system_prompt = ""

    @abstractmethod
    async def get_trade_recommendation(
        self, context: MarketContext
    ) -> TradeRecommendation:
        """Get a trade recommendation from the AI provider."""
        ...

    @property
    @abstractmethod
    def model_name(self) -> str:
        """Return the model identifier string for logging/DB."""
        ...

    # ── Shared DB logging ─────────────────────────────────────

    async def _log_to_db(
        self,
        symbol: str,
        prompt: str,
        response_text: str,
        rec: TradeRecommendation,
        tokens_used: int,
    ) -> None:
        """Log AI decision to database."""
        try:
            await self._db.insert_ai_decision(
                symbol=symbol,
                timestamp=datetime.now(UTC),
                prompt_summary=prompt[:500],
                response_json=response_text,
                action=rec.action,
                confidence=rec.confidence,
                reasoning=rec.reasoning,
                model_used=self.model_name,
                tokens_used=tokens_used,
            )
        except Exception as e:
            log.warning("ai_db_log_failed", error=str(e))

    def _log_to_jsonl(
        self,
        symbol: str,
        rec: TradeRecommendation,
        tokens_used: int,
        current_price: float,
    ) -> None:
        """Append AI recommendation as a single JSON line to the JSONL file."""
        try:
            entry = {
                "timestamp": datetime.now(UTC).isoformat(),
                "symbol": symbol,
                "model": self.model_name,
                "action": rec.action,
                "confidence": rec.confidence,
                "reasoning": rec.reasoning,
                "entry_price": rec.entry_price,
                "target_price": rec.target_price,
                "stop_price": rec.stop_price,
                "tokens_used": tokens_used,
                "current_price": current_price,
            }
            with self._jsonl_lock:
                with open(self._jsonl_path, "a") as f:
                    f.write(json.dumps(entry) + "\n")
        except Exception as e:
            log.warning("ai_jsonl_log_failed", error=str(e))

    # ── Shared JSON fallback parsing ──────────────────────────

    def _parse_response(self, text: str) -> TradeRecommendation:
        """Parse JSON response into a TradeRecommendation (fallback)."""
        try:
            cleaned = text.strip()
            if cleaned.startswith("```"):
                lines = cleaned.split("\n")
                lines = [l for l in lines if not l.strip().startswith("```")]
                cleaned = "\n".join(lines)

            data = json.loads(cleaned)
            return TradeRecommendation(
                action=data.get("action", "hold"),
                confidence=float(data.get("confidence", 0.0)),
                reasoning=data.get("reasoning", ""),
                entry_price=data.get("entry_price"),
                target_price=data.get("target_price"),
                stop_price=data.get("stop_price"),
            )
        except (json.JSONDecodeError, KeyError, TypeError) as e:
            log.warning("ai_parse_failed", error=str(e), text=text[:200])
            return TradeRecommendation(
                action="hold",
                confidence=0.0,
                reasoning="Failed to parse AI response",
            )

    # ── News context enrichment ─────────────────────────────

    async def _enrich_prompt_with_news(self, prompt: str, symbol: str) -> str:
        """Append market news context from Brave Search if configured."""
        if not self._search:
            return prompt
        try:
            news = await self._search.get_context(symbol)
            if news:
                return prompt + "\n\n" + news
        except Exception as e:
            log.warning("news_context_failed", symbol=symbol, error=str(e))
        return prompt

    # ── Shared prompt building ────────────────────────────────

    def _build_market_summary(self, ctx: MarketContext) -> str:
        """Build the full market context prompt for the AI.

        Structure:
          1. Symbol + price + position info
          2. Current indicator snapshot (last values) for ALL timeframes
          3. Volume profile for all timeframes
          4. OHLCV bars with per-bar indicators for ALL timeframes
        """
        lines: list[str] = []

        # ── Header ───────────────────────────────────────────
        lines.append(f"Symbol: {ctx.symbol}")
        lines.append(f"Current Price: {ctx.current_price}")
        lines.append(f"Bid: {ctx.bid} | Ask: {ctx.ask}")

        # ── Position & P&L ───────────────────────────────────
        lines.append("")
        if ctx.current_position != 0 and ctx.entry_price > 0:
            direction = "LONG" if ctx.current_position > 0 else "SHORT"
            lines.append(
                f"Position: {direction} {abs(ctx.current_position)} "
                f"contracts @ {ctx.entry_price:.2f}"
            )
            # Show points P&L for clarity
            if ctx.current_position > 0:
                points_pnl = ctx.current_price - ctx.entry_price
            else:
                points_pnl = ctx.entry_price - ctx.current_price
            lines.append(
                f"Unrealized P&L: ${ctx.unrealized_pnl:.2f} ({points_pnl:.2f} points)"
            )
        else:
            pos_str = "FLAT" if ctx.current_position == 0 else (
                f"LONG {ctx.current_position}" if ctx.current_position > 0
                else f"SHORT {abs(ctx.current_position)}"
            )
            lines.append(f"Position: {pos_str}")
            lines.append(f"Unrealized P&L: ${ctx.unrealized_pnl:.2f}")
        lines.append(f"Daily P&L: ${ctx.daily_pnl:.2f}")
        lines.append(f"Trades Today: {ctx.trades_today}")

        if ctx.recent_trades:
            lines.append("")
            lines.append("Recent trades:")
            for t in ctx.recent_trades[:5]:
                pnl = t.get("pnl", 0) or 0
                lines.append(
                    f"  {t.get('action', '?')} @ {t.get('entry_price', '?')} -> "
                    f"P&L: ${pnl:.2f}"
                )

        # ── Current Indicator Snapshot (all timeframes) ──────
        lines.append("")
        lines.append("=" * 60)
        lines.append("CURRENT INDICATOR VALUES (last values)")
        lines.append("=" * 60)

        # Primary (5min)
        lines.append("")
        lines.append("--- 5min (Primary) ---")
        self._append_indicator_snapshot(lines, ctx.indicators, ctx.current_price)

        # Higher timeframes
        for tf_name, tf_ind in ctx.mtf_indicators.items():
            if not tf_ind:
                continue
            lines.append("")
            lines.append(f"--- {tf_name} ---")
            self._append_indicator_snapshot(lines, tf_ind, ctx.current_price)

        # ── Volume Profile ───────────────────────────────────
        vol_profile = ctx.indicators.get("volume_profile", [])
        if vol_profile:
            lines.append("")
            lines.append("--- Volume Profile (5min, last 50 bars) ---")
            lines.append("Top levels by volume:")
            for vp in vol_profile[:5]:
                lines.append(
                    f"  {vp['price_mid']:.2f} "
                    f"({vp['price_low']:.2f}-{vp['price_high']:.2f}): "
                    f"vol={vp['volume']:.0f} ({vp['pct']:.1f}%)"
                )
            lines.append(f"  POC (Point of Control): {vol_profile[0]['price_mid']:.2f}")

        # Higher TF volume profiles
        for tf_name, tf_ind in ctx.mtf_indicators.items():
            tf_vp = tf_ind.get("volume_profile", []) if tf_ind else []
            if tf_vp:
                lines.append("")
                lines.append(f"--- Volume Profile ({tf_name}, last 50 bars) ---")
                poc = tf_vp[0]
                lines.append(f"  POC: {poc['price_mid']:.2f} ({poc['pct']:.1f}% of volume)")
                for vp in tf_vp[1:4]:
                    lines.append(
                        f"  {vp['price_mid']:.2f}: vol={vp['volume']:.0f} ({vp['pct']:.1f}%)"
                    )

        # ── OHLCV Bars with Per-Bar Indicators ───────────────
        if ctx.ohlcv_bars:
            lines.append("")
            lines.append("=" * 60)
            lines.append("OHLCV BARS WITH INDICATORS")
            lines.append("=" * 60)

            # Ensure 5min comes first, then other TFs in order
            tf_order = ["5min"] + [k for k in ctx.ohlcv_bars if k != "5min"]
            for tf_name in tf_order:
                bars = ctx.ohlcv_bars.get(tf_name, [])
                if not bars:
                    continue

                lines.append("")
                lines.append(f"--- {tf_name} (last {len(bars)} bars) ---")

                # Build header from the last bar's keys
                sample = bars[-1] if bars else {}
                ind_keys = [k for k in sample if k not in ("ts", "o", "h", "l", "c", "v")]

                header = "Timestamp          |   Open |   High |    Low |  Close |    Vol"
                for k in ind_keys:
                    header += f" | {k:>7}"
                lines.append(header)

                for bar in bars:
                    row = (
                        f"{bar.get('ts', ''):18s}  "
                        f"{bar.get('o', 0):>7.2f}  "
                        f"{bar.get('h', 0):>7.2f}  "
                        f"{bar.get('l', 0):>7.2f}  "
                        f"{bar.get('c', 0):>7.2f}  "
                        f"{bar.get('v', 0):>7.0f}"
                    )
                    for k in ind_keys:
                        val = bar.get(k, "")
                        if isinstance(val, float):
                            row += f"  {val:>7.2f}"
                        else:
                            row += f"  {str(val):>7}"
                    lines.append(row)

        return "\n".join(lines)

    def _append_indicator_snapshot(
        self, lines: list[str], indicators: dict, price: float
    ) -> None:
        """Append current (last) indicator values for a single timeframe."""
        # EMAs
        emas = indicators.get("emas", {})
        if emas:
            ema_parts = []
            for period, values in sorted(emas.items()):
                val = values[-1] if len(values) > 0 and not _isnan(values[-1]) else None
                if val is not None:
                    ema_parts.append(f"EMA{period}={val:.2f}")
            if ema_parts:
                lines.append(f"  EMAs: {', '.join(ema_parts)}")

                # Trend direction
                sorted_periods = sorted(emas.keys())
                vals = []
                for p in sorted_periods:
                    v = emas[p][-1] if len(emas[p]) > 0 else None
                    if v is not None and not _isnan(v):
                        vals.append(v)
                if len(vals) >= 2:
                    if all(vals[i] > vals[i + 1] for i in range(len(vals) - 1)):
                        lines.append("  EMA Trend: BULLISH (short > long)")
                    elif all(vals[i] < vals[i + 1] for i in range(len(vals) - 1)):
                        lines.append("  EMA Trend: BEARISH (short < long)")
                    else:
                        lines.append("  EMA Trend: MIXED")

        # SMAs
        smas = indicators.get("smas", {})
        if smas:
            sma_parts = []
            for period, values in sorted(smas.items()):
                val = values[-1] if len(values) > 0 and not _isnan(values[-1]) else None
                if val is not None:
                    sma_parts.append(f"SMA{period}={val:.2f}")
            if sma_parts:
                lines.append(f"  SMAs: {', '.join(sma_parts)}")

        # Bollinger Bands
        bb_upper = indicators.get("bb_upper")
        bb_lower = indicators.get("bb_lower")
        if bb_upper is not None and len(bb_upper) > 0 and bb_lower is not None and len(bb_lower) > 0:
            u_val = bb_upper[-1] if not _isnan(bb_upper[-1]) else None
            l_val = bb_lower[-1] if not _isnan(bb_lower[-1]) else None
            if u_val is not None and l_val is not None:
                width = u_val - l_val
                pos = "above upper" if price > u_val else "below lower" if price < l_val else "inside bands"
                lines.append(f"  Bollinger Bands: upper={u_val:.2f}, lower={l_val:.2f} (width={width:.2f}, price {pos})")

        # RSI
        rsi = indicators.get("rsi")
        if rsi is not None and len(rsi) > 0 and not _isnan(rsi[-1]):
            rsi_val = rsi[-1]
            zone = "OVERSOLD" if rsi_val < 30 else "OVERBOUGHT" if rsi_val > 70 else "NEUTRAL"
            lines.append(f"  RSI: {rsi_val:.1f} [{zone}]")

        # StochRSI
        k = indicators.get("stoch_rsi_k")
        d = indicators.get("stoch_rsi_d")
        if k is not None and len(k) > 0 and d is not None and len(d) > 0:
            k_val = k[-1] if not _isnan(k[-1]) else None
            d_val = d[-1] if not _isnan(d[-1]) else None
            if k_val is not None and d_val is not None:
                zone = "OVERSOLD" if k_val < 20 else "OVERBOUGHT" if k_val > 80 else "NEUTRAL"
                cross = ""
                if len(k) > 1 and len(d) > 1:
                    if not _isnan(k[-2]) and not _isnan(d[-2]):
                        if k[-2] < d[-2] and k_val > d_val:
                            cross = " (K crossed above D - BULLISH)"
                        elif k[-2] > d[-2] and k_val < d_val:
                            cross = " (K crossed below D - BEARISH)"
                lines.append(f"  StochRSI: K={k_val:.1f}, D={d_val:.1f} [{zone}]{cross}")

        # VWAP
        vwap = indicators.get("vwap")
        if vwap is not None and len(vwap) > 0 and not _isnan(vwap[-1]):
            vwap_val = vwap[-1]
            above_below = "above" if price > vwap_val else "below"
            lines.append(f"  VWAP: {vwap_val:.2f} (price {above_below})")

        # Heikin-Ashi
        ha_colors = indicators.get("ha_colors")
        if ha_colors is not None and len(ha_colors) >= 5:
            last_5 = ha_colors[-5:]
            color_str = ", ".join(
                "green" if c == 1 else "red" if c == -1 else "doji"
                for c in last_5
            )
            green_count = sum(1 for c in last_5 if c == 1)
            lines.append(f"  Heikin-Ashi (last 5): [{color_str}] ({green_count}/5 green)")

        # Support & Resistance
        sr_levels = indicators.get("support_resistance", [])
        if sr_levels:
            supports = [s for s in sr_levels if s["type"] == "support"]
            resistances = [s for s in sr_levels if s["type"] == "resistance"]
            if supports:
                nearest_sup = min(supports, key=lambda s: abs(s["price"] - price))
                lines.append(
                    f"  Support: {nearest_sup['price']:.2f} ({nearest_sup['touches']} touches)"
                )
            if resistances:
                nearest_res = min(resistances, key=lambda s: abs(s["price"] - price))
                lines.append(
                    f"  Resistance: {nearest_res['price']:.2f} ({nearest_res['touches']} touches)"
                )

        # Trendlines
        trendlines = indicators.get("trendlines", [])
        if trendlines:
            for tl in trendlines[:3]:
                above_below = "above" if price > tl["current_value"] else "below"
                lines.append(
                    f"  Trendline ({tl['type']}): {tl['current_value']:.2f}, "
                    f"price {above_below} ({tl['touches']} touches)"
                )


def _isnan(val) -> bool:
    try:
        import numpy as np
        return np.isnan(val)
    except (TypeError, ValueError):
        return False
