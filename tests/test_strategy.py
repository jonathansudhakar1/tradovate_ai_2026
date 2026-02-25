"""Tests for the strategy engine."""

from __future__ import annotations

import numpy as np
import pytest

from src.config import StrategyConfig, SymbolConfig, TradingHoursConfig
from src.data.models import FinalSignal, TechnicalSignal, TradeRecommendation
from src.strategy.engine import StrategyEngine
from src.strategy.indicators import IndicatorEngine


def _make_engine(
    ai_confirmation: bool = True,
    min_signal: float = 0.6,
) -> StrategyEngine:
    sym = SymbolConfig(name="ESH6", product_name="ES")
    strat = StrategyConfig(
        ai_confirmation_required=ai_confirmation,
        min_signal_strength=min_signal,
    )
    hours = TradingHoursConfig(mode="24h")
    indicators = IndicatorEngine(strat)
    # ai_advisor is not used directly in these unit tests
    return StrategyEngine(
        symbol_config=sym,
        strategy_config=strat,
        trading_hours_config=hours,
        indicator_engine=indicators,
        ai_advisor=None,  # type: ignore
    )


class TestTechnicalScoring:
    def test_hold_when_no_signal(self):
        engine = _make_engine()
        # Empty indicators → hold
        signal = engine.evaluate_technicals({}, 5000.0)
        assert signal.direction == "hold"

    def test_bullish_ema_alignment(self):
        engine = _make_engine(min_signal=0.1)
        # Price above all EMAs, short above long
        emas = {
            9: np.array([5010.0]),
            21: np.array([5005.0]),
            50: np.array([5000.0]),
            200: np.array([4990.0]),
        }
        signal = engine.evaluate_technicals({"emas": emas}, 5015.0)
        assert signal.components["ema_alignment"] > 0

    def test_bearish_ema_alignment(self):
        engine = _make_engine(min_signal=0.1)
        emas = {
            9: np.array([4990.0]),
            21: np.array([4995.0]),
            50: np.array([5000.0]),
            200: np.array([5010.0]),
        }
        signal = engine.evaluate_technicals({"emas": emas}, 4985.0)
        assert signal.components["ema_alignment"] < 0

    def test_stoch_rsi_bullish_crossover(self):
        engine = _make_engine(min_signal=0.1)
        # K crosses above D from oversold
        k = np.array([15.0, 25.0])
        d = np.array([20.0, 20.0])
        signal = engine.evaluate_technicals(
            {"stoch_rsi_k": k, "stoch_rsi_d": d}, 5000.0
        )
        assert signal.components["stoch_rsi"] > 0

    def test_heikin_ashi_green_streak(self):
        engine = _make_engine(min_signal=0.1)
        colors = np.array([1, 1, 1, 1, 1], dtype=np.int8)  # 5 greens
        signal = engine.evaluate_technicals(
            {"ha_colors": colors}, 5000.0
        )
        assert signal.components["heikin_ashi"] > 0

    def test_heikin_ashi_red_streak(self):
        engine = _make_engine(min_signal=0.1)
        colors = np.array([-1, -1, -1, -1, -1], dtype=np.int8)
        signal = engine.evaluate_technicals(
            {"ha_colors": colors}, 5000.0
        )
        assert signal.components["heikin_ashi"] < 0


class TestCombineSignals:
    def test_hold_when_technical_hold(self):
        engine = _make_engine()
        tech = TechnicalSignal(direction="hold", strength=0.0)
        result = engine.combine_signals(tech, None)
        assert result.action == "hold"

    def test_no_ai_confirmation_uses_technical(self):
        engine = _make_engine(ai_confirmation=False)
        tech = TechnicalSignal(direction="buy", strength=0.7)
        result = engine.combine_signals(tech, None)
        assert result.action == "buy"
        assert result.confidence == 0.7

    def test_both_agree_buy(self):
        engine = _make_engine()
        tech = TechnicalSignal(direction="buy", strength=0.7)
        ai = TradeRecommendation(
            action="buy", confidence=0.8, reasoning="AI agrees"
        )
        result = engine.combine_signals(tech, ai)
        assert result.action == "buy"
        assert result.confidence == pytest.approx(0.75)

    def test_disagree_hold(self):
        engine = _make_engine()
        tech = TechnicalSignal(direction="buy", strength=0.7)
        ai = TradeRecommendation(
            action="sell", confidence=0.8, reasoning="AI says sell"
        )
        result = engine.combine_signals(tech, ai)
        assert result.action == "hold"

    def test_strong_tech_overrides_ai_hold(self):
        engine = _make_engine()
        tech = TechnicalSignal(direction="buy", strength=0.85)
        ai = TradeRecommendation(
            action="hold", confidence=0.5, reasoning="AI uncertain"
        )
        result = engine.combine_signals(tech, ai)
        assert result.action == "buy"
        assert result.confidence < 0.85  # Reduced

    def test_weak_tech_respects_ai_hold(self):
        engine = _make_engine()
        tech = TechnicalSignal(direction="buy", strength=0.65)
        ai = TradeRecommendation(
            action="hold", confidence=0.5, reasoning="AI says hold"
        )
        result = engine.combine_signals(tech, ai)
        assert result.action == "hold"

    def test_ai_override_tech_hold_high_confidence(self):
        """High-confidence AI buy overrides tech hold when ai_confirmation_required."""
        engine = _make_engine()
        tech = TechnicalSignal(direction="hold", strength=0.05)
        ai = TradeRecommendation(
            action="buy", confidence=0.75, reasoning="Strong reversal",
            entry_price=5100.0, target_price=5115.0, stop_price=5090.0,
        )
        result = engine.combine_signals(tech, ai)
        assert result.action == "buy"
        assert result.confidence == 0.75
        assert "AI override" in result.reasoning
        assert result.entry_price == 5100.0
        assert result.target_price == 5115.0
        assert result.stop_price == 5090.0

    def test_ai_override_tech_hold_low_confidence_stays_hold(self):
        """Low-confidence AI buy does NOT override tech hold."""
        engine = _make_engine()
        tech = TechnicalSignal(direction="hold", strength=0.05)
        ai = TradeRecommendation(
            action="buy", confidence=0.5, reasoning="Weak signal",
        )
        result = engine.combine_signals(tech, ai)
        assert result.action == "hold"
        assert "AI suggested buy but confidence 0.50 < 0.7" in result.reasoning

    def test_ai_override_sell_tech_hold(self):
        """High-confidence AI sell also overrides tech hold."""
        engine = _make_engine()
        tech = TechnicalSignal(direction="hold", strength=0.0)
        ai = TradeRecommendation(
            action="sell", confidence=0.85, reasoning="Breakdown imminent",
        )
        result = engine.combine_signals(tech, ai)
        assert result.action == "sell"
        assert result.confidence == 0.85

    def test_ai_override_disabled_without_ai_confirmation(self):
        """AI override does NOT apply when ai_confirmation_required is False."""
        engine = _make_engine(ai_confirmation=False)
        tech = TechnicalSignal(direction="hold", strength=0.0)
        ai = TradeRecommendation(
            action="buy", confidence=0.9, reasoning="Strong buy",
        )
        result = engine.combine_signals(tech, ai)
        assert result.action == "hold"


class TestTradingHours:
    def test_24h_always_trading(self):
        engine = _make_engine()
        engine._hours = TradingHoursConfig(mode="24h")
        assert engine.is_within_trading_hours() is True

    def test_24h_no_flatten(self):
        engine = _make_engine()
        engine._hours = TradingHoursConfig(mode="24h")
        assert engine.should_flatten() is False

    def test_24h_no_stop_entries(self):
        engine = _make_engine()
        engine._hours = TradingHoursConfig(mode="24h")
        assert engine.should_stop_entries() is False

    def test_us_market_stop_entries_in_window(self):
        """should_stop_entries returns True when within the no-new-entries window."""
        from datetime import datetime, UTC
        from unittest.mock import patch

        engine = _make_engine()
        engine._hours = TradingHoursConfig(
            mode="us_market",
            no_new_entries_before_close_minutes=15,
            flatten_before_close_minutes=5,
        )
        # 20:50 UTC = 10 min before 21:00 close → inside 15-min window, before 5-min flatten
        mock_now = datetime(2026, 2, 25, 20, 50, 0, tzinfo=UTC)
        with patch("src.strategy.engine.datetime") as mock_dt:
            mock_dt.now.return_value = mock_now
            mock_dt.combine = datetime.combine
            assert engine.should_stop_entries() is True
            assert engine.should_flatten() is False

    def test_us_market_stop_entries_false_during_trading(self):
        """should_stop_entries returns False during normal trading hours."""
        from datetime import datetime, UTC
        from unittest.mock import patch

        engine = _make_engine()
        engine._hours = TradingHoursConfig(
            mode="us_market",
            no_new_entries_before_close_minutes=15,
        )
        # 18:00 UTC = 3 hours before close → well outside the 15-min window
        mock_now = datetime(2026, 2, 25, 18, 0, 0, tzinfo=UTC)
        with patch("src.strategy.engine.datetime") as mock_dt:
            mock_dt.now.return_value = mock_now
            mock_dt.combine = datetime.combine
            assert engine.should_stop_entries() is False

    def test_config_no_new_entries_must_be_gte_flatten(self):
        """no_new_entries_before_close_minutes < flatten raises ValueError."""
        with pytest.raises(ValueError, match="no_new_entries_before_close_minutes"):
            TradingHoursConfig(
                mode="us_market",
                no_new_entries_before_close_minutes=3,
                flatten_before_close_minutes=5,
            )

    def test_config_equal_values_accepted(self):
        """no_new_entries == flatten is valid."""
        cfg = TradingHoursConfig(
            mode="us_market",
            no_new_entries_before_close_minutes=5,
            flatten_before_close_minutes=5,
        )
        assert cfg.no_new_entries_before_close_minutes == 5

    def test_new_bar_detection(self):
        from datetime import datetime, UTC
        engine = _make_engine()
        t1 = datetime(2026, 2, 14, 15, 0, 0, tzinfo=UTC)
        t2 = datetime(2026, 2, 14, 15, 5, 0, tzinfo=UTC)

        assert engine.is_new_bar(t1) is True  # First bar
        assert engine.is_new_bar(t1) is False  # Same bar
        assert engine.is_new_bar(t2) is True  # New bar


class TestAIAdvisorParsing:
    """Test the AI response parsing logic."""

    def test_parse_valid_json(self):
        from src.strategy.ai_advisor import AIAdvisor

        # We just test _parse_response directly
        advisor = AIAdvisor.__new__(AIAdvisor)
        rec = advisor._parse_response(
            '{"action": "buy", "confidence": 0.8, "reasoning": "Strong trend"}'
        )
        assert rec.action == "buy"
        assert rec.confidence == 0.8
        assert rec.reasoning == "Strong trend"

    def test_parse_markdown_wrapped(self):
        from src.strategy.ai_advisor import AIAdvisor

        advisor = AIAdvisor.__new__(AIAdvisor)
        rec = advisor._parse_response(
            '```json\n{"action": "sell", "confidence": 0.6, "reasoning": "Bearish"}\n```'
        )
        assert rec.action == "sell"

    def test_parse_invalid_json(self):
        from src.strategy.ai_advisor import AIAdvisor

        advisor = AIAdvisor.__new__(AIAdvisor)
        rec = advisor._parse_response("This is not JSON")
        assert rec.action == "hold"
        assert rec.confidence == 0.0


class TestAIAdvisorPromptRendering:
    """Test that _build_market_summary includes all data sections."""

    def test_prompt_includes_indicator_snapshot(self):
        from src.strategy.ai_advisor import AIAdvisor
        from src.data.models import MarketContext

        advisor = AIAdvisor.__new__(AIAdvisor)
        ctx = MarketContext(
            symbol="ESH6",
            current_price=5100.0,
            bid=5099.75,
            ask=5100.25,
            indicators={
                "emas": {9: np.array([5095.0, 5098.0, 5100.0])},
                "smas": {50: np.array([5080.0, 5082.0, 5085.0])},
                "rsi": np.array([55.0, 58.0, 62.0]),
                "stoch_rsi_k": np.array([40.0, 45.0, 50.0]),
                "stoch_rsi_d": np.array([38.0, 42.0, 47.0]),
                "vwap": np.array([5095.0, 5097.0, 5098.5]),
                "ha_colors": np.array([1, 1, 1, -1, 1]),
                "volume_profile": [
                    {"price_low": 5090.0, "price_high": 5095.0,
                     "price_mid": 5092.5, "volume": 5000.0, "pct": 40.0},
                    {"price_low": 5095.0, "price_high": 5100.0,
                     "price_mid": 5097.5, "volume": 3000.0, "pct": 24.0},
                ],
            },
            current_position=0,
            unrealized_pnl=0.0,
            daily_pnl=0.0,
            trades_today=0,
        )
        prompt = advisor._build_market_summary(ctx)

        # Check indicator snapshot section
        assert "CURRENT INDICATOR VALUES" in prompt
        assert "5min (Primary)" in prompt
        assert "EMA9=5100.00" in prompt
        assert "SMA50=5085.00" in prompt
        assert "RSI: 62.0" in prompt
        assert "StochRSI:" in prompt
        assert "VWAP: 5098.50" in prompt
        assert "Heikin-Ashi" in prompt

        # Check volume profile section
        assert "Volume Profile" in prompt
        assert "POC" in prompt
        assert "5092.50" in prompt

    def test_prompt_includes_ohlcv_bars(self):
        from src.strategy.ai_advisor import AIAdvisor
        from src.data.models import MarketContext

        advisor = AIAdvisor.__new__(AIAdvisor)
        ctx = MarketContext(
            symbol="ESH6",
            current_price=5100.0,
            bid=5099.75,
            ask=5100.25,
            indicators={},
            current_position=0,
            unrealized_pnl=0.0,
            daily_pnl=0.0,
            trades_today=0,
            ohlcv_bars={
                "5min": [
                    {"ts": "2026-02-14T15:00", "o": 5100.0, "h": 5102.0,
                     "l": 5099.0, "c": 5101.0, "v": 1500.0,
                     "ema20": 5098.5, "rsi": 55.0, "ha": "G"},
                    {"ts": "2026-02-14T15:05", "o": 5101.0, "h": 5103.0,
                     "l": 5100.0, "c": 5102.0, "v": 1200.0,
                     "ema20": 5099.0, "rsi": 58.0, "ha": "G"},
                ],
            },
        )
        prompt = advisor._build_market_summary(ctx)

        assert "OHLCV BARS WITH INDICATORS" in prompt
        assert "5min" in prompt
        assert "2026-02-14T15:00" in prompt
        assert "5100.00" in prompt
        # Check indicator columns appear
        assert "ema20" in prompt
        assert "rsi" in prompt
        assert "ha" in prompt

    def test_prompt_includes_higher_tf(self):
        from src.strategy.ai_advisor import AIAdvisor
        from src.data.models import MarketContext

        advisor = AIAdvisor.__new__(AIAdvisor)
        ctx = MarketContext(
            symbol="ESH6",
            current_price=5100.0,
            bid=5099.75,
            ask=5100.25,
            indicators={},
            current_position=0,
            unrealized_pnl=0.0,
            daily_pnl=0.0,
            trades_today=0,
            mtf_indicators={
                "1h": {
                    "emas": {9: np.array([5090.0]), 21: np.array([5070.0])},
                    "smas": {50: np.array([5050.0])},
                    "rsi": np.array([65.0]),
                    "vwap": np.array([5080.0]),
                    "stoch_rsi_k": np.array([60.0]),
                    "stoch_rsi_d": np.array([55.0]),
                    "ha_colors": np.array([1, 1, 1, 1, 1]),
                },
            },
        )
        prompt = advisor._build_market_summary(ctx)

        assert "--- 1h ---" in prompt
        assert "EMA9=5090.00" in prompt
        assert "RSI: 65.0" in prompt
        assert "VWAP: 5080.00" in prompt


class TestClosePositionSignal:
    """Tests for close_position action flow through the strategy engine."""

    def test_close_position_with_open_position(self):
        """AI says close_position + has_position → FinalSignal.action == close_position."""
        engine = _make_engine()
        tech = TechnicalSignal(direction="hold", strength=0.0)
        ai = TradeRecommendation(
            action="close_position",
            confidence=0.85,
            reasoning="Trend reversed on 1h TF",
        )
        result = engine.combine_signals(tech, ai, has_position=True)
        assert result.action == "close_position"
        assert result.confidence == 0.85
        assert "closing position" in result.reasoning.lower()

    def test_close_position_ignored_when_flat(self):
        """AI says close_position + no position → hold."""
        engine = _make_engine()
        tech = TechnicalSignal(direction="hold", strength=0.0)
        ai = TradeRecommendation(
            action="close_position",
            confidence=0.9,
            reasoning="Should close",
        )
        result = engine.combine_signals(tech, ai, has_position=False)
        assert result.action == "hold"

    def test_ai_price_fields_propagate(self):
        """Tech buy + AI buy with prices → FinalSignal carries entry/target/stop."""
        engine = _make_engine()
        tech = TechnicalSignal(direction="buy", strength=0.7)
        ai = TradeRecommendation(
            action="buy",
            confidence=0.8,
            reasoning="Buy at support",
            entry_price=5095.0,
            target_price=5110.0,
            stop_price=5088.0,
        )
        result = engine.combine_signals(tech, ai)
        assert result.action == "buy"
        assert result.entry_price == 5095.0
        assert result.target_price == 5110.0
        assert result.stop_price == 5088.0

    def test_ai_only_mode_buy(self):
        """In ai_only_mode, AI decision bypasses technical gate."""
        sym = SymbolConfig(name="ESH6", product_name="ES")
        strat = StrategyConfig(
            ai_confirmation_required=True,
            ai_only_mode=True,
            min_signal_strength=0.6,
        )
        hours = TradingHoursConfig(mode="24h")
        indicators = IndicatorEngine(strat)
        engine = StrategyEngine(
            symbol_config=sym,
            strategy_config=strat,
            trading_hours_config=hours,
            indicator_engine=indicators,
            ai_advisor=None,  # type: ignore
        )

        tech = TechnicalSignal(direction="hold", strength=0.0)
        ai = TradeRecommendation(
            action="buy",
            confidence=0.8,
            reasoning="AI-only buy",
            entry_price=5100.0,
            target_price=5115.0,
            stop_price=5090.0,
        )
        result = engine.combine_signals(tech, ai, has_position=False)
        assert result.action == "buy"
        assert "AI-only" in result.reasoning
        assert result.entry_price == 5100.0

    def test_ai_only_mode_hold(self):
        """In ai_only_mode, AI hold → FinalSignal hold."""
        sym = SymbolConfig(name="ESH6", product_name="ES")
        strat = StrategyConfig(ai_only_mode=True)
        hours = TradingHoursConfig(mode="24h")
        indicators = IndicatorEngine(strat)
        engine = StrategyEngine(
            symbol_config=sym,
            strategy_config=strat,
            trading_hours_config=hours,
            indicator_engine=indicators,
            ai_advisor=None,  # type: ignore
        )

        tech = TechnicalSignal(direction="buy", strength=0.8)
        ai = TradeRecommendation(
            action="hold",
            confidence=0.5,
            reasoning="AI says wait",
        )
        result = engine.combine_signals(tech, ai, has_position=False)
        assert result.action == "hold"

    def test_prompt_includes_position_entry_price(self):
        """Verify prompt shows 'LONG 2 contracts @ 5100.00' when position exists."""
        from src.strategy.ai_advisor import AIAdvisor
        from src.data.models import MarketContext

        advisor = AIAdvisor.__new__(AIAdvisor)
        ctx = MarketContext(
            symbol="ESH6",
            current_price=5107.50,
            bid=5107.25,
            ask=5107.75,
            indicators={},
            current_position=2,
            unrealized_pnl=375.0,
            entry_price=5100.0,
            position_direction="long",
            daily_pnl=500.0,
            trades_today=3,
        )
        prompt = advisor._build_market_summary(ctx)

        assert "LONG 2 contracts @ 5100.00" in prompt
        assert "375.00" in prompt  # unrealized P&L
        assert "7.50 points" in prompt  # 5107.50 - 5100.00

    def test_prompt_shows_short_position(self):
        """Verify prompt renders SHORT correctly with points P&L."""
        from src.strategy.ai_advisor import AIAdvisor
        from src.data.models import MarketContext

        advisor = AIAdvisor.__new__(AIAdvisor)
        ctx = MarketContext(
            symbol="ESH6",
            current_price=5090.0,
            bid=5089.75,
            ask=5090.25,
            indicators={},
            current_position=-1,
            unrealized_pnl=500.0,
            entry_price=5100.0,
            position_direction="short",
            daily_pnl=500.0,
            trades_today=1,
        )
        prompt = advisor._build_market_summary(ctx)

        assert "SHORT 1 contracts @ 5100.00" in prompt
        assert "500.00" in prompt
        assert "10.00 points" in prompt  # 5100 - 5090

    def test_parse_close_position(self):
        """Verify _parse_response handles close_position action."""
        from src.strategy.ai_advisor import AIAdvisor

        advisor = AIAdvisor.__new__(AIAdvisor)
        rec = advisor._parse_response(
            '{"action": "close_position", "confidence": 0.9, '
            '"reasoning": "Trend reversed", "entry_price": null, '
            '"target_price": null, "stop_price": null}'
        )
        assert rec.action == "close_position"
        assert rec.confidence == 0.9
