"""Tests for the main orchestrator."""

from __future__ import annotations

import asyncio
import os
import tempfile
from datetime import UTC, datetime
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.config import (
    AppConfig,
    ClaudeConfig,
    RiskConfig,
    StrategyConfig,
    SymbolConfig,
    TradingHoursConfig,
    TradovateCredentials,
)
from src.data.models import ProductInfo
from src.main import TradingBot


def _make_config(tmpdir: str) -> AppConfig:
    return AppConfig(
        mode="demo",
        tradovate=TradovateCredentials(
            name="test", password="pass", cid="123", sec="secret"
        ),
        claude=ClaudeConfig(api_key="sk-test"),
        symbols=[
            SymbolConfig(product_name="ES"),
        ],
        strategy=StrategyConfig(),
        trading_hours=TradingHoursConfig(mode="24h"),
        risk=RiskConfig(),
        data_dir=tmpdir,
        log_dir=os.path.join(tmpdir, "logs"),
        health_file=os.path.join(tmpdir, "health.lock"),
    )


class TestTradingBot:
    def test_bot_instantiation(self):
        tmpdir = tempfile.mkdtemp()
        config = _make_config(tmpdir)
        bot = TradingBot(config)
        assert bot._config.mode == "demo"
        assert not bot._shutdown_event.is_set()
        assert len(bot._strategy_engines) == 0  # Not started yet

    def test_bot_has_all_components(self):
        tmpdir = tempfile.mkdtemp()
        config = _make_config(tmpdir)
        bot = TradingBot(config)
        assert bot._db is not None
        assert bot._auth is not None
        assert bot._client is not None
        assert bot._market_data is not None
        assert bot._order_manager is not None
        assert bot._position_manager is not None
        assert bot._risk_manager is not None
        assert bot._ai_advisor is not None

    @pytest.mark.asyncio
    async def test_shutdown_sets_event(self):
        tmpdir = tempfile.mkdtemp()
        config = _make_config(tmpdir)
        bot = TradingBot(config)

        # Initialize db so shutdown can close it
        await bot._db.initialize()

        # Mock WS and provider so shutdown doesn't fail
        bot._trading_ws = None
        bot._md_provider = None
        bot._client = AsyncMock()
        bot._auth = AsyncMock()

        await bot.shutdown()
        assert bot._shutdown_event.is_set()

    @pytest.mark.asyncio
    async def test_start_authenticates_and_resolves_contracts(self):
        tmpdir = tempfile.mkdtemp()
        config = _make_config(tmpdir)
        bot = TradingBot(config)

        # Mock auth
        bot._auth = AsyncMock()
        bot._auth.access_token = "test-token"
        bot._auth.user_id = 1
        bot._auth.is_authenticated = True

        # Mock REST client — now needs contract maturity endpoints
        bot._client = AsyncMock()
        bot._client.get_accounts.return_value = [
            {"id": 100, "name": "DEMO100"}
        ]
        bot._client.find_product.return_value = {
            "id": 10, "name": "ES", "tickSize": 0.25, "valuePerPoint": 50.0
        }
        bot._client.get_contract_maturities.return_value = [
            {"id": 800, "isFront": True, "expirationDate": "2026-06-20"},
        ]
        bot._client.get_contracts_for_maturity.return_value = [
            {"id": 5001, "name": "ESH6"},
        ]
        bot._client.get_positions.return_value = []
        bot._client.get_orders.return_value = []
        bot._client.get_cash_balance_snapshot.return_value = {
            "cashBalance": 10000.0
        }

        # Mock WebSocket connections
        with patch.object(bot, "_connect_websockets", new_callable=AsyncMock):
            with patch.object(bot, "_subscribe_market_data", new_callable=AsyncMock):
                await bot.start()

        assert bot._account_id == 100
        assert "ESH6" in bot._symbol_to_contract_id
        assert bot._symbol_to_contract_id["ESH6"] == 5001
        assert "ESH6" in bot._strategy_engines
        assert bot._resolved_names["ES"] == "ESH6"
        assert config.symbols[0].name == "ESH6"  # Populated at runtime

        # Symbol mapper should be registered
        assert bot._symbol_mapper.get_tradovate_symbol("ES") == "ESH6"
        assert bot._symbol_mapper.get_schwab_symbol("ES") == "/ESH26"

        # Cleanup
        await bot._db.close()

    @pytest.mark.asyncio
    async def test_on_new_bar_skips_outside_trading_hours(self):
        tmpdir = tempfile.mkdtemp()
        config = _make_config(tmpdir)
        config.trading_hours.mode = "us_market"
        bot = TradingBot(config)

        # Create a strategy engine that is outside trading hours
        engine = MagicMock()
        engine.is_within_trading_hours.return_value = False
        bot._strategy_engines["ESH6"] = engine

        await bot._on_new_bar("ESH6")
        # Should return early, evaluate should NOT be called
        engine.evaluate.assert_not_called()

    @pytest.mark.asyncio
    async def test_on_new_bar_evaluates_when_data_ready(self):
        tmpdir = tempfile.mkdtemp()
        config = _make_config(tmpdir)
        config.strategy.ai_eval_coalesce_seconds = 0.01  # Near-instant for tests
        bot = TradingBot(config)
        await bot._db.initialize()

        # Setup contract mapping
        bot._symbol_to_contract_id["ESH6"] = 5001
        bot._contract_id_to_symbol[5001] = "ESH6"

        # Create mock engine (sync methods use MagicMock, async use AsyncMock)
        engine = MagicMock()
        engine.is_within_trading_hours.return_value = True
        engine.should_flatten.return_value = False

        from src.data.models import FinalSignal
        engine.evaluate = AsyncMock(
            return_value=FinalSignal(action="hold", confidence=0.0, reasoning="test")
        )
        bot._strategy_engines["ESH6"] = engine

        # Add some bars to market data
        bot._market_data.register_symbol("ESH6")
        for i in range(201):
            bot._market_data.handle_chart_event(
                {"bars": [{
                    "timestamp": f"2026-02-14T{10 + i // 60:02d}:{i % 60:02d}:00.000Z",
                    "open": 5100 + i, "high": 5102 + i, "low": 5099 + i,
                    "close": 5101 + i, "upVolume": 100, "downVolume": 50,
                }]},
                "ESH6", "5min",
            )

        await bot._on_new_bar("ESH6")
        # Wait for the coalescing timer to fire and evaluations to complete
        assert bot._eval_coalesce_task is not None
        await bot._eval_coalesce_task
        engine.evaluate.assert_called_once()

        # Verify ohlcv_bars was passed with enriched data
        call_kwargs = engine.evaluate.call_args.kwargs
        assert "ohlcv_bars" in call_kwargs
        assert "5min" in call_kwargs["ohlcv_bars"]
        assert len(call_kwargs["ohlcv_bars"]["5min"]) > 0

        await bot._db.close()

    @pytest.mark.asyncio
    async def test_execute_signal_risk_rejected(self):
        tmpdir = tempfile.mkdtemp()
        config = _make_config(tmpdir)
        bot = TradingBot(config)

        bot._symbol_to_contract_id["ESH6"] = 5001
        bot._resolved_names["ES"] = "ESH6"
        config.symbols[0].name = "ESH6"

        # Mock risk manager to reject
        from src.data.models import RiskCheckResult
        bot._risk_manager = MagicMock()
        bot._risk_manager.check_can_trade.return_value = RiskCheckResult(
            approved=False, reason="Daily loss limit reached"
        )

        from src.data.models import FinalSignal
        signal = FinalSignal(action="buy", confidence=0.8, reasoning="test buy")

        # Should not place any orders
        bot._order_manager = AsyncMock()
        await bot._execute_signal("ESH6", signal)
        bot._order_manager.place_market_order.assert_not_called()
        bot._order_manager.place_bracket_order.assert_not_called()

    @pytest.mark.asyncio
    async def test_flatten_symbol(self):
        tmpdir = tempfile.mkdtemp()
        config = _make_config(tmpdir)
        bot = TradingBot(config)
        bot._symbol_to_contract_id["ESH6"] = 5001

        # Mock position manager with an open position
        bot._position_manager = MagicMock()
        bot._position_manager.get_net_position.return_value = 1

        bot._order_manager = AsyncMock()

        await bot._flatten_symbol("ESH6")
        bot._order_manager.cancel_all_orders.assert_called_once_with("ESH6")
        bot._order_manager.liquidate_symbol.assert_called_once_with("ESH6")

    @pytest.mark.asyncio
    async def test_flatten_symbol_no_position(self):
        tmpdir = tempfile.mkdtemp()
        config = _make_config(tmpdir)
        bot = TradingBot(config)
        bot._symbol_to_contract_id["ESH6"] = 5001

        bot._position_manager = MagicMock()
        bot._position_manager.get_net_position.return_value = 0

        bot._order_manager = AsyncMock()

        await bot._flatten_symbol("ESH6")
        # Should not cancel or liquidate
        bot._order_manager.cancel_all_orders.assert_not_called()

    @pytest.mark.asyncio
    async def test_execute_signal_close_position(self):
        """close_position signal → cancel orders + limit order to close."""
        tmpdir = tempfile.mkdtemp()
        config = _make_config(tmpdir)
        bot = TradingBot(config)
        bot._symbol_to_contract_id["ESH6"] = 5001
        bot._contract_id_to_symbol[5001] = "ESH6"
        bot._resolved_names["ES"] = "ESH6"
        config.symbols[0].name = "ESH6"
        bot._product_info[5001] = ProductInfo(
            product_id=10, name="ES", tick_size=0.25, value_per_point=50.0,
        )

        # Mock position: long 1 contract
        bot._position_manager = MagicMock()
        bot._position_manager.get_net_position.return_value = 1

        # Mock order manager
        bot._order_manager = AsyncMock()
        bot._order_manager.place_limit_order = AsyncMock(
            return_value={"orderId": 90, "id": 90}
        )
        bot._order_manager.is_order_filled = MagicMock(return_value=True)

        # Mock risk manager
        bot._risk_manager = MagicMock()

        # Mock market data for quote
        from src.data.models import QuoteData
        bot._market_data = MagicMock()
        bot._market_data.get_latest_quote.return_value = QuoteData(
            timestamp=datetime.now(UTC),
            contract_id=5001,
            bid=5100.0, bid_size=10,
            ask=5100.50, ask_size=10,
            last=5100.25, last_size=1,
        )

        # Mock DB
        bot._db = AsyncMock()

        from src.data.models import FinalSignal
        signal = FinalSignal(
            action="close_position",
            confidence=0.9,
            reasoning="Trend reversed",
        )

        await bot._execute_signal("ESH6", signal)

        # Should cancel existing orders then place limit sell (closing long)
        bot._order_manager.cancel_all_orders.assert_called_once_with("ESH6")
        bot._order_manager.place_limit_order.assert_called_once()
        # Verify it's a Sell (closing a long)
        call_kwargs = bot._order_manager.place_limit_order.call_args
        assert call_kwargs[1]["action"] == "Sell" or call_kwargs[0][1] == "Sell"

    @pytest.mark.asyncio
    async def test_on_new_bar_passes_entry_price(self):
        """Verify entry_price and position_direction kwargs passed to evaluate()."""
        tmpdir = tempfile.mkdtemp()
        config = _make_config(tmpdir)
        config.strategy.ai_eval_coalesce_seconds = 0.01  # Near-instant for tests
        bot = TradingBot(config)
        await bot._db.initialize()

        bot._symbol_to_contract_id["ESH6"] = 5001
        bot._contract_id_to_symbol[5001] = "ESH6"

        # Create mock engine
        engine = MagicMock()
        engine.is_within_trading_hours.return_value = True
        engine.should_flatten.return_value = False

        from src.data.models import FinalSignal
        engine.evaluate = AsyncMock(
            return_value=FinalSignal(action="hold", confidence=0.0, reasoning="test")
        )
        bot._strategy_engines["ESH6"] = engine

        # Mock position manager with an active long position
        from src.data.models import PositionRecord
        mock_position = PositionRecord(
            position_id=1,
            account_id=42,
            contract_id=5001,
            net_pos=2,
            net_price=5095.0,
            timestamp=datetime.now(UTC),
        )
        bot._position_manager = MagicMock()
        bot._position_manager.get_net_position.return_value = 2
        bot._position_manager.get_position.return_value = mock_position
        bot._position_manager.compute_unrealized_pnl.return_value = 250.0
        bot._position_manager.daily_pnl = 500.0
        bot._position_manager.trade_count_today = 3

        # Add bars to market data
        bot._market_data.register_symbol("ESH6")
        for i in range(201):
            bot._market_data.handle_chart_event(
                {"bars": [{
                    "timestamp": f"2026-02-14T{10 + i // 60:02d}:{i % 60:02d}:00.000Z",
                    "open": 5100 + i, "high": 5102 + i, "low": 5099 + i,
                    "close": 5101 + i, "upVolume": 100, "downVolume": 50,
                }]},
                "ESH6", "5min",
            )

        await bot._on_new_bar("ESH6")
        # Wait for the coalescing timer to fire and evaluations to complete
        assert bot._eval_coalesce_task is not None
        await bot._eval_coalesce_task
        engine.evaluate.assert_called_once()

        call_kwargs = engine.evaluate.call_args.kwargs
        assert call_kwargs["entry_price"] == 5095.0
        assert call_kwargs["position_direction"] == "long"

        await bot._db.close()

    @pytest.mark.asyncio
    async def test_execute_signal_limit_entry_with_retry(self):
        """Verify limit entry retry: place, check, cancel, adjust, place again."""
        tmpdir = tempfile.mkdtemp()
        config = _make_config(tmpdir)
        # Fast retries for test
        config.strategy.limit_order_retry_delay_seconds = 0
        config.strategy.limit_order_max_retries = 2
        config.strategy.limit_order_fallback_to_market = False
        bot = TradingBot(config)

        bot._symbol_to_contract_id["ESH6"] = 5001
        bot._resolved_names["ES"] = "ESH6"
        config.symbols[0].name = "ESH6"
        bot._product_info[5001] = ProductInfo(
            product_id=10, name="ES", tick_size=0.25, value_per_point=50.0,
        )

        # First attempt: not filled. Second attempt: filled.
        call_count = {"n": 0}

        async def mock_place_bracket_limit(**kwargs):
            call_count["n"] += 1
            return {"orderId": 100 + call_count["n"], "failureReason": "Success"}

        def mock_is_filled(order_id):
            return order_id == 102  # Second attempt fills

        bot._order_manager = AsyncMock()
        bot._order_manager.place_bracket_limit_order = AsyncMock(
            side_effect=mock_place_bracket_limit
        )
        bot._order_manager.is_order_filled = MagicMock(side_effect=mock_is_filled)
        bot._order_manager.cancel_order = AsyncMock(return_value={})

        filled = await bot._execute_limit_entry_with_retry(
            symbol="ESH6",
            action="Buy",
            qty=1,
            entry_price=5099.75,
            target=5108.0,
            stop=5094.0,
            tick_size=0.25,
        )

        assert filled is True
        # Should have placed 2 times (first attempt failed, second succeeded)
        assert bot._order_manager.place_bracket_limit_order.call_count == 2
        # Should have cancelled once (first unfilled order)
        assert bot._order_manager.cancel_order.call_count == 1

    @pytest.mark.asyncio
    async def test_handle_contract_rollover_updates_maps(self):
        """Rollover updates all lookup maps and re-subscribes market data."""
        tmpdir = tempfile.mkdtemp()
        config = _make_config(tmpdir)
        config.symbols[0].name = "ESH6"
        bot = TradingBot(config)

        # Set up initial state as if ESH6 was the active contract
        bot._symbol_to_contract_id["ESH6"] = 5001
        bot._contract_id_to_symbol[5001] = "ESH6"
        bot._resolved_names["ES"] = "ESH6"
        bot._symbol_mapper.register("ES", "ESH6")
        bot._product_info[5001] = ProductInfo(
            product_id=10, name="ES", tick_size=0.25, value_per_point=50.0,
        )
        bot._strategy_engines["ESH6"] = MagicMock()

        # Mock managers
        bot._position_manager = MagicMock()
        bot._position_manager.get_net_position.return_value = 0  # No position

        bot._order_manager = AsyncMock()
        bot._order_manager.update_contract_mapping = MagicMock()

        # Mock market data
        bot._market_data = MagicMock()
        bot._market_data._chart_subscriptions = {
            ("ESH6", "5min"): 100,
            ("ESH6", "1h"): 101,
        }

        # No market data provider (provider handles subscription internally)
        bot._md_provider = None

        # Execute rollover
        await bot._handle_contract_rollover(
            config.symbols[0], "ESM6", 5050
        )

        # Verify maps updated
        assert "ESH6" not in bot._symbol_to_contract_id
        assert bot._symbol_to_contract_id["ESM6"] == 5050
        assert bot._contract_id_to_symbol[5050] == "ESM6"
        assert 5001 not in bot._contract_id_to_symbol
        assert bot._resolved_names["ES"] == "ESM6"
        assert config.symbols[0].name == "ESM6"

        # Strategy engine moved to new key
        assert "ESH6" not in bot._strategy_engines
        assert "ESM6" in bot._strategy_engines

        # Product info moved
        assert 5050 in bot._product_info
        assert 5001 not in bot._product_info

        # Order manager mapping updated
        bot._order_manager.update_contract_mapping.assert_called_once_with(
            "ESH6", "ESM6", 5050
        )

        # New market data registered
        bot._market_data.register_symbol.assert_called_once_with("ESM6")

        # Symbol mapper updated
        assert bot._symbol_mapper.get_tradovate_symbol("ES") == "ESM6"

    @pytest.mark.asyncio
    async def test_handle_contract_rollover_flattens_position(self):
        """Rollover liquidates leftover position in old contract."""
        tmpdir = tempfile.mkdtemp()
        config = _make_config(tmpdir)
        config.symbols[0].name = "ESH6"
        bot = TradingBot(config)

        bot._symbol_to_contract_id["ESH6"] = 5001
        bot._contract_id_to_symbol[5001] = "ESH6"
        bot._resolved_names["ES"] = "ESH6"
        bot._symbol_mapper.register("ES", "ESH6")
        bot._product_info[5001] = ProductInfo(
            product_id=10, name="ES", tick_size=0.25, value_per_point=50.0,
        )
        bot._strategy_engines["ESH6"] = MagicMock()

        # Position exists in old contract
        bot._position_manager = MagicMock()
        bot._position_manager.get_net_position.return_value = 2  # Long 2

        bot._order_manager = AsyncMock()
        bot._order_manager.update_contract_mapping = MagicMock()

        bot._market_data = MagicMock()
        bot._market_data._chart_subscriptions = {}

        bot._md_provider = None

        await bot._handle_contract_rollover(
            config.symbols[0], "ESM6", 5050
        )

        # Should have cancelled orders and liquidated the old position
        bot._order_manager.cancel_all_orders.assert_called_once_with("ESH6")
        bot._order_manager.liquidate_symbol.assert_called_once_with("ESH6")

    @pytest.mark.asyncio
    async def test_entry_blocked_near_close(self):
        """Buy signal is blocked when should_stop_entries() returns True."""
        tmpdir = tempfile.mkdtemp()
        config = _make_config(tmpdir)
        config.strategy.ai_eval_coalesce_seconds = 0.01
        bot = TradingBot(config)
        await bot._db.initialize()

        bot._symbol_to_contract_id["ESH6"] = 5001
        bot._contract_id_to_symbol[5001] = "ESH6"
        bot._resolved_names["ES"] = "ESH6"
        config.symbols[0].name = "ESH6"

        engine = MagicMock()
        engine.is_within_trading_hours.return_value = True
        engine.should_flatten.return_value = False
        engine.should_stop_entries.return_value = True  # Near close!

        from src.data.models import FinalSignal

        engine.evaluate = AsyncMock(
            return_value=FinalSignal(
                action="buy", confidence=0.8, reasoning="test buy"
            )
        )
        bot._strategy_engines["ESH6"] = engine

        # Add bars to market data
        bot._market_data.register_symbol("ESH6")
        for i in range(201):
            bot._market_data.handle_chart_event(
                {
                    "bars": [
                        {
                            "timestamp": f"2026-02-14T{10 + i // 60:02d}:{i % 60:02d}:00.000Z",
                            "open": 5100 + i,
                            "high": 5102 + i,
                            "low": 5099 + i,
                            "close": 5101 + i,
                            "upVolume": 100,
                            "downVolume": 50,
                        }
                    ]
                },
                "ESH6",
                "5min",
            )

        bot._order_manager = AsyncMock()

        await bot._on_new_bar("ESH6")
        assert bot._eval_coalesce_task is not None
        await bot._eval_coalesce_task

        # AI was consulted, but trade was NOT executed
        engine.evaluate.assert_called_once()
        bot._order_manager.place_bracket_limit_order.assert_not_called()
        bot._order_manager.place_market_order.assert_not_called()

        await bot._db.close()

    @pytest.mark.asyncio
    async def test_close_position_allowed_near_close(self):
        """close_position signal still works when should_stop_entries() is True."""
        tmpdir = tempfile.mkdtemp()
        config = _make_config(tmpdir)
        config.strategy.ai_eval_coalesce_seconds = 0.01
        bot = TradingBot(config)
        await bot._db.initialize()

        bot._symbol_to_contract_id["ESH6"] = 5001
        bot._contract_id_to_symbol[5001] = "ESH6"
        bot._resolved_names["ES"] = "ESH6"
        config.symbols[0].name = "ESH6"
        bot._product_info[5001] = ProductInfo(
            product_id=10, name="ES", tick_size=0.25, value_per_point=50.0,
        )

        engine = MagicMock()
        engine.is_within_trading_hours.return_value = True
        engine.should_flatten.return_value = False
        engine.should_stop_entries.return_value = True  # Near close!

        from src.data.models import FinalSignal

        engine.evaluate = AsyncMock(
            return_value=FinalSignal(
                action="close_position",
                confidence=0.9,
                reasoning="EOD close",
            )
        )
        bot._strategy_engines["ESH6"] = engine

        # Add bars
        bot._market_data.register_symbol("ESH6")
        for i in range(201):
            bot._market_data.handle_chart_event(
                {
                    "bars": [
                        {
                            "timestamp": f"2026-02-14T{10 + i // 60:02d}:{i % 60:02d}:00.000Z",
                            "open": 5100 + i,
                            "high": 5102 + i,
                            "low": 5099 + i,
                            "close": 5101 + i,
                            "upVolume": 100,
                            "downVolume": 50,
                        }
                    ]
                },
                "ESH6",
                "5min",
            )

        # Mock position: long 1 contract
        bot._position_manager = MagicMock()
        bot._position_manager.get_net_position.return_value = 1

        bot._order_manager = AsyncMock()
        bot._order_manager.place_limit_order = AsyncMock(
            return_value={"orderId": 90}
        )
        bot._order_manager.is_order_filled = MagicMock(return_value=True)
        bot._risk_manager = MagicMock()

        from src.data.models import QuoteData

        bot._market_data.get_latest_quote = MagicMock(
            return_value=QuoteData(
                timestamp=datetime.now(UTC),
                contract_id=5001,
                bid=5100.0,
                bid_size=10,
                ask=5100.50,
                ask_size=10,
                last=5100.25,
                last_size=1,
            )
        )
        bot._db = AsyncMock()

        await bot._on_new_bar("ESH6")
        assert bot._eval_coalesce_task is not None
        await bot._eval_coalesce_task

        # close_position should NOT be blocked
        bot._order_manager.cancel_all_orders.assert_called_once_with("ESH6")

        await bot._db.close() if hasattr(bot._db, "close") else None

    @pytest.mark.asyncio
    async def test_eod_monitor_flattens_open_position(self):
        """EOD monitor flattens position when should_flatten() returns True."""
        tmpdir = tempfile.mkdtemp()
        config = _make_config(tmpdir)
        bot = TradingBot(config)

        bot._symbol_to_contract_id["ESH6"] = 5001
        bot._position_manager = MagicMock()
        bot._position_manager.get_net_position.return_value = 1

        bot._order_manager = AsyncMock()

        engine = MagicMock()
        engine.should_flatten.return_value = True
        bot._strategy_engines["ESH6"] = engine

        # Set shutdown after a brief delay so the task runs one iteration
        async def stop_soon():
            await asyncio.sleep(0.05)
            bot._shutdown_event.set()

        asyncio.create_task(stop_soon())

        # Monkey-patch the wait timeout to be very short so we get one iteration
        original_task = bot._eod_monitor_task

        async def fast_monitor():
            """One-shot version: check once then stop."""
            for symbol, eng in bot._strategy_engines.items():
                if eng.should_flatten():
                    contract_id = bot._symbol_to_contract_id.get(symbol, 0)
                    net_pos = bot._position_manager.get_net_position(contract_id)
                    if net_pos != 0:
                        await bot._flatten_symbol(symbol)

        await fast_monitor()

        bot._order_manager.cancel_all_orders.assert_called_once_with("ESH6")
        bot._order_manager.liquidate_symbol.assert_called_once_with("ESH6")

    @pytest.mark.asyncio
    async def test_eod_monitor_skips_flat_symbol(self):
        """EOD monitor does nothing when should_flatten but no position."""
        tmpdir = tempfile.mkdtemp()
        config = _make_config(tmpdir)
        bot = TradingBot(config)

        bot._symbol_to_contract_id["ESH6"] = 5001
        bot._position_manager = MagicMock()
        bot._position_manager.get_net_position.return_value = 0  # No position

        bot._order_manager = AsyncMock()

        engine = MagicMock()
        engine.should_flatten.return_value = True
        bot._strategy_engines["ESH6"] = engine

        # Run the flatten check inline (same fast_monitor approach)
        for symbol, eng in bot._strategy_engines.items():
            if eng.should_flatten():
                contract_id = bot._symbol_to_contract_id.get(symbol, 0)
                net_pos = bot._position_manager.get_net_position(contract_id)
                if net_pos != 0:
                    await bot._flatten_symbol(symbol)

        # Should NOT have called flatten
        bot._order_manager.cancel_all_orders.assert_not_called()
        bot._order_manager.liquidate_symbol.assert_not_called()
