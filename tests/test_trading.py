"""Tests for the trading layer (order manager, position manager, risk manager)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock, MagicMock

import pytest

from src.config import AppConfig, RiskConfig
from src.data.models import ProductInfo, RiskCheckResult
from src.trading.order_manager import OrderManager
from src.trading.position_manager import PositionManager
from src.trading.risk_manager import RiskManager


def _make_config() -> AppConfig:
    return AppConfig(
        mode="demo",
        tradovate={"name": "test", "password": "test", "cid": "8", "sec": "s"},
        claude={"api_key": "sk-test"},
        symbols=[{"name": "ESH6", "product_name": "ES"}],
    )


# ── OrderManager Tests ──────────────────────────────────────


class TestOrderManager:
    def _make_manager(self) -> OrderManager:
        client = MagicMock()
        config = _make_config()
        db = MagicMock()
        db.insert_order = AsyncMock(return_value=1)
        return OrderManager(client, config, db)

    def test_initialize(self):
        mgr = self._make_manager()
        existing_orders = [
            {"id": 1, "ordStatus": "Working", "contractId": 100, "action": "Buy"},
            {"id": 2, "ordStatus": "Filled", "contractId": 100},  # Already filled
        ]
        mgr.initialize(
            account_id=42,
            account_spec="DEMO123",
            existing_orders=existing_orders,
            symbol_contracts={"ESH6": 100},
        )
        assert len(mgr._open_orders) == 1
        assert 1 in mgr._open_orders

    def test_handle_order_created(self):
        mgr = self._make_manager()
        mgr.initialize(42, "DEMO", [], {"ESH6": 100})

        mgr.handle_order_event({
            "entityType": "order",
            "eventType": "Created",
            "entity": {
                "id": 10,
                "accountId": 42,
                "contractId": 100,
                "action": "Buy",
                "ordStatus": "Working",
                "orderQty": 1,
            },
        })
        assert 10 in mgr._open_orders

    def test_handle_order_filled(self):
        mgr = self._make_manager()
        mgr.initialize(42, "DEMO", [], {"ESH6": 100})
        # First create
        mgr.handle_order_event({
            "entityType": "order",
            "eventType": "Created",
            "entity": {"id": 10, "contractId": 100, "action": "Buy", "ordStatus": "Working", "orderQty": 1},
        })
        # Then fill
        mgr.handle_order_event({
            "entityType": "order",
            "eventType": "Updated",
            "entity": {"id": 10, "ordStatus": "Filled"},
        })
        assert 10 not in mgr._open_orders

    def test_get_open_orders_by_symbol(self):
        mgr = self._make_manager()
        mgr.initialize(42, "DEMO", [], {"ESH6": 100, "NQH6": 200})
        mgr.handle_order_event({
            "entityType": "order",
            "eventType": "Created",
            "entity": {"id": 1, "contractId": 100, "action": "Buy", "ordStatus": "Working", "orderQty": 1},
        })
        mgr.handle_order_event({
            "entityType": "order",
            "eventType": "Created",
            "entity": {"id": 2, "contractId": 200, "action": "Sell", "ordStatus": "Working", "orderQty": 1},
        })
        es_orders = mgr.get_open_orders("ESH6")
        assert len(es_orders) == 1
        assert es_orders[0].contract_id == 100

    @pytest.mark.asyncio
    async def test_place_market_order(self):
        mgr = self._make_manager()
        mgr.initialize(42, "DEMO", [], {"ESH6": 100})
        mgr._client.place_order = AsyncMock(
            return_value={"orderId": 55, "failureReason": "Success"}
        )
        result = await mgr.place_market_order("ESH6", "Buy", 1)
        assert result["orderId"] == 55

    @pytest.mark.asyncio
    async def test_place_bracket_order(self):
        mgr = self._make_manager()
        mgr.initialize(42, "DEMO", [], {"ESH6": 100})
        mgr._client.place_oso = AsyncMock(
            return_value={"orderId": 56, "osoId": 57, "failureReason": "Success"}
        )
        result = await mgr.place_bracket_order(
            "ESH6", "Buy", 1,
            profit_target_price=5102.0,
            stop_loss_price=5097.0,
        )
        assert result["orderId"] == 56


# ── PositionManager Tests ───────────────────────────────────


class TestPositionManager:
    def _make_manager(self) -> PositionManager:
        config = _make_config()
        db = MagicMock()
        db.insert_fill = AsyncMock(return_value=1)
        return PositionManager(config, db)

    def test_initialize_with_positions(self):
        mgr = self._make_manager()
        product_info = {
            100: ProductInfo(product_id=1, name="ES", tick_size=0.25, value_per_point=50.0),
        }
        mgr.initialize(
            positions=[
                {"id": 1, "contractId": 100, "netPos": 2, "netPrice": 5100.0},
                {"id": 2, "contractId": 200, "netPos": 0, "netPrice": 0},  # Flat
            ],
            product_info_map=product_info,
            starting_balance=10000.0,
        )
        assert mgr.get_net_position(100) == 2
        assert mgr.get_net_position(200) == 0
        assert mgr.active_position_count == 1

    def test_update_position(self):
        mgr = self._make_manager()
        mgr.initialize([], {}, 10000.0)
        mgr.update_position({"id": 1, "contractId": 100, "netPos": 1, "netPrice": 5100.0})
        assert mgr.get_net_position(100) == 1

    def test_flatten_position(self):
        mgr = self._make_manager()
        mgr.initialize([], {}, 10000.0)
        mgr.update_position({"id": 1, "contractId": 100, "netPos": 1, "netPrice": 5100.0})
        mgr.update_position({"id": 1, "contractId": 100, "netPos": 0, "netPrice": 0})
        assert mgr.get_net_position(100) == 0
        assert mgr.active_position_count == 0

    def test_compute_unrealized_pnl_long(self):
        mgr = self._make_manager()
        product_info = {
            100: ProductInfo(product_id=1, name="ES", tick_size=0.25, value_per_point=50.0),
        }
        mgr.initialize(
            positions=[{"id": 1, "contractId": 100, "netPos": 1, "netPrice": 5100.0}],
            product_info_map=product_info,
        )
        # Price went up 2 points: 2 * 1 * 50 = $100
        pnl = mgr.compute_unrealized_pnl(100, 5102.0)
        assert pnl == pytest.approx(100.0)

    def test_compute_unrealized_pnl_short(self):
        mgr = self._make_manager()
        product_info = {
            100: ProductInfo(product_id=1, name="ES", tick_size=0.25, value_per_point=50.0),
        }
        mgr.initialize(
            positions=[{"id": 1, "contractId": 100, "netPos": -1, "netPrice": 5100.0}],
            product_info_map=product_info,
        )
        # Price went down 2 points while short: (5098 - 5100) * -1 * 50 = $100
        pnl = mgr.compute_unrealized_pnl(100, 5098.0)
        assert pnl == pytest.approx(100.0)

    def test_daily_reset(self):
        mgr = self._make_manager()
        mgr.initialize([], {})
        mgr._daily_realized_pnl = 500.0
        mgr._daily_trade_count = 10
        mgr._daily_win_count = 7
        mgr._daily_loss_count = 3

        mgr.reset_daily()

        assert mgr.daily_pnl == 0.0
        assert mgr.trade_count_today == 0
        assert mgr.win_count_today == 0
        assert mgr.loss_count_today == 0


# ── RiskManager Tests ───────────────────────────────────────


class TestRiskManager:
    def _make_manager(self, **risk_overrides) -> RiskManager:
        config = _make_config()
        pos_mgr = PositionManager(config, MagicMock())
        pos_mgr.initialize([], {}, 10000.0)
        risk_config = RiskConfig(**{
            "max_daily_loss": 500.0,
            "max_positions": 2,
            "max_orders_per_day": 50,
            "max_consecutive_losses": 5,
            "cooldown_after_max_losses_minutes": 30,
            **risk_overrides,
        })
        return RiskManager(risk_config, pos_mgr)

    def test_approve_normal_trade(self):
        mgr = self._make_manager()
        result = mgr.check_can_trade("ESH6", "Buy", 1)
        assert result.approved is True

    def test_halt_on_daily_loss(self):
        mgr = self._make_manager(max_daily_loss=100.0)
        mgr._positions._daily_realized_pnl = -150.0
        result = mgr.check_can_trade("ESH6", "Buy", 1)
        assert result.approved is False
        assert "Daily loss limit" in result.reason
        assert mgr.is_halted

    def test_max_orders_per_day(self):
        mgr = self._make_manager(max_orders_per_day=3)
        mgr._order_count_today = 3
        result = mgr.check_can_trade("ESH6", "Buy", 1)
        assert result.approved is False
        assert "orders per day" in result.reason

    def test_consecutive_losses_cooldown(self):
        mgr = self._make_manager(max_consecutive_losses=3)
        mgr._consecutive_losses = 3
        result = mgr.check_can_trade("ESH6", "Buy", 1)
        assert result.approved is False
        assert "cooldown" in result.reason
        assert mgr._cooldown_until is not None

    def test_position_size_limit(self):
        mgr = self._make_manager()
        # Simulate existing position of 1
        mgr._positions.update_position(
            {"id": 1, "contractId": 100, "netPos": 1, "netPrice": 5100.0}
        )
        result = mgr.check_can_trade(
            "ESH6", "Buy", 1, contract_id=100, max_position_size=1
        )
        assert result.approved is False
        assert "max position size" in result.reason

    def test_reducing_position_allowed(self):
        mgr = self._make_manager()
        mgr._positions.update_position(
            {"id": 1, "contractId": 100, "netPos": 1, "netPrice": 5100.0}
        )
        # Selling to close is allowed even at max positions
        result = mgr.check_can_trade(
            "ESH6", "Sell", 1, contract_id=100, max_position_size=1
        )
        assert result.approved is True

    def test_record_trade_result_win(self):
        mgr = self._make_manager()
        mgr._consecutive_losses = 3
        mgr.record_trade_result(won=True)
        assert mgr.consecutive_losses == 0

    def test_record_trade_result_loss(self):
        mgr = self._make_manager()
        mgr.record_trade_result(won=False)
        mgr.record_trade_result(won=False)
        assert mgr.consecutive_losses == 2

    def test_daily_reset(self):
        mgr = self._make_manager()
        mgr._order_count_today = 10
        mgr._consecutive_losses = 3
        mgr._is_trading_halted = True
        mgr.reset_daily()
        assert mgr.order_count_today == 0
        assert mgr.consecutive_losses == 0
        assert not mgr.is_halted

    def test_max_positions_blocks_new(self):
        mgr = self._make_manager(max_positions=1)
        mgr._positions.update_position(
            {"id": 1, "contractId": 100, "netPos": 1, "netPrice": 5100.0}
        )
        # Try to open a new position on a different contract
        result = mgr.check_can_trade(
            "NQH6", "Buy", 1, contract_id=200, max_position_size=1
        )
        assert result.approved is False
        assert "concurrent positions" in result.reason

    def test_cooldown_active(self):
        mgr = self._make_manager()
        mgr._cooldown_until = datetime.now(UTC) + timedelta(minutes=10)
        result = mgr.check_can_trade("ESH6", "Buy", 1)
        assert result.approved is False
        assert "Cooling down" in result.reason

    # ── Percentage-based daily loss limit ──

    def test_daily_loss_pct_blocks_trade(self):
        """Blocked when daily loss exceeds percentage threshold."""
        mgr = self._make_manager(max_daily_loss_pct=2.0)
        # Starting balance 10000, daily_pnl = -250 → 2.5% loss >= 2%
        mgr._positions._daily_realized_pnl = -250.0
        result = mgr.check_can_trade("ESH6", "Buy", 1)
        assert result.approved is False
        assert "percentage limit" in result.reason
        assert mgr.is_halted

    def test_daily_loss_pct_allows_when_under(self):
        """Approved when daily loss is under percentage threshold."""
        mgr = self._make_manager(max_daily_loss_pct=2.0)
        # Starting balance 10000, daily_pnl = -100 → 1.0% < 2%
        mgr._positions._daily_realized_pnl = -100.0
        result = mgr.check_can_trade("ESH6", "Buy", 1)
        assert result.approved is True

    def test_daily_loss_pct_ignored_when_none(self):
        """Percentage check skipped when max_daily_loss_pct is None (default)."""
        mgr = self._make_manager()  # max_daily_loss_pct defaults to None
        mgr._positions._daily_realized_pnl = -400.0  # Under absolute limit of 500
        result = mgr.check_can_trade("ESH6", "Buy", 1)
        assert result.approved is True

    # ── Margin checks ──

    def test_margin_blocks_insufficient_equity(self):
        """Blocked when equity is below required margin for the symbol."""
        mgr = self._make_manager(day_margin_per_contract={"ES": 5000.0})
        # Starting balance 4000 < margin 5000
        mgr._positions._starting_balance = 4000.0
        result = mgr.check_can_trade("ESH6", "Buy", 1)
        assert result.approved is False
        assert "Insufficient margin" in result.reason

    def test_margin_allows_sufficient_equity(self):
        """Approved when equity exceeds required margin."""
        mgr = self._make_manager(day_margin_per_contract={"ES": 5000.0})
        # Starting balance 10000 > margin 5000
        result = mgr.check_can_trade("ESH6", "Buy", 1)
        assert result.approved is True

    def test_margin_skipped_when_not_configured(self):
        """No margin check when margin maps are empty (default)."""
        mgr = self._make_manager()  # No margin config
        result = mgr.check_can_trade("ESH6", "Buy", 1)
        assert result.approved is True


# ── Limit Order Tests ──────────────────────────────────────


class TestLimitOrders:
    def _make_manager(self) -> OrderManager:
        client = MagicMock()
        config = _make_config()
        db = MagicMock()
        db.insert_order = AsyncMock(return_value=1)
        return OrderManager(client, config, db)

    @pytest.mark.asyncio
    async def test_place_limit_order(self):
        """Verify limit order sends orderType='Limit' and price."""
        mgr = self._make_manager()
        mgr.initialize(42, "DEMO", [], {"ESH6": 100})
        mgr._client.place_order = AsyncMock(
            return_value={"orderId": 70, "failureReason": "Success"}
        )

        result = await mgr.place_limit_order("ESH6", "Buy", 1, 5099.75)
        assert result["orderId"] == 70

        # Check the payload sent to client
        call_kwargs = mgr._client.place_order.call_args
        payload = call_kwargs[0][0] if call_kwargs[0] else call_kwargs[1].get("order", {})
        assert payload.get("orderType") == "Limit"
        assert payload.get("price") == 5099.75

    @pytest.mark.asyncio
    async def test_place_bracket_limit_order(self):
        """Verify bracket limit order has Limit entry in OSO payload."""
        mgr = self._make_manager()
        mgr.initialize(42, "DEMO", [], {"ESH6": 100})
        mgr._client.place_oso = AsyncMock(
            return_value={"orderId": 71, "osoId": 72, "failureReason": "Success"}
        )

        result = await mgr.place_bracket_limit_order(
            "ESH6", "Buy", 1,
            entry_price=5099.75,
            profit_target_price=5108.0,
            stop_loss_price=5094.0,
        )
        assert result["orderId"] == 71

        # Check the payload
        call_kwargs = mgr._client.place_oso.call_args
        payload = call_kwargs[0][0] if call_kwargs[0] else call_kwargs[1]
        assert payload.get("orderType") == "Limit"
        assert payload.get("price") == 5099.75
        # Bracket children should have the right actions
        assert payload["bracket1"]["action"] == "Sell"  # Exit for Buy
        assert payload["bracket2"]["action"] == "Sell"

    def test_is_order_filled_when_working(self):
        """Order still tracked → not filled."""
        mgr = self._make_manager()
        mgr.initialize(42, "DEMO", [], {"ESH6": 100})

        # Create a working order
        mgr.handle_order_event({
            "entityType": "order",
            "eventType": "Created",
            "entity": {
                "id": 80,
                "contractId": 100,
                "action": "Buy",
                "ordStatus": "Working",
                "orderQty": 1,
            },
        })
        assert mgr.is_order_filled(80) is False

    def test_is_order_filled_after_fill(self):
        """Order removed from tracking after fill → is_order_filled returns True."""
        mgr = self._make_manager()
        mgr.initialize(42, "DEMO", [], {"ESH6": 100})

        # Create then fill
        mgr.handle_order_event({
            "entityType": "order",
            "eventType": "Created",
            "entity": {
                "id": 81,
                "contractId": 100,
                "action": "Buy",
                "ordStatus": "Working",
                "orderQty": 1,
            },
        })
        mgr.handle_order_event({
            "entityType": "order",
            "eventType": "Updated",
            "entity": {"id": 81, "ordStatus": "Filled"},
        })
        assert mgr.is_order_filled(81) is True

    def test_is_order_filled_unknown_order(self):
        """Unknown order_id (never tracked) → treated as filled."""
        mgr = self._make_manager()
        mgr.initialize(42, "DEMO", [], {"ESH6": 100})
        assert mgr.is_order_filled(999) is True
