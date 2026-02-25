"""Position tracking and P&L computation."""

from __future__ import annotations

from datetime import UTC, datetime

from src.config import AppConfig
from src.data.database import Database
from src.data.models import PositionRecord, ProductInfo
from src.utils.logging import get_logger

log = get_logger("trader.positions")


class PositionManager:
    def __init__(self, config: AppConfig, db: Database) -> None:
        self._config = config
        self._db = db
        self._positions: dict[int, PositionRecord] = {}  # contract_id -> record
        self._product_info: dict[int, ProductInfo] = {}  # contract_id -> info
        self._daily_realized_pnl: float = 0.0
        self._daily_trade_count: int = 0
        self._daily_win_count: int = 0
        self._daily_loss_count: int = 0
        self._starting_balance: float = 0.0

    def initialize(
        self,
        positions: list[dict],
        product_info_map: dict[int, ProductInfo],
        starting_balance: float = 0.0,
    ) -> None:
        """Load initial positions from sync and product info."""
        self._product_info = product_info_map
        self._starting_balance = starting_balance

        for pos in positions:
            net_pos = pos.get("netPos", 0)
            if net_pos != 0:
                record = PositionRecord(
                    position_id=pos["id"],
                    account_id=pos.get("accountId", 0),
                    contract_id=pos.get("contractId", 0),
                    net_pos=net_pos,
                    net_price=pos.get("netPrice", 0.0),
                    timestamp=datetime.now(UTC),
                )
                self._positions[record.contract_id] = record

        log.info(
            "position_manager_initialized",
            active_positions=len(self._positions),
            starting_balance=starting_balance,
        )

    def update_position(self, position_data: dict) -> None:
        """Update position from WebSocket props event."""
        contract_id = position_data.get("contractId", 0)
        net_pos = position_data.get("netPos", 0)

        if net_pos == 0:
            self._positions.pop(contract_id, None)
            log.info("position_flat", contract_id=contract_id)
        else:
            self._positions[contract_id] = PositionRecord(
                position_id=position_data.get("id", 0),
                account_id=position_data.get("accountId", 0),
                contract_id=contract_id,
                net_pos=net_pos,
                net_price=position_data.get("netPrice", 0.0),
                timestamp=datetime.now(UTC),
            )
            direction = "LONG" if net_pos > 0 else "SHORT"
            log.info(
                "position_updated",
                contract_id=contract_id,
                direction=direction,
                qty=abs(net_pos),
                price=position_data.get("netPrice"),
            )

    def get_position(self, contract_id: int) -> PositionRecord | None:
        return self._positions.get(contract_id)

    def get_net_position(self, contract_id: int) -> int:
        pos = self._positions.get(contract_id)
        return pos.net_pos if pos else 0

    def compute_unrealized_pnl(
        self, contract_id: int, current_price: float
    ) -> float:
        """Compute unrealized P&L for a position."""
        pos = self._positions.get(contract_id)
        if not pos or pos.net_pos == 0:
            return 0.0

        info = self._product_info.get(contract_id)
        value_per_point = info.value_per_point if info else 1.0

        return (current_price - pos.net_price) * pos.net_pos * value_per_point

    def total_unrealized_pnl(self, price_map: dict[int, float]) -> float:
        """Compute total unrealized P&L across all positions."""
        total = 0.0
        for contract_id, pos in self._positions.items():
            if contract_id in price_map:
                total += self.compute_unrealized_pnl(
                    contract_id, price_map[contract_id]
                )
        return total

    def record_fill(self, fill_data: dict, is_closing: bool = False) -> float | None:
        """Record a fill and return realized P&L if it closes a position.

        Args:
            fill_data: Fill event data with action, qty, price, contractId
            is_closing: Whether this fill closes/reduces an existing position

        Returns:
            Realized P&L in dollars if closing, None otherwise.
        """
        contract_id = fill_data.get("contractId", 0)
        action = fill_data.get("action", "")
        qty = fill_data.get("qty", 0)
        price = fill_data.get("price", 0.0)

        self._daily_trade_count += 1

        # Log fill to DB
        try:
            import asyncio
            loop = asyncio.get_event_loop()
            if loop.is_running():
                loop.create_task(self._db.insert_fill({
                    "tradovate_fill_id": fill_data.get("id"),
                    "order_id": fill_data.get("orderId", 0),
                    "contract_id": contract_id,
                    "action": action,
                    "qty": qty,
                    "price": price,
                    "timestamp": fill_data.get("timestamp", datetime.now(UTC).isoformat()),
                }))
        except Exception as e:
            log.warning("fill_db_log_failed", error=str(e))

        if not is_closing:
            return None

        # Compute realized P&L for closing fill
        pos = self._positions.get(contract_id)
        if not pos:
            return None

        info = self._product_info.get(contract_id)
        value_per_point = info.value_per_point if info else 1.0

        # Determine direction multiplier
        if pos.net_pos > 0:
            # Was long, selling to close
            pnl = (price - pos.net_price) * qty * value_per_point
        else:
            # Was short, buying to close
            pnl = (pos.net_price - price) * qty * value_per_point

        self._daily_realized_pnl += pnl
        if pnl >= 0:
            self._daily_win_count += 1
        else:
            self._daily_loss_count += 1

        log.info(
            "trade_closed",
            contract_id=contract_id,
            pnl=pnl,
            daily_pnl=self._daily_realized_pnl,
        )
        return pnl

    @property
    def daily_pnl(self) -> float:
        return self._daily_realized_pnl

    @property
    def trade_count_today(self) -> int:
        return self._daily_trade_count

    @property
    def win_count_today(self) -> int:
        return self._daily_win_count

    @property
    def loss_count_today(self) -> int:
        return self._daily_loss_count

    @property
    def starting_balance(self) -> float:
        return self._starting_balance

    @property
    def active_position_count(self) -> int:
        return len(self._positions)

    def get_all_positions(self) -> dict[int, PositionRecord]:
        return dict(self._positions)

    def reset_daily(self) -> None:
        """Reset daily counters. Called at start of each trading day."""
        log.info(
            "daily_reset",
            final_pnl=self._daily_realized_pnl,
            trades=self._daily_trade_count,
            wins=self._daily_win_count,
            losses=self._daily_loss_count,
        )
        self._daily_realized_pnl = 0.0
        self._daily_trade_count = 0
        self._daily_win_count = 0
        self._daily_loss_count = 0
