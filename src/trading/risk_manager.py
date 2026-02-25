"""Risk management: pre-trade checks, daily limits, position limits."""

from __future__ import annotations

from datetime import UTC, datetime, time, timedelta

from src.config import RiskConfig, TradingHoursConfig
from src.data.models import RiskCheckResult
from src.trading.position_manager import PositionManager
from src.utils.logging import get_logger

log = get_logger("trader.risk")


class RiskManager:
    def __init__(
        self, config: RiskConfig, position_manager: PositionManager
    ) -> None:
        self._config = config
        self._positions = position_manager
        self._consecutive_losses: int = 0
        self._cooldown_until: datetime | None = None
        self._order_count_today: int = 0
        self._is_trading_halted: bool = False

    def check_can_trade(
        self,
        symbol: str,
        action: str,
        qty: int,
        contract_id: int = 0,
        max_position_size: int = 1,
    ) -> RiskCheckResult:
        """Run all pre-trade risk checks. Returns first failure or approval."""
        # 1. Trading halted
        if self._is_trading_halted:
            return RiskCheckResult(
                approved=False,
                reason="Trading halted for the day (daily loss limit reached)",
            )

        # 2. Cooldown active
        if self._cooldown_until and datetime.now(UTC) < self._cooldown_until:
            remaining = (self._cooldown_until - datetime.now(UTC)).total_seconds()
            return RiskCheckResult(
                approved=False,
                reason=f"Cooling down after consecutive losses ({remaining:.0f}s remaining)",
            )

        # 3. Daily loss limit (absolute)
        if self._positions.daily_pnl <= -self._config.max_daily_loss:
            self._is_trading_halted = True
            log.warning(
                "daily_loss_limit_hit",
                pnl=self._positions.daily_pnl,
                limit=self._config.max_daily_loss,
            )
            return RiskCheckResult(
                approved=False,
                reason=(
                    f"Daily loss limit of ${self._config.max_daily_loss:.2f} reached "
                    f"(P&L: ${self._positions.daily_pnl:.2f})"
                ),
            )

        # 4. Daily loss limit (percentage)
        if self._config.max_daily_loss_pct and self._positions.starting_balance > 0:
            loss_pct = abs(self._positions.daily_pnl) / self._positions.starting_balance * 100
            if self._positions.daily_pnl < 0 and loss_pct >= self._config.max_daily_loss_pct:
                self._is_trading_halted = True
                return RiskCheckResult(
                    approved=False,
                    reason=f"Daily loss percentage limit ({loss_pct:.1f}% >= {self._config.max_daily_loss_pct}%)",
                )

        # 5. Max positions
        current_pos = self._positions.get_net_position(contract_id)
        is_new_position = current_pos == 0
        is_adding = (
            (action == "Buy" and current_pos > 0)
            or (action == "Sell" and current_pos < 0)
        )
        if (is_new_position or is_adding) and self._positions.active_position_count >= self._config.max_positions:
            # Only block if we're not reducing an existing position
            if is_new_position:
                return RiskCheckResult(
                    approved=False,
                    reason=f"Maximum {self._config.max_positions} concurrent positions reached",
                )

        # 6. Max orders per day
        if self._order_count_today >= self._config.max_orders_per_day:
            return RiskCheckResult(
                approved=False,
                reason=f"Maximum {self._config.max_orders_per_day} orders per day reached",
            )

        # 7. Consecutive losses
        if self._consecutive_losses >= self._config.max_consecutive_losses:
            self._cooldown_until = datetime.now(UTC) + timedelta(
                minutes=self._config.cooldown_after_max_losses_minutes
            )
            log.warning(
                "consecutive_loss_cooldown",
                losses=self._consecutive_losses,
                cooldown_minutes=self._config.cooldown_after_max_losses_minutes,
            )
            return RiskCheckResult(
                approved=False,
                reason=(
                    f"Entering {self._config.cooldown_after_max_losses_minutes}min cooldown "
                    f"after {self._consecutive_losses} consecutive losses"
                ),
            )

        # 8. Position sizing
        new_pos = abs(current_pos) + qty
        if action == "Buy" and current_pos < 0:
            new_pos = abs(current_pos + qty)  # Reducing short
        elif action == "Sell" and current_pos > 0:
            new_pos = abs(current_pos - qty)  # Reducing long

        if new_pos > max_position_size:
            return RiskCheckResult(
                approved=False,
                reason=f"Would exceed max position size of {max_position_size} for {symbol}",
            )

        # 9. Margin check (basic - uses configured values)
        # Determine if day or overnight session
        now = datetime.now(UTC).time()
        is_day = time(14, 30) <= now <= time(21, 0)  # US market hours
        product_name = symbol[:2] if len(symbol) >= 2 else symbol  # e.g. "ES" from "ESH6"

        if is_day:
            margin_map = self._config.day_margin_per_contract
        else:
            margin_map = self._config.overnight_margin_per_contract

        margin_per_contract = margin_map.get(product_name, 0)
        if margin_per_contract > 0:
            # Calculate estimated current equity (starting + realized daily P&L)
            # Note: This ignores unrealized P&L for simplicity, assuming daily loss limits catch bad drawdown
            current_equity = self._positions.starting_balance + self._positions.daily_pnl

            # Calculate currently used margin
            used_margin = 0.0
            all_positions = self._positions.get_all_positions()
            for pid, pos in all_positions.items():
                # Get symbol name from contract ID (inefficient but safe)
                # Ideally PositionRecord would store symbol or we'd map lookup
                # Here we cheat and look up product name from margin map by trial or default
                # But we don't have the symbol for every position here easily without looking up config
                # As a fallback, use the same margin map if possible or approximate
                # For this PR, we'll try to match the product ID if possible, or skip if unknown.
                # A safer bet for now is to just count the margin for the CURRENT symbol being traded
                # and assume others are tracked. But that's not "portfolio margin".
                # BETTER APPROACH: Iterating positions and determining their product.
                pass 
            
            # Since we can't easily map all random contract IDs to product names inside RiskManager 
            # without more context, we will enforce margin for the CURRENT symbol's impacted position only,
            # plus a rough estimate for others if we had them. 
            # Given the constraints, let's implement a check for the *incremental* margin only,
            # checking if (equity - used_margin) > new_margin.
            
            # Re-calculating total portfolio margin is hard without contract->symbol map.
            # However, we can track "margin_used" in PositionManager if we wanted.
            # For now, let's assume we allow trading if:
            # current_equity > (current_position_margin + new_trade_margin)
            
            # Let's just check if we have enough equity for THIS trade's margin
            # This is a "maintenance margin" style check for the active symbol
            
            # 1. Get margin for this specific symbol
            required_margin_new = margin_per_contract * qty
            
            # 2. Add margin for existing position in THIS symbol
            current_pos_qty = abs(current_pos)
            required_margin_existing = margin_per_contract * current_pos_qty
            
            # 3. New total margin for this symbol
            # If we are strictly adding, it goes up. If reducing, it goes down.
            # Logic: Calculate the margin of the RESULTING position
            future_pos_qty = abs(new_pos)
            required_margin_total = margin_per_contract * future_pos_qty
            
            # 4. Check if we have enough equity (ignoring other positions for now due to lookup limitation)
            # This prevents opening a position if equity is blown, restricted to this asset.
            if current_equity < required_margin_total:
                 return RiskCheckResult(
                    approved=False,
                    reason=(
                        f"Insufficient margin for {symbol}. "
                        f"Req: ${required_margin_total:.2f}, Equity: ${current_equity:.2f}"
                    ),
                )

        # All checks passed
        return RiskCheckResult(approved=True, reason="Trade approved")

    def record_trade_result(self, won: bool) -> None:
        """Track consecutive losses for cooldown logic."""
        if won:
            self._consecutive_losses = 0
        else:
            self._consecutive_losses += 1
            log.info(
                "consecutive_loss",
                count=self._consecutive_losses,
                threshold=self._config.max_consecutive_losses,
            )

    def record_order_placed(self) -> None:
        """Increment daily order counter."""
        self._order_count_today += 1

    def reset_daily(self) -> None:
        """Reset all daily counters."""
        log.info(
            "risk_daily_reset",
            orders_today=self._order_count_today,
            consecutive_losses=self._consecutive_losses,
            was_halted=self._is_trading_halted,
        )
        self._order_count_today = 0
        self._consecutive_losses = 0
        self._cooldown_until = None
        self._is_trading_halted = False

    @property
    def is_halted(self) -> bool:
        return self._is_trading_halted

    @property
    def consecutive_losses(self) -> int:
        return self._consecutive_losses

    @property
    def order_count_today(self) -> int:
        return self._order_count_today
