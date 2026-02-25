"""Order placement, tracking, and lifecycle management."""

from __future__ import annotations

from datetime import UTC, datetime

from src.api.client import TradovateClient
from src.config import AppConfig
from src.data.database import Database
from src.data.models import OrderRecord
from src.utils.logging import get_logger

log = get_logger("trader.orders")


class OrderManager:
    def __init__(
        self, client: TradovateClient, config: AppConfig, db: Database
    ) -> None:
        self._client = client
        self._config = config
        self._db = db
        self._open_orders: dict[int, OrderRecord] = {}
        self._account_id: int = 0
        self._account_spec: str = ""
        # Maps symbol -> contract_id for reverse lookup
        self._symbol_to_contract: dict[str, int] = {}
        self._contract_to_symbol: dict[int, str] = {}

    def initialize(
        self,
        account_id: int,
        account_spec: str,
        existing_orders: list[dict],
        symbol_contracts: dict[str, int],
    ) -> None:
        """Set account info and load existing open orders from sync."""
        self._account_id = account_id
        self._account_spec = account_spec
        self._symbol_to_contract = symbol_contracts
        self._contract_to_symbol = {v: k for k, v in symbol_contracts.items()}

        for order_data in existing_orders:
            status = order_data.get("ordStatus", "")
            if status in ("Working", "PendingNew", "PendingReplace", "Suspended"):
                record = OrderRecord(
                    order_id=order_data["id"],
                    account_id=order_data.get("accountId", account_id),
                    contract_id=order_data.get("contractId", 0),
                    action=order_data.get("action", ""),
                    order_type=order_data.get("orderType", ""),
                    status=status,
                    qty=order_data.get("orderQty", 0),
                    price=order_data.get("price"),
                    stop_price=order_data.get("stopPrice"),
                )
                self._open_orders[record.order_id] = record

        log.info(
            "order_manager_initialized",
            account_id=account_id,
            open_orders=len(self._open_orders),
        )

    def update_contract_mapping(
        self, old_symbol: str, new_symbol: str, new_contract_id: int
    ) -> None:
        """Replace a symbol→contract mapping (used during contract rollover)."""
        old_id = self._symbol_to_contract.pop(old_symbol, None)
        if old_id is not None:
            self._contract_to_symbol.pop(old_id, None)
        self._symbol_to_contract[new_symbol] = new_contract_id
        self._contract_to_symbol[new_contract_id] = new_symbol
        log.info(
            "contract_mapping_updated",
            old_symbol=old_symbol,
            new_symbol=new_symbol,
            new_contract_id=new_contract_id,
        )

    async def place_market_order(
        self, symbol: str, action: str, qty: int
    ) -> dict:
        """Place a market order."""
        contract_id = self._symbol_to_contract.get(symbol, 0)
        order = {
            "accountSpec": self._account_spec,
            "accountId": self._account_id,
            "action": action,
            "symbol": symbol,
            "orderQty": qty,
            "orderType": "Market",
            "timeInForce": "Day",
        }

        log.info("placing_market_order", symbol=symbol, action=action, qty=qty)
        result = await self._client.place_order(order)

        failure = result.get("failureReason", "Success")
        if failure != "Success":
            log.warning(
                "order_failed",
                symbol=symbol,
                reason=failure,
                text=result.get("failureText"),
            )
        else:
            order_id = result.get("orderId")
            if order_id:
                await self._log_order(
                    order_id, contract_id, symbol, action, "Market", "Working", qty
                )

        return result

    async def place_limit_order(
        self, symbol: str, action: str, qty: int, price: float
    ) -> dict:
        """Place a standalone limit order."""
        contract_id = self._symbol_to_contract.get(symbol, 0)
        order = {
            "accountSpec": self._account_spec,
            "accountId": self._account_id,
            "action": action,
            "symbol": symbol,
            "orderQty": qty,
            "orderType": "Limit",
            "price": price,
            "timeInForce": "Day",
        }

        log.info(
            "placing_limit_order",
            symbol=symbol, action=action, qty=qty, price=price,
        )
        result = await self._client.place_order(order)

        failure = result.get("failureReason", "Success")
        if failure != "Success":
            log.warning(
                "limit_order_failed",
                symbol=symbol,
                reason=failure,
                text=result.get("failureText"),
            )
        else:
            order_id = result.get("orderId")
            if order_id:
                await self._log_order(
                    order_id, contract_id, symbol, action,
                    "Limit", "Working", qty, price=price,
                )

        return result

    async def place_bracket_order(
        self,
        symbol: str,
        action: str,
        qty: int,
        profit_target_price: float,
        stop_loss_price: float,
    ) -> dict:
        """Place an OSO bracket order (entry + profit target + stop loss).

        The entry is a market order. bracket1 (profit target) and bracket2
        (stop loss) are the exit orders that form an OCO pair.
        """
        exit_action = "Sell" if action == "Buy" else "Buy"
        contract_id = self._symbol_to_contract.get(symbol, 0)

        order = {
            "accountSpec": self._account_spec,
            "accountId": self._account_id,
            "action": action,
            "symbol": symbol,
            "orderQty": qty,
            "orderType": "Market",
            "timeInForce": "Day",
            "bracket1": {
                "action": exit_action,
                "orderType": "Limit",
                "price": profit_target_price,
                "timeInForce": "GTC",
            },
            "bracket2": {
                "action": exit_action,
                "orderType": "Stop",
                "stopPrice": stop_loss_price,
                "timeInForce": "GTC",
            },
        }

        log.info(
            "placing_bracket_order",
            symbol=symbol,
            action=action,
            qty=qty,
            target=profit_target_price,
            stop=stop_loss_price,
        )
        result = await self._client.place_oso(order)

        failure = result.get("failureReason", "Success")
        if failure != "Success":
            log.warning(
                "bracket_order_failed",
                symbol=symbol,
                reason=failure,
                text=result.get("failureText"),
            )
        else:
            order_id = result.get("orderId")
            if order_id:
                await self._log_order(
                    order_id, contract_id, symbol, action,
                    "Market", "Working", qty,
                )

        return result

    async def place_bracket_limit_order(
        self,
        symbol: str,
        action: str,
        qty: int,
        entry_price: float,
        profit_target_price: float,
        stop_loss_price: float,
    ) -> dict:
        """Place an OSO bracket order with Limit entry + Limit TP + Stop SL.

        Same structure as place_bracket_order but the parent order uses
        orderType="Limit" at entry_price instead of Market.
        """
        exit_action = "Sell" if action == "Buy" else "Buy"
        contract_id = self._symbol_to_contract.get(symbol, 0)

        order = {
            "accountSpec": self._account_spec,
            "accountId": self._account_id,
            "action": action,
            "symbol": symbol,
            "orderQty": qty,
            "orderType": "Limit",
            "price": entry_price,
            "timeInForce": "Day",
            "bracket1": {
                "action": exit_action,
                "orderType": "Limit",
                "price": profit_target_price,
                "timeInForce": "GTC",
            },
            "bracket2": {
                "action": exit_action,
                "orderType": "Stop",
                "stopPrice": stop_loss_price,
                "timeInForce": "GTC",
            },
        }

        log.info(
            "placing_bracket_limit_order",
            symbol=symbol, action=action, qty=qty,
            entry=entry_price, target=profit_target_price, stop=stop_loss_price,
        )
        result = await self._client.place_oso(order)

        failure = result.get("failureReason", "Success")
        if failure != "Success":
            log.warning(
                "bracket_limit_order_failed",
                symbol=symbol,
                reason=failure,
                text=result.get("failureText"),
            )
        else:
            order_id = result.get("orderId")
            if order_id:
                await self._log_order(
                    order_id, contract_id, symbol, action,
                    "Limit", "Working", qty, price=entry_price,
                )

        return result

    async def modify_order_price(
        self, order_id: int, new_price: float
    ) -> dict:
        """Modify the price of a working limit order."""
        log.info("modifying_order_price", order_id=order_id, new_price=new_price)
        return await self._client.modify_order({
            "orderId": order_id,
            "orderType": "Limit",
            "price": new_price,
        })

    def is_order_filled(self, order_id: int) -> bool:
        """Check if an order has been filled (no longer in open orders).

        WebSocket events update _open_orders in real time. When an order
        fills, it is removed from _open_orders. So if the ID is absent, it
        has completed (filled, cancelled, or rejected).
        """
        return order_id not in self._open_orders

    async def cancel_order(self, order_id: int) -> dict:
        """Cancel a specific order."""
        log.info("cancelling_order", order_id=order_id)
        result = await self._client.cancel_order(order_id)
        self._open_orders.pop(order_id, None)
        return result

    async def cancel_all_orders(self, symbol: str | None = None) -> None:
        """Cancel all open orders, optionally filtered by symbol."""
        to_cancel = list(self._open_orders.values())
        if symbol:
            contract_id = self._symbol_to_contract.get(symbol, 0)
            to_cancel = [o for o in to_cancel if o.contract_id == contract_id]

        for order in to_cancel:
            try:
                await self.cancel_order(order.order_id)
            except Exception as e:
                log.warning(
                    "cancel_failed",
                    order_id=order.order_id,
                    error=str(e),
                )

    async def liquidate(self, contract_id: int) -> dict:
        """Cancel all orders and close position for a contract."""
        log.info("liquidating", contract_id=contract_id)
        return await self._client.liquidate_position(
            self._account_id, contract_id
        )

    async def liquidate_symbol(self, symbol: str) -> dict | None:
        """Liquidate position for a symbol."""
        contract_id = self._symbol_to_contract.get(symbol)
        if contract_id:
            return await self.liquidate(contract_id)
        return None

    def handle_order_event(self, event_data: dict) -> None:
        """Process WebSocket props event for order entities."""
        entity_type = event_data.get("entityType", "")
        if entity_type != "order":
            return

        event_type = event_data.get("eventType", "")
        entity = event_data.get("entity", {})
        order_id = entity.get("id")
        if not order_id:
            return

        status = entity.get("ordStatus", "")
        symbol = self._contract_to_symbol.get(entity.get("contractId", 0), "")

        if event_type == "Created" and status in ("Working", "PendingNew"):
            self._open_orders[order_id] = OrderRecord(
                order_id=order_id,
                account_id=entity.get("accountId", self._account_id),
                contract_id=entity.get("contractId", 0),
                action=entity.get("action", ""),
                order_type=entity.get("orderType", ""),
                status=status,
                qty=entity.get("orderQty", 0),
                price=entity.get("price"),
                stop_price=entity.get("stopPrice"),
            )
            log.info("order_created", order_id=order_id, symbol=symbol, status=status)

        elif event_type == "Updated":
            if order_id in self._open_orders:
                self._open_orders[order_id].status = status
            if status in ("Filled", "Completed", "Canceled", "Expired", "Rejected"):
                self._open_orders.pop(order_id, None)
                log.info("order_closed", order_id=order_id, symbol=symbol, status=status)
            else:
                log.debug("order_updated", order_id=order_id, status=status)

        elif event_type == "Deleted":
            self._open_orders.pop(order_id, None)
            log.info("order_deleted", order_id=order_id)

    def get_open_orders(self, symbol: str | None = None) -> list[OrderRecord]:
        """Get list of open orders, optionally filtered by symbol."""
        orders = list(self._open_orders.values())
        if symbol:
            contract_id = self._symbol_to_contract.get(symbol, 0)
            orders = [o for o in orders if o.contract_id == contract_id]
        return orders

    async def _log_order(
        self,
        order_id: int,
        contract_id: int,
        symbol: str,
        action: str,
        order_type: str,
        status: str,
        qty: int,
        price: float | None = None,
        stop_price: float | None = None,
    ) -> None:
        try:
            await self._db.insert_order({
                "tradovate_order_id": order_id,
                "account_id": self._account_id,
                "contract_id": contract_id,
                "symbol": symbol,
                "action": action,
                "order_type": order_type,
                "status": status,
                "price": price,
                "stop_price": stop_price,
                "qty": qty,
            })
        except Exception as e:
            log.warning("order_db_log_failed", error=str(e))
