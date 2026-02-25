#!/usr/bin/env python3
"""Integration test script for Tradovate API endpoints (demo only).

Usage:
    python scripts/test_api.py [--config config/config.yaml]

Authenticates against the demo Tradovate API and exercises every REST
and WebSocket endpoint the bot uses.  Read-only — no orders are placed.
Exit code 0 if all tests pass, 1 if any fail.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import os
import sys
from dataclasses import dataclass, field

# ---------------------------------------------------------------------------
# Project root on sys.path so `from src.* import ...` works
# ---------------------------------------------------------------------------
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)


# ── Coloured output helpers ────────────────────────────────────────────────


class Colors:
    GREEN = "\033[92m"
    RED = "\033[91m"
    YELLOW = "\033[93m"
    CYAN = "\033[96m"
    BOLD = "\033[1m"
    RESET = "\033[0m"


def print_pass(name: str, detail: str = "") -> None:
    suffix = f" — {detail}" if detail else ""
    print(f"  {Colors.GREEN}PASS{Colors.RESET} {name}{suffix}")


def print_fail(name: str, error: str) -> None:
    print(f"  {Colors.RED}FAIL{Colors.RESET} {name} — {error}")


def print_warn(name: str, msg: str) -> None:
    print(f"  {Colors.YELLOW}WARN{Colors.RESET} {name} — {msg}")


def print_section(name: str) -> None:
    print(f"\n{Colors.BOLD}{Colors.CYAN}=== {name} ==={Colors.RESET}")


# ── Result tracking ───────────────────────────────────────────────────────


@dataclass
class TestResults:
    passed: int = 0
    failed: int = 0
    errors: list[str] = field(default_factory=list)

    @property
    def total(self) -> int:
        return self.passed + self.failed

    @property
    def all_passed(self) -> bool:
        return self.failed == 0


# ── Test runner helper ────────────────────────────────────────────────────


async def run_test(
    results: TestResults,
    name: str,
    coro,
    timeout: float = 30.0,
):
    """Execute *coro* with a timeout.  Returns the coroutine's return value
    on success, or ``None`` on failure (after recording the error)."""
    try:
        result = await asyncio.wait_for(coro, timeout=timeout)
        return result
    except asyncio.TimeoutError:
        print_fail(name, f"Timed out after {timeout:.0f}s")
        results.failed += 1
        results.errors.append(f"{name}: timeout")
        return None
    except Exception as e:
        print_fail(name, str(e))
        results.failed += 1
        results.errors.append(f"{name}: {e}")
        return None


# ── Section 1: Authentication ─────────────────────────────────────────────


async def test_auth(results: TestResults, auth) -> bool:
    """Returns True if authentication succeeded."""
    print_section("Authentication")

    # 1. authenticate()
    try:
        await asyncio.wait_for(auth.authenticate(), timeout=30)
        assert auth.is_authenticated, "is_authenticated is False after authenticate()"
        assert auth.access_token, "access_token is empty"
        assert auth.md_access_token, "md_access_token is empty"
        assert auth.user_id, "user_id is missing"
        print_pass(
            "auth.authenticate()",
            f"user_id={auth.user_id}, token=…{auth.access_token[-8:]}",
        )
        results.passed += 1
    except Exception as e:
        print_fail("auth.authenticate()", str(e))
        results.failed += 1
        results.errors.append(f"auth.authenticate(): {e}")
        return False

    # 2. renew_token()
    old_token = auth.access_token
    try:
        await asyncio.wait_for(auth.renew_token(), timeout=30)
        assert auth.is_authenticated, "is_authenticated is False after renew"
        detail = "token unchanged" if auth.access_token == old_token else "new token issued"
        print_pass("auth.renew_token()", detail)
        results.passed += 1
    except Exception as e:
        print_fail("auth.renew_token()", str(e))
        results.failed += 1
        results.errors.append(f"auth.renew_token(): {e}")

    return True


# ── Section 2: Account ────────────────────────────────────────────────────


async def test_account(results: TestResults, client) -> int:
    """Returns account_id (0 if failed)."""
    print_section("Account")

    # get_accounts
    accounts = await run_test(results, "client.get_accounts()", client.get_accounts())
    account_id = 0
    if accounts is not None:
        if not isinstance(accounts, list) or len(accounts) == 0:
            print_fail("client.get_accounts()", f"Expected non-empty list, got {type(accounts)}")
            results.failed += 1
            results.errors.append("client.get_accounts(): empty or wrong type")
        else:
            account_id = accounts[0]["id"]
            name = accounts[0].get("name", "?")
            print_pass("client.get_accounts()", f"{len(accounts)} account(s), using id={account_id} ({name})")
            results.passed += 1

    # get_cash_balance_snapshot
    if account_id:
        cash = await run_test(
            results,
            "client.get_cash_balance_snapshot()",
            client.get_cash_balance_snapshot(account_id),
        )
        if cash is not None:
            balance = cash.get("cashBalance", cash.get("totalCashValue", "N/A"))
            print_pass("client.get_cash_balance_snapshot()", f"balance={balance}")
            results.passed += 1

    return account_id


# ── Section 3: Contracts & Products ───────────────────────────────────────


async def test_contracts(results: TestResults, config, client) -> tuple[int, int]:
    """Returns (contract_id, product_id)."""
    print_section("Contracts & Products")

    product_name = config.symbols[0].product_name
    contract_id = 0
    product_id = 0

    # find_product
    product = await run_test(
        results,
        f"client.find_product('{product_name}')",
        client.find_product(product_name),
    )
    if product is not None:
        product_id = product.get("id", 0)
        tick = product.get("tickSize", "?")
        vpp = product.get("valuePerPoint", "?")
        print_pass(
            f"client.find_product('{product_name}')",
            f"product_id={product_id}, tickSize={tick}, valuePerPoint={vpp}",
        )
        results.passed += 1

    # get_contract_maturities — find the front month
    front_maturity_id = 0
    if product_id:
        maturities = await run_test(
            results,
            f"client.get_contract_maturities({product_id})",
            client.get_contract_maturities(product_id),
        )
        if maturities is not None:
            front = None
            for mat in maturities:
                if mat.get("isFront", False):
                    front = mat
                    break
            if front:
                front_maturity_id = front["id"]
                expiry = front.get("expirationDate", "?")
                print_pass(
                    f"client.get_contract_maturities({product_id})",
                    f"{len(maturities)} maturity(ies), front id={front_maturity_id}, expires={expiry}",
                )
            else:
                print_pass(
                    f"client.get_contract_maturities({product_id})",
                    f"{len(maturities)} maturity(ies), no isFront flag found",
                )
            results.passed += 1

    # get_contracts_for_maturity — resolve front-month contract
    if front_maturity_id:
        contracts = await run_test(
            results,
            f"client.get_contracts_for_maturity({front_maturity_id})",
            client.get_contracts_for_maturity(front_maturity_id),
        )
        if contracts is not None and len(contracts) > 0:
            front_contract = contracts[0]
            contract_id = front_contract.get("id", 0)
            contract_name = front_contract.get("name", "?")
            print_pass(
                f"client.get_contracts_for_maturity({front_maturity_id})",
                f"{len(contracts)} contract(s), front={contract_name} (id={contract_id})",
            )
            results.passed += 1
        elif contracts is not None:
            print_pass(
                f"client.get_contracts_for_maturity({front_maturity_id})",
                "0 contracts (empty)",
            )
            results.passed += 1

    # find_contract fallback — verify product name resolves to front month
    contract = await run_test(
        results,
        f"client.find_contract('{product_name}')",
        client.find_contract(product_name),
    )
    if contract is not None:
        fallback_name = contract.get("name", "?")
        fallback_id = contract.get("id", 0)
        if not contract_id:
            contract_id = fallback_id
        print_pass(
            f"client.find_contract('{product_name}')",
            f"resolved to {fallback_name} (id={fallback_id})",
        )
        results.passed += 1

    # get_product_fee_params
    if product_id:
        fees = await run_test(
            results,
            "client.get_product_fee_params()",
            client.get_product_fee_params(product_id),
        )
        if fees is not None:
            print_pass("client.get_product_fee_params()", f"keys={list(fees.keys())[:5]}")
            results.passed += 1

    # get_product_margins
    if product_id:
        margins = await run_test(
            results,
            "client.get_product_margins()",
            client.get_product_margins(product_id),
        )
        if margins is not None:
            print_pass("client.get_product_margins()", f"{len(margins)} margin record(s)")
            results.passed += 1

    return contract_id, product_id


# ── Section 4: Positions & Orders ─────────────────────────────────────────


async def test_positions_orders(results: TestResults, client, account_id: int) -> None:
    print_section("Positions & Orders")

    positions = await run_test(
        results,
        "client.get_positions()",
        client.get_positions(account_id),
    )
    if positions is not None:
        active = [p for p in positions if p.get("netPos", 0) != 0]
        print_pass("client.get_positions()", f"{len(positions)} total, {len(active)} active")
        results.passed += 1

    orders = await run_test(
        results,
        "client.get_orders()",
        client.get_orders(account_id),
    )
    if orders is not None:
        working = [o for o in orders if o.get("ordStatus") == "Working"]
        print_pass("client.get_orders()", f"{len(orders)} total, {len(working)} working")
        results.passed += 1


# ── Section 5: WebSocket Connectivity ─────────────────────────────────────


async def test_websockets(
    results: TestResults, config, auth, resolved_symbol: str
) -> None:
    from src.api.websocket import MarketDataWebSocket, TradingWebSocket

    print_section("WebSocket — Trading")

    symbol = resolved_symbol
    trading_ws = None

    try:
        trading_ws = TradingWebSocket(
            url=config.ws_url,
            auth_token=auth.access_token,
        )

        # connect
        try:
            await asyncio.wait_for(trading_ws.connect(), timeout=15)
            print_pass("TradingWS.connect()")
            results.passed += 1
        except Exception as e:
            print_fail("TradingWS.connect()", str(e))
            results.failed += 1
            results.errors.append(f"TradingWS.connect(): {e}")
            return

        # authorize
        auth_result = await run_test(
            results, "TradingWS.authorize()", trading_ws.authorize(), timeout=15
        )
        if auth_result is not None:
            print_pass("TradingWS.authorize()")
            results.passed += 1
        else:
            return

        # sync_request
        sync = await run_test(
            results,
            "TradingWS.sync_request()",
            trading_ws.sync_request(auth.user_id),
            timeout=15,
        )
        if sync is not None:
            users = sync.get("users", [])
            print_pass("TradingWS.sync_request()", f"{len(users)} user(s) synced")
            results.passed += 1

    finally:
        if trading_ws:
            try:
                await trading_ws.close()
            except Exception:
                pass

    # ── Market Data WebSocket ──────────────────────────────────────────

    print_section("WebSocket — Market Data")

    market_ws = None
    try:
        market_ws = MarketDataWebSocket(
            url=config.md_ws_url,
            auth_token=auth.md_access_token,
        )

        # connect
        try:
            await asyncio.wait_for(market_ws.connect(), timeout=15)
            print_pass("MarketDataWS.connect()")
            results.passed += 1
        except Exception as e:
            print_fail("MarketDataWS.connect()", str(e))
            results.failed += 1
            results.errors.append(f"MarketDataWS.connect(): {e}")
            return

        # authorize
        md_auth = await run_test(
            results, "MarketDataWS.authorize()", market_ws.authorize(), timeout=15
        )
        if md_auth is not None:
            print_pass("MarketDataWS.authorize()")
            results.passed += 1
        else:
            return

        # subscribe_quote
        sub = await run_test(
            results,
            f"MarketDataWS.subscribe_quote('{symbol}')",
            market_ws.subscribe_quote(symbol),
            timeout=15,
        )
        if sub is not None:
            print_pass(f"MarketDataWS.subscribe_quote('{symbol}')")
            results.passed += 1
        else:
            return

        # Wait for a quote event (up to 10s)
        quote_event = asyncio.Event()
        quote_data: dict = {}

        def _on_quote(data):
            quote_data.update(data if isinstance(data, dict) else {})
            quote_event.set()

        market_ws.on("md", _on_quote)

        try:
            await asyncio.wait_for(quote_event.wait(), timeout=10)
            entries = quote_data.get("entries", quote_data)
            print_pass(
                "MarketDataWS quote event received",
                f"keys={list(entries.keys())[:6]}",
            )
            results.passed += 1
        except asyncio.TimeoutError:
            print_warn(
                "MarketDataWS quote event",
                "No quote received within 10s (market may be closed)",
            )
            # Count as failure but with explanatory note
            results.failed += 1
            results.errors.append(
                "MarketDataWS quote event: timeout (market may be closed)"
            )

        # unsubscribe_quote
        unsub = await run_test(
            results,
            f"MarketDataWS.unsubscribe_quote('{symbol}')",
            market_ws.unsubscribe_quote(symbol),
            timeout=15,
        )
        if unsub is not None:
            print_pass(f"MarketDataWS.unsubscribe_quote('{symbol}')")
            results.passed += 1

        # ── Chart (OHLCV bar) data ────────────────────────────────────

        print_section("WebSocket — Chart Data (OHLCV Bars)")

        # subscribe_chart (5-min bars, 10 lookback to keep it fast)
        chart_sub = await run_test(
            results,
            f"MarketDataWS.subscribe_chart('{symbol}', 5min, 10 bars)",
            market_ws.subscribe_chart(symbol, bar_interval=5, lookback_bars=10),
            timeout=15,
        )
        if chart_sub is not None:
            rt_id = chart_sub.get("realtimeId", "?")
            print_pass(
                f"MarketDataWS.subscribe_chart('{symbol}')",
                f"realtimeId={rt_id}",
            )
            results.passed += 1
        else:
            # Can't continue chart tests without subscription
            return

        # Wait for a chart event with bar data (up to 15s)
        chart_event = asyncio.Event()
        chart_bars: list = []

        def _on_chart(data):
            if isinstance(data, dict):
                bars = data.get("bars", data.get("eoh_bars", []))
                if bars:
                    chart_bars.extend(bars if isinstance(bars, list) else [bars])
                    chart_event.set()

        market_ws.on("chart", _on_chart)

        try:
            await asyncio.wait_for(chart_event.wait(), timeout=15)
            sample = chart_bars[0] if chart_bars else {}
            bar_keys = list(sample.keys())[:8]
            print_pass(
                "MarketDataWS chart event received",
                f"{len(chart_bars)} bar(s), keys={bar_keys}",
            )
            results.passed += 1
        except asyncio.TimeoutError:
            print_warn(
                "MarketDataWS chart event",
                "No bar data within 15s (market may be closed)",
            )
            results.failed += 1
            results.errors.append(
                "MarketDataWS chart event: timeout (market may be closed)"
            )

        # cancel_chart
        cancel = await run_test(
            results,
            f"MarketDataWS.cancel_chart('{symbol}')",
            market_ws.cancel_chart(symbol),
            timeout=15,
        )
        if cancel is not None:
            print_pass(f"MarketDataWS.cancel_chart('{symbol}')")
            results.passed += 1

    finally:
        if market_ws:
            try:
                await market_ws.close()
            except Exception:
                pass


# ── Orchestrator ──────────────────────────────────────────────────────────


async def async_main(config_path: str) -> int:
    """Run all API integration tests.  Returns exit code (0 = pass, 1 = fail)."""
    from src.api.auth import AuthManager
    from src.api.client import TradovateClient
    from src.config import load_config

    config = load_config(config_path)

    if config.mode != "demo":
        print(
            f"{Colors.RED}ERROR: config mode is '{config.mode}'. "
            f"This script only runs against the demo environment.{Colors.RESET}"
        )
        return 1

    print(
        f"{Colors.BOLD}Tradovate API Integration Tests{Colors.RESET}"
        f"  (mode={config.mode}, products={[s.product_name for s in config.symbols]})"
    )

    results = TestResults()
    auth = AuthManager(config)
    client = TradovateClient(config, auth)

    try:
        # 1. Authentication
        ok = await test_auth(results, auth)
        if not ok:
            print(f"\n{Colors.RED}Authentication failed — cannot continue.{Colors.RESET}")
            return 1

        # 2. REST client
        await client.open()

        # 3. Account
        account_id = await test_account(results, client)

        # 4. Contracts & Products
        contract_id, product_id = await test_contracts(results, config, client)

        # 5. Positions & Orders
        if account_id:
            await test_positions_orders(results, client, account_id)
        else:
            print_warn("Positions & Orders", "Skipped — no account_id")

        # 6. Resolve a symbol for WebSocket tests
        product_name = config.symbols[0].product_name
        resolved_symbol = product_name  # Fallback
        try:
            from src.api.contract_resolver import ContractResolver

            resolver = ContractResolver(client)
            resolved_symbol, _ = await resolver.resolve(product_name)
            print_pass(
                f"ContractResolver.resolve('{product_name}')",
                f"front-month={resolved_symbol}",
            )
            results.passed += 1
        except Exception as e:
            print_warn(
                f"ContractResolver.resolve('{product_name}')",
                f"Failed ({e}), using product name as fallback",
            )

        # 7. WebSocket
        await test_websockets(results, config, auth, resolved_symbol)

    finally:
        await client.close()
        await auth.close()

    # ── Summary ────────────────────────────────────────────────────────
    print(f"\n{Colors.BOLD}{'=' * 55}{Colors.RESET}")
    colour = Colors.GREEN if results.all_passed else Colors.RED
    print(f"{colour}{Colors.BOLD}{results.passed}/{results.total} tests passed{Colors.RESET}")

    if results.errors:
        print(f"\n{Colors.RED}Failures:{Colors.RESET}")
        for err in results.errors:
            print(f"  • {err}")

    return 0 if results.all_passed else 1


# ── CLI entry ─────────────────────────────────────────────────────────────


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Test Tradovate API endpoints against the demo environment",
    )
    parser.add_argument(
        "--config",
        default=os.environ.get(
            "CONFIG_PATH",
            os.path.join(PROJECT_ROOT, "config", "config.yaml"),
        ),
        help="Path to config YAML file (default: config/config.yaml)",
    )
    args = parser.parse_args()

    # Suppress structlog / aiohttp info noise — we want our own output only
    logging.basicConfig(level=logging.WARNING)

    try:
        import uvloop  # noqa: F401

        uvloop.install()
    except ImportError:
        pass

    exit_code = asyncio.run(async_main(args.config))
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
