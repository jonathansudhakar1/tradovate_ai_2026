"""Async REST client for the Tradovate API."""

from __future__ import annotations

import asyncio
from typing import Any

import aiohttp

from src.api.auth import AuthManager
from src.config import AppConfig
from src.utils.logging import get_logger

log = get_logger("trader.api")


class APIError(Exception):
    def __init__(self, status: int, message: str) -> None:
        self.status = status
        super().__init__(f"HTTP {status}: {message}")


class TradovateClient:
    def __init__(self, config: AppConfig, auth: AuthManager) -> None:
        self._config = config
        self._auth = auth
        self._base_url = config.base_url
        self._session: aiohttp.ClientSession | None = None

    async def open(self) -> None:
        self._session = aiohttp.ClientSession(
            timeout=aiohttp.ClientTimeout(total=30),
        )

    async def close(self) -> None:
        if self._session and not self._session.closed:
            await self._session.close()

    @property
    def session(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            raise RuntimeError("Client not open. Call open() first.")
        return self._session

    async def _request(
        self,
        method: str,
        path: str,
        json: dict | None = None,
        params: dict | None = None,
        retries: int = 3,
    ) -> Any:
        """Make an authenticated API request with retries."""
        url = f"{self._base_url}{path}"

        for attempt in range(retries):
            try:
                async with self.session.request(
                    method,
                    url,
                    json=json,
                    params=params,
                    headers=self._auth.headers,
                ) as resp:
                    data = await resp.json()

                    if resp.status == 200:
                        log.debug(
                            "api_request",
                            method=method,
                            path=path,
                            status=resp.status,
                        )
                        return data

                    if resp.status == 401:
                        log.warning("api_401_renewing_token", path=path)
                        await self._auth.renew_token()
                        if not self._auth.is_authenticated:
                            await self._auth.authenticate()
                        continue

                    if resp.status == 429:
                        # Rate limited - check for p-ticket
                        wait = data.get("p-time", 5)
                        log.warning("api_rate_limited", path=path, wait=wait)
                        await asyncio.sleep(wait)
                        continue

                    if resp.status >= 500:
                        wait = 2 ** attempt
                        log.warning(
                            "api_server_error",
                            path=path,
                            status=resp.status,
                            retry_in=wait,
                        )
                        await asyncio.sleep(wait)
                        continue

                    raise APIError(resp.status, str(data))

            except (aiohttp.ClientError, asyncio.TimeoutError) as e:
                if attempt < retries - 1:
                    wait = 2 ** attempt
                    log.warning(
                        "api_connection_error",
                        path=path,
                        error=str(e),
                        retry_in=wait,
                    )
                    await asyncio.sleep(wait)
                else:
                    raise APIError(0, f"Connection failed: {e}") from e

        raise APIError(0, f"Request to {path} failed after {retries} retries")

    async def get(self, path: str, **kwargs: Any) -> Any:
        return await self._request("GET", path, **kwargs)

    async def post(self, path: str, **kwargs: Any) -> Any:
        return await self._request("POST", path, **kwargs)

    # ── Account Endpoints ───────────────────────────────────

    async def get_accounts(self) -> list[dict]:
        return await self.get("/account/list")

    async def get_cash_balance_snapshot(self, account_id: int) -> dict:
        return await self.post(
            "/cashBalance/getcashbalancesnapshot",
            json={"accountId": account_id},
        )

    # ── Contract & Product Endpoints ────────────────────────

    async def find_contract(self, name: str) -> dict:
        return await self.get("/contract/find", params={"name": name})

    async def find_product(self, name: str) -> dict:
        return await self.get("/product/find", params={"name": name})

    async def roll_contract(self, name: str, forward: bool = True) -> dict:
        return await self.post(
            "/contract/rollcontract",
            json={"name": name, "forward": forward, "ifExpired": True},
        )

    async def get_product_fee_params(self, product_id: int) -> dict:
        return await self.post(
            "/contract/getproductfeeparams",
            json={"productId": product_id},
        )

    async def get_product_margins(self, product_id: int) -> list[dict]:
        return await self.get(
            "/productMargin/deps", params={"masterid": product_id}
        )

    async def get_contract_maturities(self, product_id: int) -> list[dict]:
        """GET /contractMaturity/deps — all maturities for a product."""
        return await self.get(
            "/contractMaturity/deps", params={"masterid": product_id}
        )

    async def get_contracts_for_maturity(self, maturity_id: int) -> list[dict]:
        """GET /contract/deps — contracts belonging to a specific maturity."""
        return await self.get(
            "/contract/deps", params={"masterid": maturity_id}
        )

    # ── Position Endpoints ──────────────────────────────────

    async def get_positions(self, account_id: int) -> list[dict]:
        return await self.get(
            "/position/deps", params={"masterid": account_id}
        )

    # ── Order Endpoints ─────────────────────────────────────

    async def get_orders(self, account_id: int) -> list[dict]:
        return await self.get("/order/deps", params={"masterid": account_id})

    async def place_order(self, order: dict) -> dict:
        order["isAutomated"] = True
        return await self.post("/order/placeorder", json=order)

    async def place_oso(self, order: dict) -> dict:
        order["isAutomated"] = True
        return await self.post("/order/placeoso", json=order)

    async def place_oco(self, order: dict) -> dict:
        order["isAutomated"] = True
        return await self.post("/order/placeoco", json=order)

    async def modify_order(self, params: dict) -> dict:
        params["isAutomated"] = True
        return await self.post("/order/modifyorder", json=params)

    async def cancel_order(self, order_id: int) -> dict:
        return await self.post(
            "/order/cancelorder",
            json={"orderId": order_id, "isAutomated": True},
        )

    async def liquidate_position(
        self, account_id: int, contract_id: int
    ) -> dict:
        return await self.post(
            "/order/liquidateposition",
            json={"accountId": account_id, "contractId": contract_id},
        )

    # ── Fill Endpoints ──────────────────────────────────────

    async def get_fills(self, order_id: int) -> list[dict]:
        return await self.get("/fill/deps", params={"masterid": order_id})
