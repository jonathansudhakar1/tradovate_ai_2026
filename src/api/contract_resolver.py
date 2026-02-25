"""Front-month contract resolution with TTL cache."""

from __future__ import annotations

import time
from dataclasses import dataclass
from datetime import date, timedelta
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.api.client import TradovateClient

from src.utils.logging import get_logger

log = get_logger("trader.resolver")

_DEFAULT_TTL_SECONDS = 86400  # 24 hours


@dataclass
class ResolvedContract:
    """Cached result of a front-month contract resolution."""

    contract_name: str  # e.g. "GCQ5"
    contract_id: int  # e.g. 78432
    product_id: int  # e.g. 318
    resolved_at: float  # time.monotonic() timestamp
    ttl: float  # seconds until expiry
    expiration_date: date | None = None  # from maturity expirationDate


class ContractResolver:
    """Resolves product names to front-month contract names with TTL caching.

    Resolution strategy (in priority order):
    1. Date-based: pick the nearest maturity expiring after today + roll_buffer_days
    2. isFront flag: legacy approach, may be stale
    3. find_contract: let Tradovate auto-resolve

    Usage:
        resolver = ContractResolver(client, ttl_seconds=86400)
        name, cid = await resolver.resolve("ES")
        # Returns ("ESH6", 5001) and caches for 24h.
    """

    def __init__(
        self,
        client: TradovateClient,
        ttl_seconds: float = _DEFAULT_TTL_SECONDS,
        roll_buffer_days: int = 3,
    ) -> None:
        self._client = client
        self._ttl = ttl_seconds
        self._roll_buffer_days = roll_buffer_days
        self._cache: dict[str, ResolvedContract] = {}

    async def resolve(
        self,
        product_name: str,
        roll_buffer_days: int | None = None,
    ) -> tuple[str, int]:
        """Resolve a product name to (contract_name, contract_id).

        Checks the TTL cache first. On miss or expiry, fetches the
        front-month contract from the API.

        Args:
            product_name: Product name, e.g. "ES", "MGC"
            roll_buffer_days: Override the instance default for this call.

        Returns:
            (contract_name, contract_id) — e.g. ("ESH6", 5001)
        """
        cached = self._cache.get(product_name)
        if cached and not self._is_expired(cached):
            log.debug(
                "contract_cache_hit",
                product=product_name,
                contract=cached.contract_name,
            )
            return cached.contract_name, cached.contract_id

        # Cache miss or expired — resolve from API
        resolved = await self._fetch_front_month(product_name, roll_buffer_days)
        self._cache[product_name] = resolved

        log.info(
            "contract_resolved",
            product=product_name,
            contract=resolved.contract_name,
            contract_id=resolved.contract_id,
        )
        return resolved.contract_name, resolved.contract_id

    async def check_rollover(
        self,
        product_name: str,
        roll_buffer_days: int | None = None,
    ) -> tuple[str, int] | None:
        """Force a fresh resolution and return the new contract if it changed.

        Returns:
            (new_contract_name, new_contract_id) if the contract changed,
            None if it's still the same.
        """
        old = self._cache.get(product_name)
        resolved = await self._fetch_front_month(product_name, roll_buffer_days)
        self._cache[product_name] = resolved

        if old and old.contract_name != resolved.contract_name:
            log.warning(
                "contract_rollover_detected",
                product=product_name,
                old_contract=old.contract_name,
                new_contract=resolved.contract_name,
                new_expiration=(
                    resolved.expiration_date.isoformat()
                    if resolved.expiration_date
                    else None
                ),
            )
            return resolved.contract_name, resolved.contract_id

        return None

    def get_cached(self, product_name: str) -> ResolvedContract | None:
        """Return the cached entry for a product, or None."""
        return self._cache.get(product_name)

    def invalidate(self, product_name: str) -> None:
        """Remove a product from the cache, forcing re-resolution."""
        self._cache.pop(product_name, None)

    def _is_expired(self, entry: ResolvedContract) -> bool:
        return (time.monotonic() - entry.resolved_at) >= entry.ttl

    # ── Resolution strategies ─────────────────────────────────

    async def _fetch_front_month(
        self,
        product_name: str,
        roll_buffer_days: int | None = None,
    ) -> ResolvedContract:
        """Fetch the front-month contract using a multi-strategy approach.

        Priority:
        1. Date-based: nearest maturity expiring after today + roll_buffer_days
        2. isFront flag: legacy, may be stale
        3. find_contract: let Tradovate auto-resolve
        """
        effective_buffer = (
            roll_buffer_days if roll_buffer_days is not None else self._roll_buffer_days
        )
        product = await self._client.find_product(product_name)
        product_id = product["id"]

        maturities: list[dict] = []
        try:
            maturities = await self._client.get_contract_maturities(product_id)
        except Exception as e:
            log.warning(
                "maturity_lookup_failed",
                product=product_name,
                error=str(e),
            )

        # Strategy 1: date-based
        if maturities:
            result = await self._try_date_based(
                product_name, product_id, maturities, effective_buffer
            )
            if result:
                return result

        # Strategy 2: isFront flag (legacy)
        if maturities:
            result = await self._try_is_front(
                product_name, product_id, maturities
            )
            if result:
                return result

        # Strategy 3: find_contract fallback
        contract = await self._client.find_contract(product_name)
        log.warning(
            "find_contract_fallback_used",
            product=product_name,
            contract=contract["name"],
        )
        return ResolvedContract(
            contract_name=contract["name"],
            contract_id=contract["id"],
            product_id=product_id,
            resolved_at=time.monotonic(),
            ttl=self._ttl,
        )

    async def _try_date_based(
        self,
        product_name: str,
        product_id: int,
        maturities: list[dict],
        roll_buffer_days: int,
    ) -> ResolvedContract | None:
        """Pick the nearest maturity whose expirationDate is beyond the roll cutoff."""
        today = date.today()
        cutoff = today + timedelta(days=roll_buffer_days)

        candidates: list[tuple[date, dict]] = []
        for mat in maturities:
            exp_str = mat.get("expirationDate")
            if not exp_str:
                continue
            try:
                exp_date = date.fromisoformat(str(exp_str)[:10])
            except (ValueError, TypeError):
                log.warning(
                    "invalid_expiration_date",
                    product=product_name,
                    maturity_id=mat.get("id"),
                    raw=exp_str,
                )
                continue
            if exp_date > cutoff:
                candidates.append((exp_date, mat))

        if not candidates:
            log.info(
                "date_based_no_candidates",
                product=product_name,
                total_maturities=len(maturities),
                cutoff=cutoff.isoformat(),
            )
            return None

        # Nearest future expiration first
        candidates.sort(key=lambda x: x[0])
        best_date, best_mat = candidates[0]

        try:
            contracts = await self._client.get_contracts_for_maturity(
                best_mat["id"]
            )
            if contracts:
                contract = contracts[0]
                log.info(
                    "date_based_resolved",
                    product=product_name,
                    contract=contract["name"],
                    expiration=best_date.isoformat(),
                )
                return ResolvedContract(
                    contract_name=contract["name"],
                    contract_id=contract["id"],
                    product_id=product_id,
                    resolved_at=time.monotonic(),
                    ttl=self._ttl,
                    expiration_date=best_date,
                )
        except Exception as e:
            log.warning(
                "date_based_contract_fetch_failed",
                product=product_name,
                maturity_id=best_mat["id"],
                error=str(e),
            )

        return None

    async def _try_is_front(
        self,
        product_name: str,
        product_id: int,
        maturities: list[dict],
    ) -> ResolvedContract | None:
        """Legacy approach: trust the isFront flag."""
        front = None
        for mat in maturities:
            if mat.get("isFront", False):
                front = mat
                break

        if not front:
            return None

        try:
            contracts = await self._client.get_contracts_for_maturity(front["id"])
            if contracts:
                contract = contracts[0]
                exp_date = None
                exp_str = front.get("expirationDate")
                if exp_str:
                    try:
                        exp_date = date.fromisoformat(str(exp_str)[:10])
                    except (ValueError, TypeError):
                        pass

                log.warning(
                    "is_front_fallback_used",
                    product=product_name,
                    contract=contract["name"],
                    expiration=exp_str,
                )
                return ResolvedContract(
                    contract_name=contract["name"],
                    contract_id=contract["id"],
                    product_id=product_id,
                    resolved_at=time.monotonic(),
                    ttl=self._ttl,
                    expiration_date=exp_date,
                )
        except Exception as e:
            log.warning(
                "is_front_contract_fetch_failed",
                product=product_name,
                error=str(e),
            )

        return None
