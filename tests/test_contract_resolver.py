"""Tests for the contract resolver with TTL cache."""

from __future__ import annotations

import time
from datetime import date, timedelta
from unittest.mock import AsyncMock, patch

import pytest

from src.api.contract_resolver import ContractResolver, ResolvedContract

# Fixed "today" for deterministic tests
_TODAY = date(2026, 2, 23)


def _mock_client() -> AsyncMock:
    """Return a mock TradovateClient with default responses.

    Simulates MGC (Micro Gold) with two maturities:
    - February (G) expiring 2026-02-25 — within the 3-day roll buffer
    - April (J) expiring 2026-04-28 — active front month
    """
    client = AsyncMock()
    client.find_product.return_value = {"id": 318, "name": "MGC"}
    client.get_contract_maturities.return_value = [
        {"id": 900, "isFront": True, "expirationDate": "2026-02-25"},
        {"id": 901, "isFront": False, "expirationDate": "2026-04-28"},
    ]
    client.get_contracts_for_maturity.side_effect = lambda mid: {
        900: [{"id": 3830086, "name": "MGCG6"}],
        901: [{"id": 3830200, "name": "MGCJ6"}],
    }[mid]
    client.find_contract.return_value = {"id": 3830086, "name": "MGCG6"}
    return client


@patch("src.api.contract_resolver.date")
class TestContractResolver:

    def _patch_today(self, mock_date: AsyncMock) -> None:
        """Configure the mock date to return _TODAY."""
        mock_date.today.return_value = _TODAY
        mock_date.fromisoformat = date.fromisoformat
        mock_date.side_effect = lambda *a, **kw: date(*a, **kw)

    @pytest.mark.asyncio
    async def test_resolve_and_cache(self, mock_date):
        """First call resolves from API, second call hits cache."""
        self._patch_today(mock_date)
        client = _mock_client()
        resolver = ContractResolver(client, ttl_seconds=3600)

        name, cid = await resolver.resolve("MGC")
        assert name == "MGCJ6"
        assert cid == 3830200

        # Second call — should hit cache (no additional API calls)
        client.find_product.reset_mock()
        client.get_contract_maturities.reset_mock()

        name2, cid2 = await resolver.resolve("MGC")
        assert name2 == "MGCJ6"
        assert cid2 == 3830200
        client.find_product.assert_not_called()
        client.get_contract_maturities.assert_not_called()

    @pytest.mark.asyncio
    async def test_cache_expires_after_ttl(self, mock_date):
        """After TTL expires, the resolver re-fetches from the API."""
        self._patch_today(mock_date)
        client = _mock_client()
        resolver = ContractResolver(client, ttl_seconds=0.01)  # 10ms TTL

        await resolver.resolve("MGC")

        # Wait for TTL to expire
        time.sleep(0.02)

        # Next call should re-fetch
        client.find_product.reset_mock()
        name, cid = await resolver.resolve("MGC")
        assert name == "MGCJ6"
        client.find_product.assert_called_once_with("MGC")

    @pytest.mark.asyncio
    async def test_check_rollover_detects_change(self, mock_date):
        """check_rollover returns the new contract when it changes."""
        self._patch_today(mock_date)
        client = _mock_client()
        resolver = ContractResolver(client, ttl_seconds=3600)

        # Initial resolve → MGCJ6
        await resolver.resolve("MGC")

        # Now the API returns different maturities (June becomes front)
        client.get_contract_maturities.return_value = [
            {"id": 902, "isFront": True, "expirationDate": "2026-06-25"},
        ]
        client.get_contracts_for_maturity.side_effect = lambda mid: {
            902: [{"id": 3830300, "name": "MGCM6"}],
        }[mid]

        result = await resolver.check_rollover("MGC")
        assert result is not None
        new_name, new_id = result
        assert new_name == "MGCM6"
        assert new_id == 3830300

    @pytest.mark.asyncio
    async def test_check_rollover_returns_none_when_unchanged(self, mock_date):
        """check_rollover returns None when contract is the same."""
        self._patch_today(mock_date)
        client = _mock_client()
        resolver = ContractResolver(client, ttl_seconds=3600)

        await resolver.resolve("MGC")

        result = await resolver.check_rollover("MGC")
        assert result is None

    @pytest.mark.asyncio
    async def test_fallback_when_maturity_lookup_fails(self, mock_date):
        """If maturity lookup fails, falls back to find_contract."""
        self._patch_today(mock_date)
        client = _mock_client()
        client.get_contract_maturities.side_effect = Exception("API error")
        client.find_contract.return_value = {"id": 3830200, "name": "MGCJ6"}

        resolver = ContractResolver(client, ttl_seconds=3600)

        name, cid = await resolver.resolve("MGC")
        assert name == "MGCJ6"
        assert cid == 3830200
        client.find_contract.assert_called_once_with("MGC")

    @pytest.mark.asyncio
    async def test_invalidate_clears_cache(self, mock_date):
        """invalidate() forces re-resolution on next resolve."""
        self._patch_today(mock_date)
        client = _mock_client()
        resolver = ContractResolver(client, ttl_seconds=3600)

        await resolver.resolve("MGC")
        resolver.invalidate("MGC")
        assert resolver.get_cached("MGC") is None

        # Next resolve should call API again
        client.find_product.reset_mock()
        await resolver.resolve("MGC")
        client.find_product.assert_called_once_with("MGC")

    @pytest.mark.asyncio
    async def test_multiple_products_cached_independently(self, mock_date):
        """Different products are cached separately."""
        self._patch_today(mock_date)
        client = AsyncMock()
        # ES and MGC products
        client.find_product.side_effect = lambda name: {
            "ES": {"id": 10, "name": "ES"},
            "MGC": {"id": 318, "name": "MGC"},
        }[name]
        client.get_contract_maturities.side_effect = lambda pid: {
            10: [{"id": 800, "isFront": True, "expirationDate": "2026-03-20"}],
            318: [{"id": 901, "isFront": False, "expirationDate": "2026-04-28"}],
        }[pid]
        client.get_contracts_for_maturity.side_effect = lambda mid: {
            800: [{"id": 5001, "name": "ESH6"}],
            901: [{"id": 3830200, "name": "MGCJ6"}],
        }[mid]

        resolver = ContractResolver(client, ttl_seconds=3600)

        es_name, es_id = await resolver.resolve("ES")
        mgc_name, mgc_id = await resolver.resolve("MGC")

        assert es_name == "ESH6"
        assert es_id == 5001
        assert mgc_name == "MGCJ6"
        assert mgc_id == 3830200

        # Invalidating one doesn't affect the other
        resolver.invalidate("ES")
        assert resolver.get_cached("ES") is None
        assert resolver.get_cached("MGC") is not None

    # ── Date-based resolution tests ──────────────────────────

    @pytest.mark.asyncio
    async def test_date_based_skips_expired_maturity(self, mock_date):
        """Expired maturity with isFront=True is skipped; next maturity picked."""
        self._patch_today(mock_date)
        client = _mock_client()
        # February (isFront=True) expires 2026-02-25, within 3-day buffer of Feb 23
        # April (isFront=False) expires 2026-04-28, well beyond buffer
        resolver = ContractResolver(client, ttl_seconds=3600, roll_buffer_days=3)

        name, cid = await resolver.resolve("MGC")
        # Should skip February (expires in 2 days, < 3-day buffer) and pick April
        assert name == "MGCJ6"
        assert cid == 3830200

    @pytest.mark.asyncio
    async def test_date_based_respects_roll_buffer(self, mock_date):
        """Maturity expiring within roll buffer is skipped."""
        self._patch_today(mock_date)
        client = AsyncMock()
        client.find_product.return_value = {"id": 10, "name": "NQ"}
        # March expires in 4 days (Feb 27), June expires much later
        client.get_contract_maturities.return_value = [
            {"id": 800, "isFront": True, "expirationDate": "2026-02-27"},
            {"id": 801, "isFront": False, "expirationDate": "2026-06-19"},
        ]
        client.get_contracts_for_maturity.side_effect = lambda mid: {
            800: [{"id": 5001, "name": "NQH6"}],
            801: [{"id": 5002, "name": "NQM6"}],
        }[mid]

        # With buffer=5, Feb 27 (4 days away) is within buffer → skip to June
        resolver = ContractResolver(client, ttl_seconds=3600, roll_buffer_days=5)
        name, _ = await resolver.resolve("NQ")
        assert name == "NQM6"

        # With buffer=3, Feb 27 (4 days away) is beyond buffer → pick March
        resolver2 = ContractResolver(client, ttl_seconds=3600, roll_buffer_days=3)
        name2, _ = await resolver2.resolve("NQ")
        assert name2 == "NQH6"

    @pytest.mark.asyncio
    async def test_falls_through_to_is_front_when_no_valid_dates(self, mock_date):
        """When all maturities are expired, falls through to isFront."""
        self._patch_today(mock_date)
        client = AsyncMock()
        client.find_product.return_value = {"id": 318, "name": "MGC"}
        # Both maturities expired
        client.get_contract_maturities.return_value = [
            {"id": 900, "isFront": True, "expirationDate": "2026-01-15"},
            {"id": 901, "isFront": False, "expirationDate": "2026-02-10"},
        ]
        client.get_contracts_for_maturity.side_effect = lambda mid: {
            900: [{"id": 100, "name": "MGCF6"}],
            901: [{"id": 101, "name": "MGCG6"}],
        }[mid]

        resolver = ContractResolver(client, ttl_seconds=3600)
        name, cid = await resolver.resolve("MGC")
        # Should fall through to isFront=True → MGCF6
        assert name == "MGCF6"
        assert cid == 100

    @pytest.mark.asyncio
    async def test_missing_expiration_date_skipped(self, mock_date):
        """Maturity without expirationDate is ignored by date-based strategy."""
        self._patch_today(mock_date)
        client = AsyncMock()
        client.find_product.return_value = {"id": 318, "name": "MGC"}
        client.get_contract_maturities.return_value = [
            {"id": 900, "isFront": True},  # No expirationDate
            {"id": 901, "isFront": False, "expirationDate": "2026-06-25"},
        ]
        client.get_contracts_for_maturity.side_effect = lambda mid: {
            900: [{"id": 100, "name": "MGCG6"}],
            901: [{"id": 200, "name": "MGCM6"}],
        }[mid]

        resolver = ContractResolver(client, ttl_seconds=3600)
        name, cid = await resolver.resolve("MGC")
        # Date-based skips maturity 900 (no date), picks 901 (June)
        assert name == "MGCM6"
        assert cid == 200

    @pytest.mark.asyncio
    async def test_expiration_date_stored_in_resolved_contract(self, mock_date):
        """ResolvedContract includes expiration_date when available."""
        self._patch_today(mock_date)
        client = _mock_client()
        resolver = ContractResolver(client, ttl_seconds=3600)

        await resolver.resolve("MGC")
        cached = resolver.get_cached("MGC")
        assert cached is not None
        assert cached.expiration_date == date(2026, 4, 28)

    @pytest.mark.asyncio
    async def test_zero_roll_buffer_picks_nearest(self, mock_date):
        """With roll_buffer_days=0, picks the nearest non-expired maturity."""
        self._patch_today(mock_date)
        client = _mock_client()
        # Feb 25 is 2 days from today (Feb 23) — with buffer=0 it's still valid
        resolver = ContractResolver(client, ttl_seconds=3600, roll_buffer_days=0)

        name, cid = await resolver.resolve("MGC")
        # Feb 25 > today (Feb 23) so February is picked
        assert name == "MGCG6"
        assert cid == 3830086

    @pytest.mark.asyncio
    async def test_per_call_buffer_overrides_instance_default(self, mock_date):
        """resolve() roll_buffer_days param overrides the instance default."""
        self._patch_today(mock_date)
        client = _mock_client()
        # Instance default is 0 — would pick February (expires Feb 25, 2 days away)
        resolver = ContractResolver(client, ttl_seconds=3600, roll_buffer_days=0)

        # With default buffer=0, picks February
        name, _ = await resolver.resolve("MGC")
        assert name == "MGCG6"

        # Override with buffer=30 at call site — should skip Feb, pick April
        resolver.invalidate("MGC")
        name2, _ = await resolver.resolve("MGC", roll_buffer_days=30)
        assert name2 == "MGCJ6"

    @pytest.mark.asyncio
    async def test_check_rollover_uses_per_call_buffer(self, mock_date):
        """check_rollover() also respects per-call roll_buffer_days."""
        self._patch_today(mock_date)
        client = _mock_client()
        # Start with buffer=0 → resolves to MGCG6 (February)
        resolver = ContractResolver(client, ttl_seconds=3600, roll_buffer_days=0)
        await resolver.resolve("MGC")

        # check_rollover with buffer=30 → should detect MGCJ6 as the new contract
        result = await resolver.check_rollover("MGC", roll_buffer_days=30)
        assert result is not None
        new_name, new_id = result
        assert new_name == "MGCJ6"
        assert new_id == 3830200
