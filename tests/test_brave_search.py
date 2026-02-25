"""Tests for Brave Search LLM Context integration."""

from __future__ import annotations

import json
import os
import tempfile
from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.utils.brave_search import (
    BraveSearchProvider,
    _product_from_symbol,
    _resolve_search_info,
)


class TestSymbolMapping:

    def test_product_from_symbol(self):
        """Strips the last 2 chars (month code + year digit)."""
        assert _product_from_symbol("MGCJ6") == "MGC"
        assert _product_from_symbol("ESH6") == "ES"
        assert _product_from_symbol("MNQH6") == "MNQ"
        assert _product_from_symbol("GCJ6") == "GC"

    def test_micro_maps_to_mini(self):
        """Micro futures map to their standard/mini counterpart."""
        assert _resolve_search_info("MGC") == ("GC", "GOLD")
        assert _resolve_search_info("MNQ") == ("NQ", "NASDAQ")
        assert _resolve_search_info("MES") == ("ES", "S&P 500")
        assert _resolve_search_info("MCL") == ("CL", "CRUDE OIL")

    def test_standard_maps_to_self(self):
        """Standard symbols map to themselves."""
        assert _resolve_search_info("GC") == ("GC", "GOLD")
        assert _resolve_search_info("NQ") == ("NQ", "NASDAQ")
        assert _resolve_search_info("ES") == ("ES", "S&P 500")

    def test_unknown_product_uses_raw_name(self):
        """Unknown product name is used as both search symbol and display name."""
        assert _resolve_search_info("UNKNOWN") == ("UNKNOWN", "UNKNOWN")


class TestCaching:

    def _make_provider(self, tmpdir: str) -> BraveSearchProvider:
        return BraveSearchProvider(
            api_key="test-key",
            cache_dir=tmpdir,
            cache_ttl_seconds=3600,
        )

    @pytest.mark.asyncio
    async def test_cache_hit_returns_cached(self):
        """Valid cache file is returned without API call."""
        tmpdir = tempfile.mkdtemp()
        provider = self._make_provider(tmpdir)

        # Write a valid cache file
        cache_dir = os.path.join(tmpdir, "search_cache")
        os.makedirs(cache_dir, exist_ok=True)
        cache_file = os.path.join(cache_dir, "GC.json")
        with open(cache_file, "w") as f:
            json.dump(
                {
                    "timestamp": datetime.now(UTC).isoformat(),
                    "query": "test query",
                    "context": "cached news about gold",
                },
                f,
            )

        # Should return cached content without calling _fetch
        with patch.object(provider, "_fetch", new_callable=AsyncMock) as mock_fetch:
            result = await provider.get_context("MGCJ6")

            assert result == "cached news about gold"
            mock_fetch.assert_not_called()

    @pytest.mark.asyncio
    async def test_cache_expired_fetches_new(self):
        """Stale cache triggers a fresh API fetch."""
        tmpdir = tempfile.mkdtemp()
        provider = self._make_provider(tmpdir)

        # Write an expired cache file (2 hours old)
        cache_dir = os.path.join(tmpdir, "search_cache")
        os.makedirs(cache_dir, exist_ok=True)
        cache_file = os.path.join(cache_dir, "GC.json")
        old_ts = datetime.now(UTC) - timedelta(hours=2)
        with open(cache_file, "w") as f:
            json.dump(
                {
                    "timestamp": old_ts.isoformat(),
                    "query": "old query",
                    "context": "stale content",
                },
                f,
            )

        with patch.object(
            provider, "_fetch", new_callable=AsyncMock, return_value="fresh news"
        ) as mock_fetch:
            result = await provider.get_context("MGCJ6")

            assert result == "fresh news"
            mock_fetch.assert_called_once()

    @pytest.mark.asyncio
    async def test_shared_cache_micro_and_mini(self):
        """MGC and GC read/write the same cache file (keyed by 'GC')."""
        tmpdir = tempfile.mkdtemp()
        provider = self._make_provider(tmpdir)

        # Fetch for MGC writes to GC.json
        with patch.object(
            provider, "_fetch", new_callable=AsyncMock, return_value="gold news"
        ):
            result1 = await provider.get_context("MGCJ6")
            assert result1 == "gold news"

        # GC should hit the same cache
        with patch.object(provider, "_fetch", new_callable=AsyncMock) as mock_fetch:
            result2 = await provider.get_context("GCJ6")
            assert result2 == "gold news"
            mock_fetch.assert_not_called()

    @pytest.mark.asyncio
    async def test_cache_miss_fetches_and_writes(self):
        """Cache miss triggers fetch and writes result to cache file."""
        tmpdir = tempfile.mkdtemp()
        provider = self._make_provider(tmpdir)

        with patch.object(
            provider, "_fetch", new_callable=AsyncMock, return_value="new content"
        ):
            result = await provider.get_context("ESH6")
            assert result == "new content"

        # Verify cache file was written
        cache_file = os.path.join(tmpdir, "search_cache", "ES.json")
        assert os.path.exists(cache_file)
        with open(cache_file) as f:
            entry = json.load(f)
        assert entry["context"] == "new content"
        assert "timestamp" in entry


class TestFetch:

    @pytest.mark.asyncio
    async def test_api_error_returns_empty_string(self):
        """HTTP error from Brave API returns empty string, doesn't raise."""
        tmpdir = tempfile.mkdtemp()
        provider = BraveSearchProvider(
            api_key="test-key", cache_dir=tmpdir
        )

        mock_resp = AsyncMock()
        mock_resp.status = 403
        mock_resp.text = AsyncMock(return_value="Forbidden")

        # Build a proper async context manager mock
        mock_ctx = AsyncMock()
        mock_ctx.__aenter__.return_value = mock_resp
        mock_ctx.__aexit__.return_value = False

        mock_session = MagicMock()
        mock_session.get.return_value = mock_ctx
        provider._session = mock_session

        result = await provider._fetch("test query")
        assert result == ""

    @pytest.mark.asyncio
    async def test_network_error_returns_empty(self):
        """Network exception is caught in get_context, returns empty string."""
        tmpdir = tempfile.mkdtemp()
        provider = BraveSearchProvider(
            api_key="test-key", cache_dir=tmpdir
        )

        mock_session = AsyncMock()
        mock_session.get.side_effect = Exception("Connection refused")
        provider._session = mock_session

        result = await provider.get_context("MGCJ6")
        assert result == ""


class TestResponseFormatting:

    def test_format_response_with_results(self):
        """Formats grounding results into a readable text block."""
        data = {
            "grounding": {
                "generic": [
                    {
                        "url": "https://example.com/gold-news",
                        "title": "Gold Hits Record High",
                        "snippets": [
                            "Gold prices surged to $2,100 per ounce.",
                            "Analysts expect further gains amid inflation.",
                        ],
                    },
                    {
                        "url": "https://example.com/fed",
                        "title": "Fed Holds Rates Steady",
                        "snippets": [
                            "The Federal Reserve maintained rates.",
                        ],
                    },
                ]
            }
        }

        result = BraveSearchProvider._format_response(data)
        assert "MARKET NEWS & CONTEXT" in result
        assert "Gold Hits Record High" in result
        assert "Gold prices surged" in result
        assert "Fed Holds Rates Steady" in result

    def test_format_response_empty_results(self):
        """Empty grounding returns empty string."""
        data = {"grounding": {"generic": []}}
        result = BraveSearchProvider._format_response(data)
        assert result == ""

    def test_format_response_no_snippets(self):
        """Items without snippets are skipped."""
        data = {
            "grounding": {
                "generic": [
                    {"url": "https://example.com", "title": "No Snippets", "snippets": []},
                ]
            }
        }
        result = BraveSearchProvider._format_response(data)
        assert result == ""


class TestClose:

    @pytest.mark.asyncio
    async def test_close_with_session(self):
        """close() closes the aiohttp session."""
        tmpdir = tempfile.mkdtemp()
        provider = BraveSearchProvider(
            api_key="test-key", cache_dir=tmpdir
        )
        mock_session = AsyncMock()
        provider._session = mock_session

        await provider.close()

        mock_session.close.assert_called_once()
        assert provider._session is None

    @pytest.mark.asyncio
    async def test_close_without_session(self):
        """close() is safe when no session exists."""
        tmpdir = tempfile.mkdtemp()
        provider = BraveSearchProvider(
            api_key="test-key", cache_dir=tmpdir
        )
        await provider.close()  # Should not raise


class TestEnrichPrompt:

    @staticmethod
    def _make_advisor(search_provider):
        """Create a concrete subclass of BaseAIAdvisor for testing shared methods."""
        from src.data.models import MarketContext, TradeRecommendation
        from src.strategy.base_advisor import BaseAIAdvisor

        class _TestAdvisor(BaseAIAdvisor):
            @property
            def model_name(self) -> str:
                return "test-model"

            async def get_trade_recommendation(self, context: MarketContext) -> TradeRecommendation:
                raise NotImplementedError

        advisor = _TestAdvisor.__new__(_TestAdvisor)
        advisor._search = search_provider
        return advisor

    @pytest.mark.asyncio
    async def test_enrich_appends_news(self):
        """_enrich_prompt_with_news appends search results to prompt."""
        mock_search = AsyncMock()
        mock_search.get_context = AsyncMock(return_value="NEWS CONTENT")

        advisor = self._make_advisor(mock_search)

        result = await advisor._enrich_prompt_with_news("original prompt", "MGCJ6")
        assert result == "original prompt\n\nNEWS CONTENT"

    @pytest.mark.asyncio
    async def test_enrich_noop_without_provider(self):
        """Without search provider, prompt is returned unchanged."""
        advisor = self._make_advisor(None)

        result = await advisor._enrich_prompt_with_news("original prompt", "MGCJ6")
        assert result == "original prompt"

    @pytest.mark.asyncio
    async def test_enrich_handles_error(self):
        """Search error doesn't affect the prompt."""
        mock_search = AsyncMock()
        mock_search.get_context = AsyncMock(side_effect=Exception("API down"))

        advisor = self._make_advisor(mock_search)

        result = await advisor._enrich_prompt_with_news("original prompt", "MGCJ6")
        assert result == "original prompt"

    @pytest.mark.asyncio
    async def test_enrich_empty_news_returns_original(self):
        """Empty search results don't modify the prompt."""
        mock_search = AsyncMock()
        mock_search.get_context = AsyncMock(return_value="")

        advisor = self._make_advisor(None)
        advisor._search = mock_search

        result = await advisor._enrich_prompt_with_news("original prompt", "MGCJ6")
        assert result == "original prompt"
