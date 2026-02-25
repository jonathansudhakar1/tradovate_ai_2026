"""Brave Search LLM Context API integration with file-based caching."""

from __future__ import annotations

import json
import os
from datetime import UTC, datetime, timezone, timedelta

import aiohttp

from src.utils.logging import get_logger

log = get_logger("trader.search")

BRAVE_LLM_CONTEXT_URL = "https://api.search.brave.com/res/v1/llm/context"

# Map product names to (search_symbol, display_name).
# Micro futures share results with their standard/mini counterpart.
PRODUCT_SEARCH_MAP: dict[str, tuple[str, str]] = {
    # Gold
    "MGC": ("GC", "GOLD"),
    "GC": ("GC", "GOLD"),
    # Nasdaq
    "MNQ": ("NQ", "NASDAQ"),
    "NQ": ("NQ", "NASDAQ"),
    # S&P 500
    "MES": ("ES", "S&P 500"),
    "ES": ("ES", "S&P 500"),
    # Crude Oil
    "MCL": ("CL", "CRUDE OIL"),
    "CL": ("CL", "CRUDE OIL"),
    # Dow
    "MYM": ("YM", "DOW"),
    "YM": ("YM", "DOW"),
    # Russell 2000
    "M2K": ("RTY", "RUSSELL 2000"),
    "RTY": ("RTY", "RUSSELL 2000"),
    # Silver
    "SIL": ("SI", "SILVER"),
    "SI": ("SI", "SILVER"),
    # Platinum
    "PL": ("PL", "PLATINUM"),
    # Copper
    "HG": ("HG", "COPPER"),
    # Natural Gas
    "NG": ("NG", "NATURAL GAS"),
    # US Treasury Bonds
    "ZB": ("ZB", "US TREASURY BONDS"),
}


def _product_from_symbol(symbol: str) -> str:
    """Extract product name from a resolved contract symbol.

    e.g. 'MGCJ6' → 'MGC', 'ESH6' → 'ES', 'MNQH6' → 'MNQ'
    """
    # Contract symbols end with month-code (1 char) + year digit(s)
    # Strip the last 2 characters (month + single-digit year)
    return symbol[:-2] if len(symbol) > 2 else symbol


def _resolve_search_info(product_name: str) -> tuple[str, str]:
    """Map a product name to (search_symbol, display_name).

    Micro futures are mapped to their standard counterpart so they
    share the same search cache.
    """
    if product_name in PRODUCT_SEARCH_MAP:
        return PRODUCT_SEARCH_MAP[product_name]
    # Unknown product — use as-is
    return (product_name, product_name)


class BraveSearchProvider:
    """Fetches market news context via Brave Search LLM Context API.

    Results are cached to disk for ``cache_ttl_seconds`` (default 1 hour).
    Micro and standard futures share the same cache key.
    All errors are caught internally — search must never disrupt trading.
    """

    def __init__(
        self,
        api_key: str,
        cache_dir: str,
        cache_ttl_seconds: int = 3600,
    ) -> None:
        self._api_key = api_key
        self._cache_dir = os.path.join(cache_dir, "search_cache")
        self._cache_ttl = cache_ttl_seconds
        self._session: aiohttp.ClientSession | None = None

        os.makedirs(self._cache_dir, exist_ok=True)

    # ── Public API ────────────────────────────────────────────

    async def get_context(self, symbol: str) -> str:
        """Return market news context for *symbol*, from cache or Brave API.

        Returns an empty string on any error (never raises).
        """
        try:
            product = _product_from_symbol(symbol)
            search_symbol, display_name = _resolve_search_info(product)

            # Check cache
            cached = self._read_cache(search_symbol)
            if cached is not None:
                log.debug(
                    "search_cache_hit",
                    symbol=symbol,
                    search_symbol=search_symbol,
                )
                return cached

            # Fetch from Brave API
            est = timezone(timedelta(hours=-5))
            now_est = datetime.now(est).strftime("%B %d, %Y %I:%M %p EST")
            query = (
                f"Give me the latest news about the stock market as of {now_est}, "
                f"specifically about {display_name} ({search_symbol})"
            )
            context = await self._fetch(query)

            if context:
                self._write_cache(search_symbol, query, context)
                log.info(
                    "search_context_fetched",
                    symbol=symbol,
                    search_symbol=search_symbol,
                    length=len(context),
                )

            return context

        except Exception as e:
            log.warning("search_context_error", symbol=symbol, error=str(e))
            return ""

    async def close(self) -> None:
        """Close the underlying HTTP session."""
        if self._session:
            await self._session.close()
            self._session = None

    # ── Brave API ─────────────────────────────────────────────

    async def _fetch(self, query: str) -> str:
        """Call Brave LLM Context API and return formatted text."""
        if self._session is None:
            self._session = aiohttp.ClientSession()

        params = {
            "q": query,
            "maximum_number_of_tokens": 1500,
        }
        headers = {
            "X-Subscription-Token": self._api_key,
            "Accept": "application/json",
        }

        async with self._session.get(
            BRAVE_LLM_CONTEXT_URL, params=params, headers=headers
        ) as resp:
            if resp.status != 200:
                body = await resp.text()
                log.warning(
                    "brave_api_error",
                    status=resp.status,
                    body=body[:200],
                )
                return ""

            data = await resp.json()
            return self._format_response(data)

    @staticmethod
    def _format_response(data: dict) -> str:
        """Extract and format grounding results into a readable text block."""
        lines: list[str] = []
        lines.append("=" * 60)
        lines.append("MARKET NEWS & CONTEXT")
        lines.append("=" * 60)

        grounding = data.get("grounding", {})
        generic = grounding.get("generic", [])

        if not generic:
            return ""

        for item in generic:
            title = item.get("title", "")
            snippets = item.get("snippets", [])
            if not snippets:
                continue

            if title:
                lines.append("")
                lines.append(f"[{title}]")
            for snippet in snippets:
                lines.append(snippet)

        # Only return if we actually got content
        if len(lines) <= 3:  # Just the header lines
            return ""

        return "\n".join(lines)

    # ── File-based cache ──────────────────────────────────────

    def _cache_path(self, search_symbol: str) -> str:
        return os.path.join(self._cache_dir, f"{search_symbol}.json")

    def _read_cache(self, search_symbol: str) -> str | None:
        """Read cache file. Returns context string if valid, None if stale/missing."""
        path = self._cache_path(search_symbol)
        try:
            with open(path) as f:
                entry = json.load(f)

            ts = datetime.fromisoformat(entry["timestamp"])
            age = (datetime.now(UTC) - ts).total_seconds()
            if age < self._cache_ttl:
                return entry.get("context", "")
        except (FileNotFoundError, json.JSONDecodeError, KeyError, ValueError):
            pass
        return None

    def _write_cache(self, search_symbol: str, query: str, context: str) -> None:
        """Write context to cache file with current timestamp."""
        path = self._cache_path(search_symbol)
        try:
            entry = {
                "timestamp": datetime.now(UTC).isoformat(),
                "query": query,
                "context": context,
            }
            with open(path, "w") as f:
                json.dump(entry, f)
        except Exception as e:
            log.warning("search_cache_write_failed", error=str(e))
