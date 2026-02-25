"""Bidirectional symbol mapping between Tradovate and Schwab formats.

Tradovate: ESH6   (root + month_code + last_digit_of_year)
Schwab:    /ESH26  (slash + root + month_code + two_digit_year)
"""

from __future__ import annotations


MONTH_CODES = "FGHJKMNQUVXZ"


class SymbolMapper:
    """Maps symbols between provider formats and canonical product names."""

    def __init__(self) -> None:
        self._mappings: dict[str, dict[str, str]] = {}

    def register(self, product_name: str, tradovate_symbol: str) -> None:
        """Register a resolved Tradovate symbol and compute the Schwab equivalent."""
        schwab_symbol = self.tradovate_to_schwab(tradovate_symbol)
        self._mappings[product_name] = {
            "tradovate": tradovate_symbol,
            "schwab": schwab_symbol,
        }

    @staticmethod
    def tradovate_to_schwab(tv_symbol: str) -> str:
        """Convert Tradovate symbol to Schwab format.

        'ESH6' -> '/ESH26', 'NQM7' -> '/NQM27'
        """
        root = tv_symbol[:-2]
        month_code = tv_symbol[-2]
        year_digit = tv_symbol[-1]
        year_2digit = f"2{year_digit}"
        return f"/{root}{month_code}{year_2digit}"

    @staticmethod
    def schwab_to_tradovate(sch_symbol: str) -> str:
        """Convert Schwab symbol to Tradovate format.

        '/ESH26' -> 'ESH6', '/NQM27' -> 'NQM7'
        """
        without_slash = sch_symbol.lstrip("/")
        root = without_slash[:-3]
        month_code = without_slash[-3]
        year_digit = without_slash[-1]
        return f"{root}{month_code}{year_digit}"

    def get_schwab_symbol(self, product_name: str) -> str | None:
        """Get Schwab symbol for a product (e.g. 'ES' -> '/ESH26').

        Returns None if product is not registered.
        """
        entry = self._mappings.get(product_name)
        if entry is None:
            return None
        return entry["schwab"]

    def get_tradovate_symbol(self, product_name: str) -> str | None:
        """Get Tradovate symbol for a product (e.g. 'ES' -> 'ESH6').

        Returns None if product is not registered.
        """
        entry = self._mappings.get(product_name)
        if entry is None:
            return None
        return entry["tradovate"]

    def product_from_schwab(self, schwab_symbol: str) -> str | None:
        """Reverse-lookup product name from Schwab symbol."""
        for product, syms in self._mappings.items():
            if syms["schwab"] == schwab_symbol:
                return product
        return None

    def product_from_tradovate(self, tradovate_symbol: str) -> str | None:
        """Reverse-lookup product name from Tradovate symbol."""
        for product, syms in self._mappings.items():
            if syms["tradovate"] == tradovate_symbol:
                return product
        return None

    @property
    def products(self) -> list[str]:
        """All registered product names."""
        return list(self._mappings.keys())
