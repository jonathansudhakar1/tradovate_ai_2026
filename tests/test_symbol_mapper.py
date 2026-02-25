"""Tests for SymbolMapper."""

from __future__ import annotations

import pytest

from src.api.symbol_mapper import SymbolMapper


class TestTradovateToSchwab:
    def test_es(self):
        assert SymbolMapper.tradovate_to_schwab("ESH6") == "/ESH26"

    def test_nq(self):
        assert SymbolMapper.tradovate_to_schwab("NQM7") == "/NQM27"

    def test_gc(self):
        assert SymbolMapper.tradovate_to_schwab("GCJ6") == "/GCJ26"

    def test_cl(self):
        assert SymbolMapper.tradovate_to_schwab("CLF7") == "/CLF27"


class TestSchwabToTradovate:
    def test_es(self):
        assert SymbolMapper.schwab_to_tradovate("/ESH26") == "ESH6"

    def test_nq(self):
        assert SymbolMapper.schwab_to_tradovate("/NQM27") == "NQM7"

    def test_gc(self):
        assert SymbolMapper.schwab_to_tradovate("/GCJ26") == "GCJ6"


class TestRoundTrip:
    def test_tradovate_roundtrip(self):
        original = "ESH6"
        schwab = SymbolMapper.tradovate_to_schwab(original)
        back = SymbolMapper.schwab_to_tradovate(schwab)
        assert back == original

    def test_schwab_roundtrip(self):
        original = "/NQM27"
        tv = SymbolMapper.schwab_to_tradovate(original)
        back = SymbolMapper.tradovate_to_schwab(tv)
        assert back == original


class TestRegisterAndLookup:
    def test_register_and_get(self):
        mapper = SymbolMapper()
        mapper.register("ES", "ESH6")
        assert mapper.get_tradovate_symbol("ES") == "ESH6"
        assert mapper.get_schwab_symbol("ES") == "/ESH26"

    def test_product_from_schwab(self):
        mapper = SymbolMapper()
        mapper.register("ES", "ESH6")
        assert mapper.product_from_schwab("/ESH26") == "ES"
        assert mapper.product_from_schwab("/NQM27") is None

    def test_product_from_tradovate(self):
        mapper = SymbolMapper()
        mapper.register("ES", "ESH6")
        assert mapper.product_from_tradovate("ESH6") == "ES"
        assert mapper.product_from_tradovate("NQM7") is None

    def test_multiple_products(self):
        mapper = SymbolMapper()
        mapper.register("ES", "ESH6")
        mapper.register("NQ", "NQM7")
        assert mapper.products == ["ES", "NQ"]
        assert mapper.get_schwab_symbol("NQ") == "/NQM27"

    def test_missing_product_returns_none(self):
        mapper = SymbolMapper()
        assert mapper.get_schwab_symbol("MISSING") is None
        assert mapper.get_tradovate_symbol("MISSING") is None

    def test_re_register_overwrites(self):
        mapper = SymbolMapper()
        mapper.register("ES", "ESH6")
        mapper.register("ES", "ESM6")  # Rollover
        assert mapper.get_tradovate_symbol("ES") == "ESM6"
        assert mapper.get_schwab_symbol("ES") == "/ESM26"
