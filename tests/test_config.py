"""Tests for configuration loading and validation."""

import os
import tempfile

import pytest
import yaml

from src.config import (
    AppConfig,
    SchwabCredentials,
    SymbolConfig,
    TradingHoursConfig,
    load_config,
)


def _minimal_config() -> dict:
    """Return a minimal valid config dict."""
    return {
        "mode": "demo",
        "tradovate": {
            "name": "testuser",
            "password": "testpass",
            "cid": "8",
            "sec": "testsecret",
        },
        "claude": {
            "api_key": "sk-ant-test",
        },
        "symbols": [
            {
                "product_name": "ES",
            }
        ],
    }


class TestAppConfig:
    def test_minimal_config(self):
        cfg = AppConfig(**_minimal_config())
        assert cfg.mode == "demo"
        assert cfg.base_url == "https://demo.tradovateapi.com/v1"
        assert cfg.ws_url == "wss://demo.tradovateapi.com/v1/websocket"
        assert cfg.md_ws_url == "wss://md.tradovateapi.com/v1/websocket"
        assert len(cfg.symbols) == 1
        assert cfg.symbols[0].product_name == "ES"
        assert cfg.symbols[0].name == ""  # Empty until resolved at runtime

    def test_live_mode_urls(self):
        data = _minimal_config()
        data["mode"] = "live"
        cfg = AppConfig(**data)
        assert cfg.base_url == "https://live.tradovateapi.com/v1"
        assert cfg.ws_url == "wss://live.tradovateapi.com/v1/websocket"

    def test_defaults_applied(self):
        cfg = AppConfig(**_minimal_config())
        assert cfg.strategy.ema_periods == [9, 21, 50, 200]
        assert cfg.strategy.stoch_rsi_period == 14
        assert cfg.strategy.min_signal_strength == 0.6
        assert cfg.risk.max_daily_loss == 500.0
        assert cfg.risk.max_positions == 2
        assert cfg.trading_hours.mode == "us_market"
        assert cfg.log_level == "INFO"

    def test_invalid_mode_rejected(self):
        data = _minimal_config()
        data["mode"] = "paper"
        with pytest.raises(Exception):
            AppConfig(**data)

    def test_missing_credentials_rejected(self):
        data = _minimal_config()
        del data["tradovate"]["name"]
        with pytest.raises(Exception):
            AppConfig(**data)

    def test_multiple_symbols(self):
        data = _minimal_config()
        data["symbols"].append(
            {"product_name": "NQ", "max_position_size": 2}
        )
        cfg = AppConfig(**data)
        assert len(cfg.symbols) == 2
        assert cfg.symbols[1].max_position_size == 2

    def test_contract_resolve_ttl_default(self):
        cfg = AppConfig(**_minimal_config())
        assert cfg.contract_resolve_ttl_hours == 24

    def test_market_data_provider_default(self):
        cfg = AppConfig(**_minimal_config())
        assert cfg.market_data_provider == "tradovate"

    def test_schwab_provider_requires_schwab_config(self):
        data = _minimal_config()
        data["market_data_provider"] = "schwab"
        with pytest.raises(Exception):
            AppConfig(**data)

    def test_schwab_provider_with_config(self):
        data = _minimal_config()
        data["market_data_provider"] = "schwab"
        data["schwab"] = {
            "app_key": "test_key",
            "app_secret": "test_secret",
        }
        cfg = AppConfig(**data)
        assert cfg.market_data_provider == "schwab"
        assert cfg.schwab is not None
        assert cfg.schwab.app_key == "test_key"

    def test_schwab_config_without_provider(self):
        """Schwab config is optional when provider is tradovate."""
        data = _minimal_config()
        data["schwab"] = {
            "app_key": "test_key",
            "app_secret": "test_secret",
        }
        cfg = AppConfig(**data)
        assert cfg.market_data_provider == "tradovate"
        assert cfg.schwab is not None

    def test_schwab_credentials_defaults(self):
        creds = SchwabCredentials(app_key="k", app_secret="s")
        assert creds.callback_url == "https://127.0.0.1:8182/"
        assert creds.token_path == "~/.sch/token.json"
        assert creds.account_number == ""


class TestSymbolConfig:
    def test_defaults(self):
        s = SymbolConfig(product_name="ES")
        assert s.name == ""  # Resolved at runtime
        assert s.max_position_size == 1
        assert s.profit_target_ticks == 8
        assert s.stop_loss_ticks == 12
        assert s.use_bracket_orders is True
        assert s.allocation_pct == 100.0

    def test_product_name_required(self):
        with pytest.raises(Exception):
            SymbolConfig()


class TestTradingHoursConfig:
    def test_us_market_no_custom_needed(self):
        cfg = TradingHoursConfig(mode="us_market")
        assert cfg.custom_start is None

    def test_custom_requires_start_end(self):
        with pytest.raises(Exception):
            TradingHoursConfig(mode="custom")

    def test_custom_valid(self):
        cfg = TradingHoursConfig(
            mode="custom", custom_start="14:30", custom_end="21:00"
        )
        assert cfg.custom_start == "14:30"


class TestLoadConfig:
    def test_load_from_yaml(self):
        data = _minimal_config()
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".yaml", delete=False
        ) as f:
            yaml.dump(data, f)
            f.flush()
            cfg = load_config(f.name)
        os.unlink(f.name)
        assert cfg.mode == "demo"
        assert cfg.symbols[0].product_name == "ES"

    def test_load_invalid_yaml_raises(self):
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".yaml", delete=False
        ) as f:
            f.write("not: valid: yaml: [")
            f.flush()
            with pytest.raises(Exception):
                load_config(f.name)
        os.unlink(f.name)
