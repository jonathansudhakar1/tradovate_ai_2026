"""Configuration loading and validation using Pydantic."""

from __future__ import annotations

from typing import Literal
from uuid import uuid4

import yaml
from pydantic import BaseModel, Field, SecretStr, model_validator


class TradovateCredentials(BaseModel):
    name: str
    password: SecretStr
    app_id: str = "TradovateAITrader"
    app_version: str = "1.0"
    cid: str
    sec: SecretStr
    device_id: str = Field(default_factory=lambda: str(uuid4()))


class ClaudeConfig(BaseModel):
    api_key: SecretStr
    model: str = "claude-sonnet-4-5-20250929"
    max_tokens: int = 1024
    temperature: float = 0.3


class GeminiConfig(BaseModel):
    api_key: SecretStr
    model: str = "gemini-2.5-flash"
    max_tokens: int = 1024
    temperature: float = 0.3


class SymbolConfig(BaseModel):
    product_name: str  # e.g. "ES", "GC", "NQ"
    name: str = ""  # Resolved at runtime to front-month contract (e.g. "ESH6")
    max_position_size: int = 1
    profit_target_ticks: int = 8
    stop_loss_ticks: int = 12
    use_bracket_orders: bool = True
    allocation_pct: float = 100.0
    contract_roll_buffer_days: int | None = None  # Override global default per symbol


class StrategyConfig(BaseModel):
    ema_periods: list[int] = [9, 21, 50, 200]
    stoch_rsi_period: int = 14
    stoch_rsi_k: int = 3
    stoch_rsi_d: int = 3
    heikin_ashi_lookback: int = 5
    bollinger_period: int = 20
    bollinger_std: float = 2.0
    sr_lookback_bars: int = 200
    sr_touch_threshold: int = 3
    trendline_lookback_bars: int = 100
    trendline_min_touches: int = 2
    ai_confirmation_required: bool = True
    ai_only_mode: bool = False  # If True, skip technical scoring gate; AI decides from raw data
    ai_min_confidence: float = 0.7  # Min AI confidence to override tech hold when ai_confirmation_required
    min_signal_strength: float = 0.6
    bar_interval_minutes: int = 5
    # Run AI evaluation every N primary bars (e.g. 3 = every 15min with 5min bars)
    ai_eval_interval_bars: int = 1
    # Additional timeframes for multi-timeframe analysis (sent to AI)
    additional_timeframes: dict[str, int] = {"1h": 60, "1d": 1440}
    # Limit order retry settings
    limit_order_max_retries: int = 3
    limit_order_retry_delay_seconds: int = 5
    limit_order_price_adjust_ticks: int = 1
    limit_order_fallback_to_market: bool = True
    # Coalescing window for concurrent AI evaluations (seconds)
    ai_eval_coalesce_seconds: float = 5.0


class TradingHoursConfig(BaseModel):
    mode: Literal["us_market", "24h", "custom"] = "us_market"
    custom_start: str | None = None  # "HH:MM" in local timezone (see timezone field)
    custom_end: str | None = None    # "HH:MM" in local timezone (see timezone field)
    timezone: str = "US/Eastern"     # IANA timezone for custom_start/custom_end
    no_trade_before_minutes: int = 5
    no_new_entries_before_close_minutes: int = 15
    flatten_before_close_minutes: int = 5

    @model_validator(mode="after")
    def validate_custom(self) -> TradingHoursConfig:
        if self.mode == "custom":
            if not self.custom_start or not self.custom_end:
                raise ValueError(
                    "custom_start and custom_end required when mode is 'custom'"
                )
        if self.no_new_entries_before_close_minutes < self.flatten_before_close_minutes:
            raise ValueError(
                "no_new_entries_before_close_minutes must be >= flatten_before_close_minutes"
            )
        return self


class SchwabCredentials(BaseModel):
    app_key: str
    app_secret: SecretStr
    callback_url: str = "https://127.0.0.1:8182/"
    token_path: str = "~/.sch/token.json"
    account_number: str = ""


class RiskConfig(BaseModel):
    max_daily_loss: float = 500.0
    max_daily_loss_pct: float | None = None
    max_positions: int = 2
    max_orders_per_day: int = 50
    max_consecutive_losses: int = 5
    cooldown_after_max_losses_minutes: int = 30
    day_margin_per_contract: dict[str, float] = {}
    overnight_margin_per_contract: dict[str, float] = {}


# URL constants
DEMO_REST_URL = "https://demo.tradovateapi.com/v1"
LIVE_REST_URL = "https://live.tradovateapi.com/v1"
DEMO_WS_URL = "wss://demo.tradovateapi.com/v1/websocket"
LIVE_WS_URL = "wss://live.tradovateapi.com/v1/websocket"
MD_WS_URL = "wss://md.tradovateapi.com/v1/websocket"


class AppConfig(BaseModel):
    mode: Literal["demo", "live"] = "demo"
    md_auth_mode: Literal["auto", "live"] = "auto"
    market_data_provider: Literal["tradovate", "schwab"] = "tradovate"
    ai_provider: Literal["claude", "gemini"] = "claude"
    tradovate: TradovateCredentials
    claude: ClaudeConfig | None = None
    gemini: GeminiConfig | None = None
    schwab: SchwabCredentials | None = None
    symbols: list[SymbolConfig]
    strategy: StrategyConfig = StrategyConfig()
    trading_hours: TradingHoursConfig = TradingHoursConfig()
    risk: RiskConfig = RiskConfig()
    log_level: str = "INFO"
    health_file: str = "./app/data/health.lock"
    data_dir: str = "./app/data"
    log_dir: str = "./app/logs"
    contract_resolve_ttl_hours: int = 24
    contract_roll_buffer_days: int = 3  # Days before expiration to roll to next contract
    pushover_token: str | None = None
    pushover_user: str | None = None
    brave_api_key: str | None = None
    include_search_context: bool = False

    @model_validator(mode="after")
    def validate_providers(self) -> AppConfig:
        if self.market_data_provider == "schwab" and self.schwab is None:
            raise ValueError(
                "schwab config section is required when market_data_provider is 'schwab'"
            )
        if self.ai_provider == "claude" and self.claude is None:
            raise ValueError(
                "claude config section is required when ai_provider is 'claude'"
            )
        if self.ai_provider == "gemini" and self.gemini is None:
            raise ValueError(
                "gemini config section is required when ai_provider is 'gemini'"
            )
        return self

    @property
    def base_url(self) -> str:
        return LIVE_REST_URL if self.mode == "live" else DEMO_REST_URL

    @property
    def ws_url(self) -> str:
        return LIVE_WS_URL if self.mode == "live" else DEMO_WS_URL

    @property
    def md_ws_url(self) -> str:
        return MD_WS_URL

    @property
    def live_base_url(self) -> str:
        """Live REST URL — used for dual-auth when md_auth_mode is 'live'."""
        return LIVE_REST_URL


def load_config(path: str) -> AppConfig:
    """Load and validate configuration from a YAML file."""
    with open(path) as f:
        raw = yaml.safe_load(f)
    return AppConfig(**raw)
