"""Domain data models for the trading bot."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Literal


@dataclass
class ProductInfo:
    product_id: int
    name: str
    tick_size: float
    value_per_point: float
    price_format: int = 0


@dataclass
class ContractInfo:
    contract_id: int
    name: str  # e.g. "ESH6"
    product_name: str  # e.g. "ES"
    product_info: ProductInfo | None = None


@dataclass
class BarData:
    timestamp: datetime
    open: float
    high: float
    low: float
    close: float
    volume: float = 0.0
    up_volume: float = 0.0
    down_volume: float = 0.0


@dataclass
class QuoteData:
    timestamp: datetime
    contract_id: int
    bid: float = 0.0
    bid_size: float = 0.0
    ask: float = 0.0
    ask_size: float = 0.0
    last: float = 0.0
    last_size: float = 0.0
    total_volume: float = 0.0
    high: float = 0.0
    low: float = 0.0
    open: float = 0.0


@dataclass
class PositionRecord:
    position_id: int
    account_id: int
    contract_id: int
    net_pos: int
    net_price: float
    timestamp: datetime


@dataclass
class OrderRecord:
    order_id: int
    account_id: int
    contract_id: int
    action: str  # "Buy" or "Sell"
    order_type: str
    status: str  # ordStatus
    qty: int
    price: float | None = None
    stop_price: float | None = None
    filled_qty: int = 0
    timestamp: datetime = field(default_factory=lambda: datetime.now(tz=None))


@dataclass
class TradeRecord:
    symbol: str
    action: str
    entry_price: float
    qty: int
    entry_time: datetime
    id: int | None = None
    contract_id: int = 0
    exit_price: float | None = None
    pnl: float | None = None
    fees: float = 0.0
    exit_time: datetime | None = None
    entry_order_id: int | None = None
    exit_order_id: int | None = None
    strategy_signal: str = ""
    ai_action: str | None = None
    ai_confidence: float | None = None
    ai_reasoning: str | None = None


@dataclass
class MarketContext:
    symbol: str
    current_price: float
    bid: float
    ask: float
    indicators: dict  # Primary timeframe indicators
    current_position: int  # netPos
    unrealized_pnl: float
    entry_price: float = 0.0  # Current position's net_price (0 if flat)
    position_direction: str = "flat"  # "long", "short", or "flat"
    daily_pnl: float = 0.0
    trades_today: int = 0
    recent_trades: list[dict] = field(default_factory=list)
    # Multi-timeframe indicators: {"1h": {...}, "1d": {...}}
    mtf_indicators: dict[str, dict] = field(default_factory=dict)
    # Raw OHLCV bars with per-bar indicators per timeframe: {"5min": [...], "1h": [...]}
    # Each entry: {"ts", "o", "h", "l", "c", "v", "ema20", "ema50", "sma50", "sma100",
    #              "rsi", "stoch_k", "stoch_d", "vwap", "ha_color"}
    ohlcv_bars: dict[str, list[dict]] = field(default_factory=dict)


@dataclass
class TradeRecommendation:
    action: Literal["buy", "sell", "hold", "close_position"]
    confidence: float
    reasoning: str
    entry_price: float | None = None
    target_price: float | None = None
    stop_price: float | None = None


@dataclass
class TechnicalSignal:
    direction: Literal["buy", "sell", "hold"]
    strength: float  # 0-1
    components: dict[str, float] = field(default_factory=dict)


@dataclass
class FinalSignal:
    action: Literal["buy", "sell", "hold", "close_position"]
    confidence: float
    reasoning: str
    entry_price: float | None = None
    target_price: float | None = None
    stop_price: float | None = None


@dataclass
class RiskCheckResult:
    approved: bool
    reason: str = ""
