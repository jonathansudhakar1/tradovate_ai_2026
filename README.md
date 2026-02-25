# Tradovate AI Trading Bot

Automated futures day-trading bot that combines technical analysis with Claude AI for trade decisions. Connects to the Tradovate brokerage API for real-time market data and order execution.

## Architecture

```
TradingBot (orchestrator)
├── API Layer
│   ├── AuthManager          OAuth authentication + token renewal
│   ├── TradovateClient      REST API (accounts, contracts, orders)
│   └── WebSockets           Trading sync + market data (quotes, OHLCV bars)
│
├── Strategy Layer
│   ├── IndicatorEngine      EMA, SMA, Bollinger Bands, RSI, StochRSI, VWAP,
│   │                        Heikin-Ashi, volume profile, S/R levels, trendlines
│   ├── StrategyEngine       Technical scoring + AI signal fusion
│   └── AIAdvisor            Claude API structured outputs for trade decisions
│
├── Trading Layer
│   ├── OrderManager         Order placement, bracket orders, limit retries
│   ├── PositionManager      Position tracking, P&L computation
│   └── RiskManager          Daily loss limits, margin checks, cooldowns
│
└── Data Layer
    ├── MarketDataCollector   Multi-timeframe OHLCV bar buffering + CSV cache
    └── Database              SQLite trade history, AI decisions, snapshots
```

### Signal Flow

1. **Market data** arrives via WebSocket (quotes + 5-min chart bars)
2. **On new bar close**, the indicator engine computes technicals across all timeframes (5min, 1h, 1d)
3. **Strategy engine** scores the technical setup; if strong enough, sends enriched context to Claude
4. **Claude** returns a structured recommendation (action, confidence, reasoning, price targets)
5. **Risk manager** validates the trade against daily limits, margin, and consecutive losses
6. **Order manager** places a bracket limit order with retry logic (fallback to market)

## Prerequisites

- Python 3.12+
- [Tradovate](https://www.tradovate.com/) account with API access (demo or live)
- [Anthropic](https://www.anthropic.com/) API key

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Configure

Copy and edit the config file:

```bash
cp config/config.yaml config/my-config.yaml
```

Fill in your credentials:

```yaml
mode: demo  # Start with demo — never go live without thorough testing

tradovate:
  name: "your_username"
  password: "your_password"
  cid: "your_client_id"
  sec: "your_client_secret"

claude:
  api_key: "sk-ant-your-key"

symbols:
  - name: "ESH6"
    product_name: "ES"
    max_position_size: 1
    profit_target_ticks: 8    # 2 points = $100
    stop_loss_ticks: 12       # 3 points = $150
    use_bracket_orders: true
```

### 3. Test API connectivity

```bash
python scripts/test_api.py --config config/my-config.yaml
```

This tests authentication, account info, contracts, positions, and WebSocket connectivity against the demo environment without placing any orders.

### 4. Run

**Foreground (recommended for development):**

```bash
python scripts/run.py start --config config/my-config.yaml
```

**Background daemon:**

```bash
python scripts/run.py start --config config/my-config.yaml --daemon
python scripts/run.py status
python scripts/run.py stop
```

**Docker:**

```bash
docker compose up -d
docker compose logs -f trader
```

## Configuration Reference

### Strategy

| Parameter | Default | Description |
|-----------|---------|-------------|
| `ema_periods` | `[9, 21, 50, 200]` | EMA periods for trend analysis |
| `bollinger_period` | `20` | Bollinger Bands lookback period |
| `bollinger_std` | `2.0` | Bollinger Bands standard deviation multiplier |
| `stoch_rsi_period` | `14` | Stochastic RSI period |
| `bar_interval_minutes` | `5` | Primary timeframe |
| `additional_timeframes` | `{1h: 60, 1d: 1440}` | Higher timeframes for context |
| `ai_confirmation_required` | `true` | Require AI confirmation for trades |
| `ai_only_mode` | `false` | Skip technical scoring, let AI decide from raw data |
| `min_signal_strength` | `0.6` | Minimum technical score to trigger AI evaluation |

### Risk Management

| Parameter | Default | Description |
|-----------|---------|-------------|
| `max_daily_loss` | `500.0` | Maximum dollar loss per day |
| `max_daily_loss_pct` | `null` | Maximum % loss of starting balance |
| `max_positions` | `2` | Maximum concurrent positions |
| `max_orders_per_day` | `50` | Maximum orders per day |
| `max_consecutive_losses` | `5` | Consecutive losses before cooldown |
| `cooldown_after_max_losses_minutes` | `30` | Cooldown duration after hitting loss limit |
| `day_margin_per_contract` | `{}` | Day session margin requirements by product |
| `overnight_margin_per_contract` | `{}` | Overnight margin requirements by product |

### Trading Hours

| Mode | Description |
|------|-------------|
| `us_market` | US equity futures regular session |
| `24h` | Trade around the clock |
| `custom` | Specify `custom_start` / `custom_end` in HH:MM UTC |

### Order Execution

| Parameter | Default | Description |
|-----------|---------|-------------|
| `limit_order_max_retries` | `3` | Limit order retry attempts |
| `limit_order_retry_delay_seconds` | `5` | Delay between retries |
| `limit_order_price_adjust_ticks` | `1` | Price adjustment per retry |
| `limit_order_fallback_to_market` | `true` | Fall back to market after all retries fail |

## Technical Indicators

The bot computes the following indicators across all timeframes:

- **EMAs** (9, 21, 50, 200) with trend alignment detection
- **SMAs** (50, 100) for longer-term context
- **Bollinger Bands** (20-period, 2 std) with bandwidth and price position
- **RSI** (14-period) with overbought/oversold zones
- **Stochastic RSI** (K/D with crossover detection)
- **VWAP** (running volume-weighted average price)
- **Heikin-Ashi** candles with color streak tracking
- **Volume Profile** (20-bin distribution with POC)
- **Support/Resistance** levels (swing point clustering)
- **Trendlines** (automated detection from swing points)

## Project Structure

```
src/
├── main.py                 TradingBot orchestrator
├── config.py               Pydantic configuration models
├── api/
│   ├── auth.py             OAuth authentication
│   ├── client.py           REST API wrapper
│   └── websocket.py        WebSocket clients (trading + market data)
├── data/
│   ├── models.py           Data models (BarData, QuoteData, TradeRecord, etc.)
│   ├── database.py         SQLite persistence
│   └── market_data.py      Multi-timeframe bar buffering
├── strategy/
│   ├── engine.py           Technical scoring + AI signal fusion
│   ├── indicators.py       Technical indicator computations
│   ├── ai_advisor.py       Claude API integration
│   └── skill.md            AI system prompt (analysis framework)
├── trading/
│   ├── order_manager.py    Order lifecycle management
│   ├── position_manager.py Position and P&L tracking
│   └── risk_manager.py     Pre-trade risk validation
└── utils/
    └── logging.py          Structured JSON logging (structlog)

scripts/
├── run.py                  CLI: start/stop/status (with daemon mode)
└── test_api.py             API integration test suite

tests/                      159 unit tests
```

## Testing

```bash
# Run all tests
python -m pytest tests/ -v

# Run specific test module
python -m pytest tests/test_indicators.py -v

# Run with coverage
python -m pytest tests/ --cov=src
```

## Docker

The Dockerfile uses a multi-stage build with a non-root user for security:

```bash
# Build and start
docker compose up -d

# View logs
docker compose logs -f trader

# Check health
docker compose ps

# Stop
docker compose down
```

Data and logs persist in Docker volumes (`trader-data`, `trader-logs`).

## Logging

Structured JSON logging via structlog. Logs go to both stdout and a rotating file (`trader.jsonl`, 50MB max, 10 backups).

```bash
# When running locally
tail -f logs/trader.jsonl | python -m json.tool

# In Docker
docker compose logs -f trader
```
