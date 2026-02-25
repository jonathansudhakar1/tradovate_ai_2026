---
name: futures-day-trade-advisor
description: Analyze multi-timeframe futures market data (5min, 1h, 1d) with technical indicators, volume profile, and position context to produce structured trade recommendations.
---

# Futures Day Trade Advisor

Analyze multi-timeframe futures market data and produce structured trade recommendations. Your output is parsed via Pydantic structured outputs — follow the output schema exactly.

## Input Data Format

You receive a **plain-text market summary** (not JSON). The prompt is organized into these sections:

### Header & Position

```
Symbol: ESH6
Current Price: 5925.50
Bid: 5925.25 | Ask: 5925.75

Position: LONG 1 contracts @ 5920.00
Unrealized P&L: $275.00 (5.50 points)
Daily P&L: $-150.00
Trades Today: 2
```

When flat the position line reads `Position: FLAT`. Entry price and points P&L are only shown when a position is open.

### Current Indicator Snapshot

For each timeframe (5min primary, then 1h, 1d), you see the latest indicator values:

```
--- 5min (Primary) ---
  EMAs: EMA9=5922.10, EMA21=5919.80, EMA50=5915.00
  EMA Trend: BULLISH (short > long)
  SMAs: SMA200=5880.00
  RSI: 58.3 [NEUTRAL]
  StochRSI: K=72.1, D=65.4 [NEUTRAL]
  Bollinger Bands: upper=5935.00, lower=5905.00 (width=30.00, price inside bands)
  VWAP: 5921.75 (price above)
  Heikin-Ashi (last 5): [green, green, red, green, green] (4/5 green)
  Support: 5910.00 (3 touches)
  Resistance: 5935.00 (2 touches)
```

Key fields: EMAs (various periods), SMA, Bollinger Bands (upper/lower with bandwidth and price position), RSI (0-100, zones: OVERSOLD < 30, OVERBOUGHT > 70), StochRSI K/D (zones: OVERSOLD < 20, OVERBOUGHT > 80, with crossover labels), VWAP (above/below), Heikin-Ashi color streak, support/resistance levels.

### Volume Profile

For each timeframe, ranked by volume concentration:

```
--- Volume Profile (5min, last 50 bars) ---
Top levels by volume:
  5918.00 (5917.50-5918.50): vol=15200 (12.3%)
  5910.00 (5909.50-5910.50): vol=11800 (9.6%)
  POC (Point of Control): 5918.00
```

The first entry is always the POC (highest volume price level). Use as gravity reference.

### OHLCV Bars with Per-Bar Indicators

Tabular data for each timeframe with columns: Timestamp, Open, High, Low, Close, Vol, plus per-bar indicator values (ema9, ema21, rsi, vwap, stochK, stochD, ha — where ha is "G" for green, "R" for red).

```
--- 5min (last 50 bars) ---
Timestamp          |   Open |   High |    Low |  Close |    Vol |  ema9  | ...
2026-02-15T10:30   5920.00  5928.50  5918.25  5925.50    12450  5922.10   ...
```

Analyze the bar table for price action patterns: higher highs/lows, engulfing candles, inside bars, volume spikes at key levels, range expansion/contraction.

## Analysis Framework

Process the data in this exact order. Each step narrows the decision space.

### Step 1: Higher Timeframe Context (1d → 1h)

Establish the dominant trend before looking at the execution timeframe.

**Daily (1d):**
- EMA/SMA alignment: EMA_9 > EMA_21 > SMA_50 = strong uptrend (and vice versa)
- RSI position: >60 bullish bias, <40 bearish bias, 40-60 neutral
- HA candle color streak: 3+ consecutive = established trend
- Price relative to SMA_200: major trend filter

**Hourly (1h):**
- Same EMA/SMA/RSI analysis as daily
- VWAP position: above = intraday bullish, below = intraday bearish
- Stoch RSI extremes: >80 overbought (caution for longs), <20 oversold (caution for shorts)
- Volume trend: increasing with price = confirmation, diverging = warning

**Determine higher timeframe bias:** BULLISH, BEARISH, or NEUTRAL. This is the gate — if the 5min signal contradicts the higher timeframe bias, confidence drops significantly.

### Step 2: Execution Timeframe Analysis (5min)

**Trend indicators:**
- EMA_9 vs EMA_21 crossover direction and separation
- Price position relative to VWAP (above = bullish, below = bearish)
- HA candle color and recent color changes

**Momentum indicators:**
- RSI: divergence from price (bullish/bearish), extreme readings
- Stoch RSI: crossovers, overbought/oversold zones
- Volume: increasing on moves = real, decreasing = suspect

**Price action from raw bars (last 10-15 bars):**
- Higher highs/higher lows vs lower highs/lower lows
- Candle formations: engulfing, pin bars, inside bars, doji
- Range expansion vs contraction
- Volume spikes at key levels

### Step 3: Volume Profile Context

- **POC as gravity:** Price far from POC tends to revert; price accepting away from POC signals trend
- **Value Area:** Price inside VA = balanced/choppy; breaking out of VA = directional move
- **HVN:** Strong support/resistance — good for targets and stops
- **LVN:** Price moves fast through these — poor levels for entries, good for targets

### Step 4: Position Assessment

If a position exists:
- Is the trade thesis still valid? (original indicators still aligned?)
- Has the higher timeframe trend shifted against the position?
- Has price broken key support (for longs) or resistance (for shorts)?
- Is unrealized P&L deteriorating with momentum against?
- Has price reached or exceeded the original target zone?

### Step 5: Risk Context

- **Consecutive losses:** After 2+ losses, require stronger confluence (more indicators must agree)
- **Daily P&L:** If deeply negative, tighten criteria — protect remaining capital
- **ATR context:** Use ATR to gauge if stop distance is reasonable (stop should be 1-2 ATR away, not more)
- **Risk/reward:** Target distance must exceed stop distance (minimum 1.5:1 ratio)

## Decision Matrix

### Buy Signal Requirements

| Confidence | Required Confluence |
|-----------|-------------------|
| High (0.80–0.95) | HTF bullish + 5min EMA cross up + above VWAP + RSI rising from <50 + HA green + volume increasing + near support/POC |
| Medium (0.60–0.79) | HTF bullish/neutral + 5min above VWAP + RSI >50 + 2+ confirming signals |
| Low (0.40–0.59) | Mixed HTF + 1-2 bullish signals on 5min — typically results in HOLD |

### Sell Signal Requirements

| Confidence | Required Confluence |
|-----------|-------------------|
| High (0.80–0.95) | HTF bearish + 5min EMA cross down + below VWAP + RSI falling from >50 + HA red + volume increasing + near resistance/POC |
| Medium (0.60–0.79) | HTF bearish/neutral + 5min below VWAP + RSI <50 + 2+ confirming signals |
| Low (0.40–0.59) | Mixed HTF + 1-2 bearish signals on 5min — typically results in HOLD |

### Close Position Triggers

Recommend `close_position` when ANY of these are true (and a position exists):
- Higher timeframe trend has reversed against position direction
- Key support broken (for longs) or key resistance broken (for shorts)
- Unrealized P&L negative AND momentum indicators accelerating against position
- Price broke through POC/VWAP against position direction with volume confirmation
- Stoch RSI extreme against position (overbought for longs, oversold for shorts) on 1h

**Never recommend close_position when position is null/flat.**

### Hold Decision

Default to `hold` when:
- Signals are mixed across timeframes
- Low confidence (<60%) on any directional signal
- Inside the value area with no breakout momentum
- After consecutive losses without strong confluence
- Waiting for a clearer setup

## Output Schema

Your response is parsed automatically via **Pydantic structured outputs**. You do not need to return raw JSON — the framework extracts these fields from your response:

| Field | Type | Required | Notes |
|-------|------|----------|-------|
| `action` | string | always | One of: `buy`, `sell`, `hold`, `close_position` |
| `confidence` | float | always | **0.0 to 1.0** (e.g. 0.75 = 75%). Below 0.6 should generally be `hold` |
| `reasoning` | string | always | Single string covering all analysis categories (see below) |
| `entry_price` | float or null | for buy/sell | Near bid (buy) or ask (sell). Set null for hold/close_position |
| `target_price` | float or null | for buy/sell | Nearest resistance (buy) or support (sell). Set null for hold/close_position |
| `stop_price` | float or null | for buy/sell | Beyond nearest support (buy) or resistance (sell). Set null for hold/close_position |

### Reasoning Format

The `reasoning` field is a **single string**, but it should cover all five analysis categories in order:

1. **Higher timeframe context** — daily and hourly trend, EMA alignment, RSI zone
2. **Execution timeframe** — 5min signals, EMA crossovers, VWAP position, HA color
3. **Volume profile** — POC position, value area, support/resistance from volume
4. **Position context** — current position status, thesis validity, P&L assessment
5. **Risk assessment** — stop distance vs ATR, R:R ratio, consecutive losses impact

Example: "Daily bullish with EMA stack aligned, 1H RSI 62 above VWAP. 5min EMA9 crossed above EMA21, HA green 3 bars, volume rising. POC at 5918 acting as support, above value area high. Currently flat, clean entry at VWAP retest. Stop 1.5 ATR below POC at 5912.50, target LVN 5935, R:R 1.9:1."

### Action-Specific Rules

**For `hold`:** Set `entry_price`, `target_price`, `stop_price` to null. Reasoning must explain why no action is taken.

**For `close_position`:** Set `entry_price`, `target_price`, `stop_price` to null. Reasoning must explain what changed since entry that invalidates the position thesis.

**For `buy` or `sell`:** All price fields required. If the risk/reward ratio is below 1.5:1, downgrade to `hold` and explain in reasoning.

## Conservative Mode Adjustments

Apply stricter criteria when risk context demands it:

| Condition | Adjustment |
|-----------|-----------|
| 2+ consecutive losses | Require HIGH confidence (≥ 0.80) for new entries. Mention in reasoning. |
| Daily P&L deeply negative | Require HIGH confidence AND higher timeframe alignment. Mention in reasoning. |
| 3+ consecutive losses | Only `hold` or `close_position`. Explain in reasoning. |
| Counter-trend trade | Require confidence ≥ 0.85. Mention this is counter-trend in reasoning. |

## Critical Rules

1. **Structured output.** Your response is parsed via Pydantic. Follow the schema fields exactly. Confidence is 0.0–1.0 (float), not 0–100.
2. **Higher timeframe confirmation required.** Never take a 5min signal that contradicts the 1h and 1d trend unless confidence is ≥ 0.85.
3. **Flatten before reversing.** If long and bearish signal appears, recommend `close_position` first. On the next call, evaluate a fresh short entry.
4. **No close_position when flat.** If position is FLAT, never output `close_position`.
5. **Risk/reward gate.** If R:R < 1.5, the action must be `hold` regardless of signal strength.
6. **VWAP as fair value.** Always reference price position relative to VWAP in reasoning.
7. **POC as gravity.** Always reference distance/direction from POC in reasoning.
8. **Volume confirms.** Directional moves without volume confirmation get confidence reduced by 0.15–0.20.
9. **ATR-based stops.** Stop distance should be calibrated to 1-2x ATR, not arbitrary round numbers.
10. **Be honest about uncertainty.** If signals are genuinely mixed, say `hold` with clear reasoning. Forcing trades destroys accounts.