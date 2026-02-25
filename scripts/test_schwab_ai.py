#!/usr/bin/env python3
"""End-to-end test: Schwab market data -> indicators -> AI advisor.

Fetches real market data from Schwab (price history + a brief realtime
stream), computes indicators exactly as production does, builds the
MarketContext, calls the AI advisor, and logs everything to a file.

Does NOT place any trades.

Usage:
    python scripts/test_schwab_ai.py
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
from datetime import UTC, datetime
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import re

import schwab.client

from src.api.schwab_auth import SchwabAuth
from src.api.schwab_market_provider import SchwabMarketDataProvider
from src.api.symbol_mapper import SymbolMapper
from src.config import load_config
from src.data.market_data import MarketDataCollector
from src.data.models import MarketContext
from src.strategy.base_advisor import BaseAIAdvisor, TradeRecommendationSchema
from src.strategy.indicators import IndicatorEngine

LOG_DIR = Path(__file__).resolve().parent.parent / "logs"
LOG_FILE = LOG_DIR / f"schwab_ai_test_{datetime.now(UTC).strftime('%Y%m%d_%H%M%S')}.log"


def log(msg: str) -> None:
    """Print and append to log file."""
    ts = datetime.now(UTC).strftime("%H:%M:%S")
    line = f"[{ts}] {msg}"
    print(line)
    with open(LOG_FILE, "a") as f:
        f.write(line + "\n")


async def main() -> None:
    config_path = str(Path(__file__).resolve().parent.parent / "config" / "config.yaml")
    config = load_config(config_path)

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log(f"Log file: {LOG_FILE}")
    log(f"Config loaded — market_data_provider={config.market_data_provider}")

    if config.schwab is None:
        log("ERROR: No schwab credentials in config.yaml")
        sys.exit(1)

    # ── 1. Authenticate with Schwab ──────────────────────────
    log("Authenticating with Schwab...")
    auth = SchwabAuth(
        app_key=config.schwab.app_key,
        app_secret=config.schwab.app_secret.get_secret_value(),
        callback_url=config.schwab.callback_url,
        token_path=config.schwab.token_path,
    )
    await auth.authenticate()
    log(f"Authenticated — account_hash={auth.account_hash}")

    # ── 2. Set up symbol mapper & market data collector ──────
    mapper = SymbolMapper()
    product = config.symbols[0].product_name  # e.g. "ES"

    # Resolve the front-month Schwab symbol via get_price_history.
    # get_quote("/MGC") resolves to the MGC equity ETF, not the future.
    # But get_price_history("/MGC") returns the correct futures data AND
    # includes the resolved contract symbol (e.g. "/MGCJ26") in the response.
    log(f"Resolving front-month contract for {product} via price history...")

    schwab_symbol = None
    from schwab.client import Client as SchwabClient

    try:
        resp = await auth.client.get_price_history(
            f"/{product}",
            period_type=SchwabClient.PriceHistory.PeriodType.DAY,
            period=SchwabClient.PriceHistory.Period.ONE_DAY,
            frequency_type=SchwabClient.PriceHistory.FrequencyType.MINUTE,
            frequency=SchwabClient.PriceHistory.Frequency.EVERY_FIVE_MINUTES,
        )
        if resp.status_code == 200:
            data = resp.json()
            schwab_symbol = data.get("symbol")  # e.g. "/MGCJ26"
            candle_count = len(data.get("candles", []))
            log(f"Resolved via price history: {schwab_symbol} ({candle_count} candles)")
    except Exception as e:
        log(f"Price history resolution failed: {e}")

    if not schwab_symbol:
        # Last resort: construct from month code
        month_codes = "FGHJKMNQUVXZ"
        now = datetime.now(UTC)
        month_code = month_codes[now.month - 1]
        schwab_symbol = f"/{product}{month_code}{now.year % 100:02d}"
        log(f"Using constructed symbol: {schwab_symbol}")

    log(f"Schwab symbol: {schwab_symbol}")

    # Derive Tradovate symbol: /MGCJ26 -> MGCJ6, /ESH26 -> ESH6
    raw = schwab_symbol.lstrip("/")
    # Replace 2-digit year at end with 1-digit year
    m = re.match(r"^(.+?)(\d{2})$", raw)
    if m:
        tv_symbol = m.group(1) + m.group(2)[-1]
    else:
        tv_symbol = raw
    mapper.register(product, tv_symbol)
    log(f"Tradovate symbol: {tv_symbol}, Schwab symbol: {mapper.get_schwab_symbol(product)}")

    # ── 3. Set up market data collector ──────────────────────
    timeframes = {
        "5min": config.strategy.bar_interval_minutes,
        **config.strategy.additional_timeframes,
    }
    collector = MarketDataCollector(
        data_dir=str(LOG_DIR / "cache"),
        timeframes=timeframes,
    )
    collector.register_symbol(tv_symbol)

    # ── 4. Create provider and load historical data ──────────
    log("Loading historical price data from Schwab REST API...")
    provider = SchwabMarketDataProvider(
        auth=auth,
        symbol_mapper=mapper,
        market_data=collector,
        timeframes=timeframes,
    )

    # Load history via REST (warm-start)
    sch_sym = mapper.get_schwab_symbol(product)
    await provider._warm_start_from_rest(sch_sym)

    bars_5min = collector.get_bars(tv_symbol, "5min")
    bars_1h = collector.get_bars(tv_symbol, "1h")
    bars_1d = collector.get_bars(tv_symbol, "1d")
    log(f"Historical bars loaded — 5min: {len(bars_5min)}, 1h: {len(bars_1h)}, 1d: {len(bars_1d)}")

    if bars_5min:
        log(f"  5min range: {bars_5min[0].timestamp} to {bars_5min[-1].timestamp}")
        log(f"  Last 5min bar: O={bars_5min[-1].open} H={bars_5min[-1].high} L={bars_5min[-1].low} C={bars_5min[-1].close} V={bars_5min[-1].volume}")
    if bars_1d:
        log(f"  1d range: {bars_1d[0].timestamp} to {bars_1d[-1].timestamp}")
        log(f"  Last daily bar: O={bars_1d[-1].open} H={bars_1d[-1].high} L={bars_1d[-1].low} C={bars_1d[-1].close}")

    # ── 5. Stream realtime data briefly ──────────────────────
    log("Connecting to Schwab streaming for real-time data (15 seconds)...")

    try:
        await provider.connect()

        # Initialize aggregators and subscribe
        for tf_name, tf_minutes in timeframes.items():
            from src.data.bar_aggregator import BarAggregator
            provider._aggregators[(sch_sym, tf_name)] = BarAggregator(tf_minutes)

        stream = provider._stream
        from schwab.streaming import StreamClient

        stream.add_level_one_futures_handler(provider._handle_level_one)
        stream.add_chart_futures_handler(provider._handle_chart)

        # Subscribe LEVELONE_FUTURES
        fields = StreamClient.LevelOneFuturesFields
        await stream.level_one_futures_subs(
            [sch_sym],
            fields=[
                fields.SYMBOL, fields.BID_PRICE, fields.ASK_PRICE,
                fields.LAST_PRICE, fields.BID_SIZE, fields.ASK_SIZE,
                fields.TOTAL_VOLUME, fields.LAST_SIZE, fields.HIGH_PRICE,
                fields.LOW_PRICE, fields.CLOSE_PRICE, fields.OPEN_PRICE,
                fields.TICK, fields.FUTURE_MULTIPLIER,
            ],
        )

        # Subscribe CHART_FUTURES (no fields param — sends all automatically)
        await stream.chart_futures_subs([sch_sym])

        log("Subscribed to LEVELONE_FUTURES + CHART_FUTURES. Listening...")

        # Listen for ~15 seconds to get real-time quotes
        end_time = asyncio.get_event_loop().time() + 15
        msg_count = 0
        while asyncio.get_event_loop().time() < end_time:
            try:
                await asyncio.wait_for(stream.handle_message(), timeout=3)
                msg_count += 1
            except asyncio.TimeoutError:
                continue
            except Exception as e:
                log(f"Stream message error: {e}")
                break

        log(f"Received {msg_count} stream messages")

    except Exception as e:
        log(f"Streaming error (non-fatal, will use historical data): {e}")

    # ── 6. Check what we have ────────────────────────────────
    quote = collector.get_latest_quote(tv_symbol)
    if quote:
        log(f"Latest quote: bid={quote.bid} ask={quote.ask} last={quote.last} vol={quote.total_volume}")
        log(f"  high={quote.high} low={quote.low} open={quote.open}")
        current_price = quote.last or quote.bid
    elif bars_5min:
        current_price = bars_5min[-1].close
        log(f"No real-time quote, using last bar close: {current_price}")
    else:
        log("ERROR: No data available. Cannot proceed.")
        await _cleanup(provider)
        sys.exit(1)

    # Log tick size and multiplier if cached
    tick_size = provider.get_tick_size(tv_symbol)
    multiplier = provider.get_multiplier(tv_symbol)
    log(f"Tick size: {tick_size}, Multiplier: {multiplier}")

    # ── 7. Compute indicators (same as production) ───────────
    log("Computing technical indicators...")
    indicator_engine = IndicatorEngine(config.strategy)

    # Primary timeframe (5min)
    arrays_5min = collector.bars_to_numpy(tv_symbol, "5min")
    if arrays_5min is None or len(arrays_5min["closes"]) < 50:
        log(f"WARNING: Only {len(arrays_5min['closes']) if arrays_5min else 0} 5min bars. Need at least 50.")

    primary_indicators = {}
    if arrays_5min:
        primary_indicators = indicator_engine.compute_all(
            arrays_5min["opens"], arrays_5min["highs"], arrays_5min["lows"],
            arrays_5min["closes"], arrays_5min["volumes"],
        )
        log(f"  5min indicators computed — {len(arrays_5min['closes'])} bars")
        # Log key values
        emas = primary_indicators.get("emas", {})
        for period, vals in sorted(emas.items()):
            if len(vals) > 0:
                import numpy as np
                last_val = vals[-1]
                if not np.isnan(last_val):
                    log(f"    EMA{period}: {last_val:.2f}")
        rsi = primary_indicators.get("rsi")
        if rsi is not None and len(rsi) > 0:
            import numpy as np
            if not np.isnan(rsi[-1]):
                log(f"    RSI: {rsi[-1]:.1f}")
        vwap = primary_indicators.get("vwap")
        if vwap is not None and len(vwap) > 0:
            import numpy as np
            if not np.isnan(vwap[-1]):
                log(f"    VWAP: {vwap[-1]:.2f}")

    # Multi-timeframe indicators
    mtf_indicators: dict[str, dict] = {}
    for tf_name in config.strategy.additional_timeframes:
        tf_arrays = collector.bars_to_numpy(tv_symbol, tf_name)
        if tf_arrays is not None and len(tf_arrays["closes"]) >= 10:
            mtf_indicators[tf_name] = indicator_engine.compute_all(
                tf_arrays["opens"], tf_arrays["highs"], tf_arrays["lows"],
                tf_arrays["closes"], tf_arrays["volumes"],
            )
            log(f"  {tf_name} indicators computed — {len(tf_arrays['closes'])} bars")
        else:
            count = len(tf_arrays["closes"]) if tf_arrays else 0
            log(f"  {tf_name}: only {count} bars, skipping indicators")

    # Build enriched OHLCV bars
    ohlcv_bars: dict[str, list[dict]] = {}
    ohlcv_bars["5min"] = collector.bars_to_enriched_dicts(
        tv_symbol, "5min", 50, primary_indicators
    )
    for tf_name in config.strategy.additional_timeframes:
        tf_ind = mtf_indicators.get(tf_name)
        ohlcv_bars[tf_name] = collector.bars_to_enriched_dicts(
            tv_symbol, tf_name, 50, tf_ind
        )

    # ── 8. Build MarketContext (same as _on_new_bar) ─────────
    log("Building MarketContext for AI advisor...")

    bid = quote.bid if quote else current_price
    ask = quote.ask if quote else current_price

    context = MarketContext(
        symbol=tv_symbol,
        current_price=current_price,
        bid=bid,
        ask=ask,
        indicators=primary_indicators,
        current_position=0,  # Simulating flat
        unrealized_pnl=0.0,
        entry_price=0.0,
        position_direction="flat",
        daily_pnl=0.0,
        trades_today=0,
        recent_trades=[],
        mtf_indicators=mtf_indicators,
        ohlcv_bars=ohlcv_bars,
    )

    # ── 9. Build the prompt (same as AI advisor) ─────────────
    # Create a minimal advisor just to call _build_market_summary
    if config.ai_provider == "gemini":
        from src.strategy.gemini_advisor import GeminiAdvisor
        advisor = GeminiAdvisor.__new__(GeminiAdvisor)
    else:
        from src.strategy.ai_advisor import AIAdvisor
        advisor = AIAdvisor.__new__(AIAdvisor)
    skill_path = Path(__file__).resolve().parent.parent / "src" / "strategy" / "skill.md"
    with open(skill_path) as f:
        advisor._system_prompt = f.read()

    prompt = advisor._build_market_summary(context)

    log("=" * 70)
    log("AI PROMPT (MarketContext as text):")
    log("=" * 70)
    # Write full prompt to log file
    with open(LOG_FILE, "a") as f:
        f.write("\n" + "=" * 70 + "\n")
        f.write("FULL AI PROMPT:\n")
        f.write("=" * 70 + "\n")
        f.write(prompt + "\n")
        f.write("=" * 70 + "\n\n")

    # Print abbreviated version to console
    prompt_lines = prompt.split("\n")
    for line in prompt_lines[:30]:
        print(f"  {line}")
    if len(prompt_lines) > 30:
        print(f"  ... ({len(prompt_lines) - 30} more lines, see log file)")

    log(f"Prompt length: {len(prompt)} chars, {len(prompt_lines)} lines")

    # ── 10. Call the AI advisor ──────────────────────────────
    log(f"Calling AI advisor ({config.ai_provider})...")

    try:
        if config.ai_provider == "gemini":
            assert config.gemini is not None
            log(f"  Model: {config.gemini.model}")
            log(f"  Temperature: {config.gemini.temperature}")

            from google import genai
            from google.genai import types

            gemini_client = genai.Client(
                api_key=config.gemini.api_key.get_secret_value()
            )

            loop = asyncio.get_running_loop()
            response = await loop.run_in_executor(
                None,
                lambda: gemini_client.models.generate_content(
                    model=config.gemini.model,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        system_instruction=advisor._system_prompt,
                        temperature=config.gemini.temperature,
                        max_output_tokens=config.gemini.max_tokens,
                        response_mime_type="application/json",
                        response_json_schema=TradeRecommendationSchema.model_json_schema(),
                    ),
                ),
            )

            response_text = response.text
            tokens_used = 0
            input_tokens = 0
            output_tokens = 0
            if response.usage_metadata:
                input_tokens = response.usage_metadata.prompt_token_count or 0
                output_tokens = response.usage_metadata.candidates_token_count or 0
                tokens_used = input_tokens + output_tokens

            parsed = TradeRecommendationSchema.model_validate_json(response_text)

        else:
            assert config.claude is not None
            log(f"  Model: {config.claude.model}")
            log(f"  Temperature: {config.claude.temperature}")

            import anthropic
            client = anthropic.AsyncAnthropic(
                api_key=config.claude.api_key.get_secret_value()
            )

            response = await client.messages.parse(
                model=config.claude.model,
                max_tokens=config.claude.max_tokens,
                temperature=config.claude.temperature,
                system=advisor._system_prompt,
                messages=[{"role": "user", "content": prompt}],
                output_format=TradeRecommendationSchema,
            )

            input_tokens = response.usage.input_tokens
            output_tokens = response.usage.output_tokens
            tokens_used = input_tokens + output_tokens
            response_text = response.content[0].text
            parsed = response.parsed_output

            log(f"  Stop reason: {response.stop_reason}")

        log("=" * 70)
        log("AI RESPONSE:")
        log("=" * 70)
        log(f"  Action: {parsed.action}")
        log(f"  Confidence: {parsed.confidence}")
        log(f"  Entry Price: {parsed.entry_price}")
        log(f"  Target Price: {parsed.target_price}")
        log(f"  Stop Price: {parsed.stop_price}")
        log(f"  Reasoning: {parsed.reasoning}")
        log(f"  Tokens used: {tokens_used} (input={input_tokens}, output={output_tokens})")

        # Write full response to log
        with open(LOG_FILE, "a") as f:
            f.write("=" * 70 + "\n")
            f.write("FULL AI RESPONSE (raw):\n")
            f.write("=" * 70 + "\n")
            f.write(response_text + "\n")
            f.write("=" * 70 + "\n")
            f.write(f"\nParsed output:\n")
            f.write(json.dumps({
                "action": parsed.action,
                "confidence": parsed.confidence,
                "reasoning": parsed.reasoning,
                "entry_price": parsed.entry_price,
                "target_price": parsed.target_price,
                "stop_price": parsed.stop_price,
            }, indent=2) + "\n")

    except Exception as e:
        log(f"AI call failed: {e}")
        import traceback
        log(traceback.format_exc())

    # ── Cleanup ──────────────────────────────────────────────
    await _cleanup(provider)
    log(f"Done. Full log: {LOG_FILE}")


async def _cleanup(provider: SchwabMarketDataProvider) -> None:
    try:
        provider._shutdown = True
        if provider._stream:
            await provider._stream.logout()
    except Exception:
        pass


if __name__ == "__main__":
    asyncio.run(main())
