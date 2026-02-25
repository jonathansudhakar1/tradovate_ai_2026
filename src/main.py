"""Main orchestrator: wires all components, manages lifecycle, runs trading loop."""

from __future__ import annotations

import asyncio
import os
import signal
import sys
from dataclasses import dataclass, field
from datetime import UTC, datetime

import numpy as np

from src.api.auth import AuthManager
from src.api.client import TradovateClient
from src.api.contract_resolver import ContractResolver
from src.api.symbol_mapper import SymbolMapper
from src.api.websocket import TradingWebSocket
from src.config import AppConfig, load_config
from src.data.database import Database
from src.data.market_data import MarketDataCollector
from src.data.models import ProductInfo
from src.strategy.base_advisor import BaseAIAdvisor
from src.strategy.engine import StrategyEngine
from src.strategy.indicators import IndicatorEngine
from src.trading.order_manager import OrderManager
from src.trading.position_manager import PositionManager
from src.trading.risk_manager import RiskManager
from src.utils.logging import get_logger, setup_logging

log = get_logger("trader.main")


@dataclass
class PendingEvaluation:
    """Holds prepared market data for a batched AI evaluation."""

    symbol: str
    engine: object  # StrategyEngine — avoid circular import at class level
    opens: np.ndarray
    highs: np.ndarray
    lows: np.ndarray
    closes: np.ndarray
    volumes: np.ndarray
    current_price: float
    bid: float
    ask: float
    net_pos: int
    unrealized_pnl: float
    daily_pnl: float
    trades_today: int
    recent_trades: list = field(default_factory=list)
    mtf_indicators: dict = field(default_factory=dict)
    ohlcv_bars: dict = field(default_factory=dict)
    entry_price: float = 0.0
    position_direction: str = "flat"


class TradingBot:
    """Top-level orchestrator for the trading bot."""

    def __init__(self, config: AppConfig) -> None:
        self._config = config
        self._shutdown_event = asyncio.Event()

        # Core components (initialized in startup)
        self._db = Database(
            db_path=os.path.join(config.data_dir, "trades.db")
        )
        self._auth = AuthManager(config)
        self._client = TradovateClient(config, self._auth)
        self._market_data = MarketDataCollector(
            data_dir=os.path.join(config.data_dir, "cache"),
            timeframes={
                "5min": config.strategy.bar_interval_minutes,
                **config.strategy.additional_timeframes,
            },
        )

        # Trading components
        self._order_manager = OrderManager(self._client, config, self._db)
        self._position_manager = PositionManager(config, self._db)
        self._risk_manager = RiskManager(config.risk, self._position_manager)

        # AI + strategy per symbol
        self._ai_advisor = self._create_ai_advisor(config)
        self._indicator_engine = IndicatorEngine(config.strategy)
        self._strategy_engines: dict[str, StrategyEngine] = {}

        # Symbol mapper (bidirectional Tradovate <-> Schwab symbols)
        self._symbol_mapper = SymbolMapper()

        # WebSockets / providers (created after auth)
        self._trading_ws: TradingWebSocket | None = None
        self._md_provider: object | None = None  # Schwab or Tradovate provider

        # Contract resolver (created after client opens)
        self._resolver: ContractResolver | None = None
        # Maps product_name → resolved contract name (e.g. "ES" → "ESH6")
        self._resolved_names: dict[str, str] = {}

        # Lookup tables
        self._symbol_to_contract_id: dict[str, int] = {}
        self._contract_id_to_symbol: dict[int, str] = {}
        self._product_info: dict[int, ProductInfo] = {}
        self._account_id: int = 0
        self._account_spec: str = ""

        # Bar counter per symbol for AI eval interval throttling
        self._bar_counts: dict[str, int] = {}

        # Coalescing window for concurrent AI evaluations
        self._pending_evals: dict[str, PendingEvaluation] = {}
        self._eval_coalesce_task: asyncio.Task | None = None

        # Optional Pushover notifications
        self._notifier = None
        if config.pushover_token and config.pushover_user:
            from src.utils.pushover import PushoverNotifier

            self._notifier = PushoverNotifier(
                config.pushover_token, config.pushover_user
            )

    def _create_ai_advisor(self, config: AppConfig) -> BaseAIAdvisor:
        """Instantiate the AI advisor based on config.ai_provider."""
        # Optional Brave Search context provider
        search = None
        if config.include_search_context and config.brave_api_key:
            from src.utils.brave_search import BraveSearchProvider

            search = BraveSearchProvider(
                config.brave_api_key, cache_dir=config.data_dir
            )

        if config.ai_provider == "gemini":
            from src.strategy.gemini_advisor import GeminiAdvisor

            assert config.gemini is not None
            return GeminiAdvisor(
                config.gemini, self._db,
                data_dir=config.data_dir, search_provider=search,
            )
        else:
            from src.strategy.ai_advisor import AIAdvisor

            assert config.claude is not None
            return AIAdvisor(
                config.claude, self._db,
                data_dir=config.data_dir, search_provider=search,
            )

    # ── Startup ──────────────────────────────────────────────

    async def start(self) -> None:
        """Full startup sequence."""
        log.info("bot_starting", mode=self._config.mode)

        # 1. Database
        await self._db.initialize()
        log.info("database_initialized")

        # 2. Authenticate
        await self._auth.authenticate()
        log.info("authenticated", user_id=self._auth.user_id)

        # 3. Open REST client
        await self._client.open()

        # 4. Fetch account info
        accounts = await self._client.get_accounts()
        if not accounts:
            raise RuntimeError("No accounts found")
        account = accounts[0]
        self._account_id = account["id"]
        self._account_spec = account.get("name", "")
        log.info("account_loaded", account_id=self._account_id, spec=self._account_spec)

        # 5. Create contract resolver and resolve front-month contracts
        ttl_seconds = self._config.contract_resolve_ttl_hours * 3600
        self._resolver = ContractResolver(
            self._client,
            ttl_seconds=ttl_seconds,
            roll_buffer_days=self._config.contract_roll_buffer_days,
        )

        for sym_cfg in self._config.symbols:
            try:
                buffer = (
                    sym_cfg.contract_roll_buffer_days
                    or self._config.contract_roll_buffer_days
                )
                contract_name, contract_id = await self._resolver.resolve(
                    sym_cfg.product_name, roll_buffer_days=buffer
                )
                # Store the resolved name for this product
                self._resolved_names[sym_cfg.product_name] = contract_name
                sym_cfg.name = contract_name  # Populate runtime field

                # Register in symbol mapper for bidirectional lookups
                self._symbol_mapper.register(sym_cfg.product_name, contract_name)

                self._symbol_to_contract_id[contract_name] = contract_id
                self._contract_id_to_symbol[contract_id] = contract_name

                # Fetch product info for tick size / value per point
                cached = self._resolver.get_cached(sym_cfg.product_name)
                product_id = cached.product_id if cached else 0
                product = await self._client.find_product(sym_cfg.product_name)
                pinfo = ProductInfo(
                    product_id=product.get("id", product_id),
                    name=product.get("name", sym_cfg.product_name),
                    tick_size=product.get("tickSize", 0.25),
                    value_per_point=product.get("valuePerPoint", 50.0),
                    price_format=product.get("priceFormat", 0),
                )
                self._product_info[contract_id] = pinfo

                log.info(
                    "contract_resolved",
                    product=sym_cfg.product_name,
                    contract=contract_name,
                    contract_id=contract_id,
                    tick_size=pinfo.tick_size,
                    value_per_point=pinfo.value_per_point,
                )
            except Exception as e:
                log.error(
                    "contract_resolve_failed",
                    product=sym_cfg.product_name,
                    error=str(e),
                )
                raise

        # 6. Fetch existing positions and orders
        positions = await self._client.get_positions(self._account_id)
        orders = await self._client.get_orders(self._account_id)
        cash = await self._client.get_cash_balance_snapshot(self._account_id)
        starting_balance = cash.get("cashBalance", 0.0)

        # 7. Initialize trading components
        self._position_manager.initialize(
            positions, self._product_info, starting_balance
        )
        self._order_manager.initialize(
            self._account_id,
            self._account_spec,
            orders,
            self._symbol_to_contract_id,
        )
        log.info(
            "trading_initialized",
            positions=len(positions),
            open_orders=len(self._order_manager.get_open_orders()),
            balance=starting_balance,
        )

        # 8. Create strategy engines per symbol
        for sym_cfg in self._config.symbols:
            contract_name = self._resolved_names[sym_cfg.product_name]
            self._strategy_engines[contract_name] = StrategyEngine(
                symbol_config=sym_cfg,
                strategy_config=self._config.strategy,
                trading_hours_config=self._config.trading_hours,
                indicator_engine=self._indicator_engine,
                ai_advisor=self._ai_advisor,
            )
            self._market_data.register_symbol(contract_name)

        # 9. Connect WebSockets
        await self._connect_websockets()

        # 10. Subscribe to market data
        await self._subscribe_market_data()

        log.info("bot_started", symbols=list(self._resolved_names.values()))

    async def _connect_websockets(self) -> None:
        """Connect trading WS and market data provider."""
        token = self._auth.access_token

        # Trading WS (always Tradovate)
        self._trading_ws = TradingWebSocket(self._config.ws_url, token)
        await self._trading_ws.connect_with_retry()
        sync_result = await self._trading_ws.sync_request(self._auth.user_id)
        log.info("trading_ws_synced", users=len(sync_result.get("users", [])))

        # Register event handlers for order/position updates
        self._trading_ws.on("props", self._handle_props_event)
        self._trading_ws.on_reconnect(self._on_trading_ws_reconnect)

        # Market data provider
        if self._config.market_data_provider == "schwab":
            await self._connect_schwab_md()
        else:
            await self._connect_tradovate_md()

    async def _connect_schwab_md(self) -> None:
        """Initialize and connect Schwab market data provider."""
        from src.api.schwab_auth import SchwabAuth
        from src.api.schwab_market_provider import SchwabMarketDataProvider

        schwab_cfg = self._config.schwab
        assert schwab_cfg is not None

        auth = SchwabAuth(
            app_key=schwab_cfg.app_key,
            app_secret=schwab_cfg.app_secret.get_secret_value(),
            callback_url=schwab_cfg.callback_url,
            token_path=schwab_cfg.token_path,
        )
        await auth.authenticate()

        timeframes = {
            "5min": self._config.strategy.bar_interval_minutes,
            **self._config.strategy.additional_timeframes,
        }
        provider = SchwabMarketDataProvider(
            auth=auth,
            symbol_mapper=self._symbol_mapper,
            market_data=self._market_data,
            timeframes=timeframes,
        )
        provider.set_on_new_bar_callback(self._on_new_bar)
        await provider.connect()
        self._md_provider = provider

    async def _connect_tradovate_md(self) -> None:
        """Initialize and connect Tradovate market data provider."""
        from src.api.tradovate_market_provider import TradovateMarketDataProvider

        md_token = self._auth.md_access_token
        provider = TradovateMarketDataProvider(
            md_ws_url=self._config.md_ws_url,
            md_token=md_token,
            market_data=self._market_data,
            timeframes={
                "5min": self._config.strategy.bar_interval_minutes,
                **self._config.strategy.additional_timeframes,
            },
        )
        provider.set_on_new_bar_callback(self._on_new_bar)
        await provider.connect()
        provider.set_on_reconnect(self._on_market_ws_reconnect)
        self._md_provider = provider

    async def _subscribe_market_data(self) -> None:
        """Subscribe to market data for all symbols via the active provider."""
        if self._config.market_data_provider == "schwab":
            await self._subscribe_schwab()
        else:
            await self._subscribe_tradovate()

    async def _subscribe_schwab(self) -> None:
        """Subscribe all symbols via Schwab provider."""
        from src.api.schwab_market_provider import SchwabMarketDataProvider

        provider = self._md_provider
        assert isinstance(provider, SchwabMarketDataProvider)

        schwab_symbols = []
        for sym_cfg in self._config.symbols:
            sch_sym = self._symbol_mapper.get_schwab_symbol(sym_cfg.product_name)
            schwab_symbols.append(sch_sym)

        await provider.subscribe(schwab_symbols)

    async def _subscribe_tradovate(self) -> None:
        """Subscribe all symbols via Tradovate provider."""
        from src.api.tradovate_market_provider import TradovateMarketDataProvider

        provider = self._md_provider
        assert isinstance(provider, TradovateMarketDataProvider)

        interval = self._config.strategy.bar_interval_minutes
        for sym_cfg in self._config.symbols:
            symbol = self._resolved_names.get(
                sym_cfg.product_name, sym_cfg.name
            )
            await provider.subscribe(
                symbol, interval, self._config.strategy.additional_timeframes
            )
            log.info("subscribed_market_data", symbol=symbol)

    # ── Event Handlers ───────────────────────────────────────

    def _handle_props_event(self, data: dict) -> None:
        """Handle trading WebSocket props events (orders, positions, fills)."""
        entity_type = data.get("entityType", "")

        if entity_type == "order":
            self._order_manager.handle_order_event(data)

        elif entity_type == "position":
            entity = data.get("entity", {})
            self._position_manager.update_position(entity)

        elif entity_type == "fill":
            entity = data.get("entity", {})
            contract_id = entity.get("contractId", 0)
            net_pos = self._position_manager.get_net_position(contract_id)
            is_closing = (net_pos != 0)
            pnl = self._position_manager.record_fill(entity, is_closing)

            symbol = self._contract_id_to_symbol.get(contract_id, "")

            if pnl is not None:
                won = pnl > 0
                self._risk_manager.record_trade_result(won)
                log.info(
                    "fill_recorded",
                    symbol=symbol,
                    pnl=pnl,
                    won=won,
                )

            # Fire-and-forget Pushover notification for fills
            if self._notifier:
                asyncio.create_task(
                    self._notifier.notify_fill(
                        symbol=symbol,
                        action=entity.get("action", ""),
                        qty=entity.get("qty", 0),
                        price=entity.get("price", 0),
                        pnl=pnl,
                    )
                )

    async def _on_trading_ws_reconnect(self) -> None:
        """Re-sync after trading WS reconnection."""
        if self._trading_ws and self._auth.is_authenticated:
            self._trading_ws.update_auth_token(self._auth.access_token)
            await self._trading_ws.sync_request(self._auth.user_id)
            log.info("trading_ws_resynced")

    async def _on_market_ws_reconnect(self) -> None:
        """Re-subscribe market data after Tradovate MD reconnection."""
        from src.api.tradovate_market_provider import TradovateMarketDataProvider

        if isinstance(self._md_provider, TradovateMarketDataProvider):
            if self._auth.is_authenticated:
                self._md_provider.update_auth_token(self._auth.md_access_token)
                await self._subscribe_tradovate()
                log.info("market_ws_resubscribed")

    # ── Helpers ────────────────────────────────────────────────

    def _get_latest_quote(self, symbol: str, contract_id: int):
        """Get latest quote, handling Schwab (keyed by symbol) vs Tradovate (by contract_id)."""
        if self._config.market_data_provider == "schwab":
            return self._market_data.get_latest_quote(symbol)
        return self._market_data.get_latest_quote(str(contract_id))

    # ── Strategy Evaluation ──────────────────────────────────

    async def _on_new_bar(self, symbol: str) -> None:
        """Called when a new primary-timeframe bar closes for a symbol.

        Phase A (eager): pre-checks + data preparation — runs immediately.
        Phase B (batched): engine.evaluate() + execute — queued for concurrent
        execution after a short coalescing window.
        """
        engine = self._strategy_engines.get(symbol)
        if not engine:
            log.warning("new_bar_no_engine", symbol=symbol)
            return

        log.info("new_bar_received", symbol=symbol)

        # Check trading hours
        if not engine.is_within_trading_hours():
            log.info("outside_trading_hours", symbol=symbol)
            return

        # Check if should flatten
        if engine.should_flatten():
            await self._flatten_symbol(symbol)
            return

        # Throttle AI evaluation to every N bars
        interval = self._config.strategy.ai_eval_interval_bars
        if interval > 1:
            self._bar_counts[symbol] = self._bar_counts.get(symbol, 0) + 1
            if self._bar_counts[symbol] % interval != 0:
                log.info(
                    "ai_eval_skipped",
                    symbol=symbol,
                    bar_count=self._bar_counts[symbol],
                    interval=interval,
                )
                return

        # Get primary timeframe data as numpy
        arrays = self._market_data.bars_to_numpy(symbol, "5min")
        if arrays is None:
            return

        # Check minimum bars
        if len(arrays["closes"]) < max(self._config.strategy.ema_periods):
            return

        # Get current quote
        contract_id = self._symbol_to_contract_id.get(symbol, 0)
        quote = self._get_latest_quote(symbol, contract_id)
        if quote is None:
            current_price = arrays["closes"][-1]
            bid = current_price
            ask = current_price
        else:
            current_price = quote.last or arrays["closes"][-1]
            bid = quote.bid or current_price
            ask = quote.ask or current_price

        # Gather position info
        net_pos = self._position_manager.get_net_position(contract_id)
        unrealized = self._position_manager.compute_unrealized_pnl(
            contract_id, current_price
        )
        daily_pnl = self._position_manager.daily_pnl
        trades_today = self._position_manager.trade_count_today

        # Entry price and direction for AI context
        position = self._position_manager.get_position(contract_id)
        entry_price = position.net_price if position else 0.0
        position_direction = (
            "long" if net_pos > 0 else "short" if net_pos < 0 else "flat"
        )

        # Get recent trades for AI context
        recent = await self._db.get_recent_trades(symbol, limit=5)

        # Update higher-timeframe bars with current price to avoid staleness
        for tf_name in self._config.strategy.additional_timeframes:
            self._market_data.update_last_bar_price(symbol, tf_name, current_price)

        # Compute primary timeframe indicators (needed for enriched bars)
        primary_indicators = self._indicator_engine.compute_all(
            arrays["opens"], arrays["highs"], arrays["lows"],
            arrays["closes"], arrays["volumes"],
        )

        # Get multi-timeframe indicator data (after HTF bar update)
        mtf_data = self._market_data.get_multi_timeframe_data(symbol)
        mtf_indicators: dict[str, dict] = {}
        for tf_name, tf_arrays in mtf_data.items():
            if tf_name == "5min" or tf_arrays is None:
                continue
            mtf_indicators[tf_name] = self._indicator_engine.compute_all(
                tf_arrays["opens"],
                tf_arrays["highs"],
                tf_arrays["lows"],
                tf_arrays["closes"],
                tf_arrays["volumes"],
            )

        # Build enriched OHLCV bars (last 50) with per-bar indicators for all TFs
        ohlcv_bars: dict[str, list[dict]] = {}
        ohlcv_bars["5min"] = self._market_data.bars_to_enriched_dicts(
            symbol, "5min", 50, primary_indicators
        )
        for tf_name in self._config.strategy.additional_timeframes:
            tf_ind = mtf_indicators.get(tf_name)
            ohlcv_bars[tf_name] = self._market_data.bars_to_enriched_dicts(
                symbol, tf_name, 50, tf_ind
            )

        # Package prepared data and add to pending batch
        pending = PendingEvaluation(
            symbol=symbol,
            engine=engine,
            opens=arrays["opens"],
            highs=arrays["highs"],
            lows=arrays["lows"],
            closes=arrays["closes"],
            volumes=arrays["volumes"],
            current_price=current_price,
            bid=bid,
            ask=ask,
            net_pos=net_pos,
            unrealized_pnl=unrealized,
            daily_pnl=daily_pnl,
            trades_today=trades_today,
            recent_trades=recent,
            mtf_indicators=mtf_indicators,
            ohlcv_bars=ohlcv_bars,
            entry_price=entry_price,
            position_direction=position_direction,
        )

        self._pending_evals[symbol] = pending
        self._schedule_eval_flush()

    def _schedule_eval_flush(self) -> None:
        """Start the coalescing timer if not already running.

        First arrival starts the timer; subsequent arrivals within the
        window join the batch automatically.
        """
        if self._eval_coalesce_task and not self._eval_coalesce_task.done():
            # Timer already running — new symbol will be picked up when it fires
            return
        self._eval_coalesce_task = asyncio.create_task(
            self._coalesce_and_evaluate(), name="eval_coalesce"
        )

    async def _coalesce_and_evaluate(self) -> None:
        """Wait for coalescing window, then run all pending evals concurrently."""
        await asyncio.sleep(self._config.strategy.ai_eval_coalesce_seconds)

        # Grab and clear the pending batch
        batch = dict(self._pending_evals)
        self._pending_evals.clear()

        if not batch:
            return

        symbols = list(batch.keys())
        log.info("batch_eval_starting", symbols=symbols, count=len(symbols))

        # Run all evaluations concurrently
        tasks = [
            self._evaluate_and_execute(pending)
            for pending in batch.values()
        ]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        for sym, result in zip(symbols, results):
            if isinstance(result, Exception):
                log.error("batch_eval_failed", symbol=sym, error=str(result))

    async def _evaluate_and_execute(self, pending: PendingEvaluation) -> None:
        """Run strategy evaluation and execute any resulting signal."""
        try:
            signal = await pending.engine.evaluate(
                opens=pending.opens,
                highs=pending.highs,
                lows=pending.lows,
                closes=pending.closes,
                volumes=pending.volumes,
                current_price=pending.current_price,
                bid=pending.bid,
                ask=pending.ask,
                current_position=pending.net_pos,
                unrealized_pnl=pending.unrealized_pnl,
                daily_pnl=pending.daily_pnl,
                trades_today=pending.trades_today,
                recent_trades=pending.recent_trades,
                mtf_indicators=pending.mtf_indicators,
                ohlcv_bars=pending.ohlcv_bars,
                entry_price=pending.entry_price,
                position_direction=pending.position_direction,
            )
        except Exception as e:
            log.error(
                "strategy_evaluation_failed",
                symbol=pending.symbol,
                error=str(e),
            )
            return

        log.info(
            "signal_result",
            symbol=pending.symbol,
            action=signal.action,
            confidence=signal.confidence,
        )

        if signal.action == "hold":
            return

        # Block new entries near market close (but allow close_position)
        if signal.action in ("buy", "sell") and pending.engine.should_stop_entries():
            log.info(
                "entry_blocked_near_close",
                symbol=pending.symbol,
                action=signal.action,
                confidence=signal.confidence,
            )
            return

        # Fire-and-forget Pushover notification for actionable signals
        if self._notifier:
            asyncio.create_task(
                self._notifier.notify_signal(
                    symbol=pending.symbol,
                    action=signal.action,
                    confidence=signal.confidence,
                    reasoning=signal.reasoning,
                    current_price=pending.current_price,
                )
            )

        # Execute trade
        await self._execute_signal(pending.symbol, signal)

    async def _execute_signal(self, symbol: str, signal) -> None:
        """Execute a trade based on the final signal."""
        contract_id = self._symbol_to_contract_id.get(symbol, 0)
        sym_cfg = next(
            (s for s in self._config.symbols
             if self._resolved_names.get(s.product_name) == symbol),
            None,
        )
        if not sym_cfg:
            return

        pinfo = self._product_info.get(contract_id)
        tick = pinfo.tick_size if pinfo else 0.25

        # Handle close_position action
        if signal.action == "close_position":
            await self._close_position_smart(symbol, signal)
            return

        action = "Buy" if signal.action == "buy" else "Sell"
        qty = 1  # Default to 1 contract

        # Risk check
        risk_result = self._risk_manager.check_can_trade(
            symbol=symbol,
            action=action,
            qty=qty,
            contract_id=contract_id,
            max_position_size=sym_cfg.max_position_size,
        )
        if not risk_result.approved:
            log.info(
                "trade_rejected_risk",
                symbol=symbol,
                reason=risk_result.reason,
            )
            return

        # Get current quote for entry pricing
        quote = self._get_latest_quote(symbol, contract_id)
        ref_price = (quote.last if quote else None) or 0
        bid = (quote.bid if quote else None) or ref_price
        ask = (quote.ask if quote else None) or ref_price

        # Entry: use AI-suggested entry if available, else passive (buy@bid, sell@ask)
        if signal.entry_price:
            entry_price = signal.entry_price
        else:
            entry_price = bid if action == "Buy" else ask

        # Stop and target: ALWAYS use config tick values from ref_price.
        # AI-suggested stop/target are logged in JSONL but not used for
        # bracket orders — config values define the user's risk parameters.
        if action == "Buy":
            target = ref_price + tick * sym_cfg.profit_target_ticks
            stop = ref_price - tick * sym_cfg.stop_loss_ticks
        else:
            target = ref_price - tick * sym_cfg.profit_target_ticks
            stop = ref_price + tick * sym_cfg.stop_loss_ticks

        # Execute with limit order retry logic
        if sym_cfg.use_bracket_orders:
            filled = await self._execute_limit_entry_with_retry(
                symbol=symbol,
                action=action,
                qty=qty,
                entry_price=entry_price,
                target=target,
                stop=stop,
                tick_size=tick,
            )
        else:
            filled = await self._execute_limit_entry_simple(
                symbol=symbol,
                action=action,
                qty=qty,
                entry_price=entry_price,
                tick_size=tick,
            )

        if filled:
            self._risk_manager.record_order_placed()

            # Record trade in database
            from src.data.models import TradeRecord

            trade = TradeRecord(
                symbol=symbol,
                action=action,
                entry_price=entry_price,
                qty=qty,
                entry_time=datetime.now(UTC),
                contract_id=contract_id,
                strategy_signal=signal.action,
                ai_action=signal.action,
                ai_confidence=signal.confidence,
                ai_reasoning=signal.reasoning[:500],
            )
            await self._db.insert_trade(trade)

    async def _execute_limit_entry_with_retry(
        self,
        symbol: str,
        action: str,
        qty: int,
        entry_price: float,
        target: float,
        stop: float,
        tick_size: float,
    ) -> bool:
        """Place a bracket limit entry order with retry logic.

        Attempts to fill at the given price, adjusting by 1 tick toward
        the market on each retry.  Falls back to a market bracket order
        if all limit attempts fail and config allows it.

        Returns True if an order was placed successfully.
        """
        strat = self._config.strategy
        price = entry_price

        for attempt in range(1, strat.limit_order_max_retries + 1):
            log.info(
                "limit_entry_attempt",
                symbol=symbol,
                action=action,
                attempt=attempt,
                price=price,
            )

            result = await self._order_manager.place_bracket_limit_order(
                symbol=symbol,
                action=action,
                qty=qty,
                entry_price=price,
                profit_target_price=target,
                stop_loss_price=stop,
            )

            order_id = result.get("orderId") or result.get("id", 0)
            if not order_id:
                failure = result.get("failureReason", "")
                log.warning(
                    "limit_entry_failed",
                    symbol=symbol,
                    attempt=attempt,
                    failure=failure,
                )
                break

            # Wait and check if filled
            await asyncio.sleep(strat.limit_order_retry_delay_seconds)

            if self._order_manager.is_order_filled(order_id):
                log.info(
                    "limit_entry_filled",
                    symbol=symbol,
                    action=action,
                    price=price,
                    attempt=attempt,
                )
                return True

            # Not filled — cancel and adjust price toward market
            await self._order_manager.cancel_order(order_id)
            await asyncio.sleep(0.3)  # Brief wait for cancellation

            # Adjust price: buy higher (toward ask), sell lower (toward bid)
            adjust = tick_size * strat.limit_order_price_adjust_ticks
            if action == "Buy":
                price += adjust
            else:
                price -= adjust

        # All limit attempts exhausted — fallback to market bracket
        if strat.limit_order_fallback_to_market:
            log.info("limit_entry_fallback_market", symbol=symbol, action=action)
            result = await self._order_manager.place_bracket_order(
                symbol=symbol,
                action=action,
                qty=qty,
                profit_target_price=target,
                stop_loss_price=stop,
            )
            failure = result.get("failureReason", "Success")
            if failure == "Success":
                return True
            log.warning(
                "market_fallback_failed",
                symbol=symbol,
                failure=failure,
            )

        return False

    async def _execute_limit_entry_simple(
        self,
        symbol: str,
        action: str,
        qty: int,
        entry_price: float,
        tick_size: float,
    ) -> bool:
        """Place a standalone limit order (no brackets) with retry logic.

        Returns True if an order was placed successfully.
        """
        strat = self._config.strategy
        price = entry_price

        for attempt in range(1, strat.limit_order_max_retries + 1):
            log.info(
                "limit_simple_attempt",
                symbol=symbol,
                action=action,
                attempt=attempt,
                price=price,
            )

            result = await self._order_manager.place_limit_order(
                symbol=symbol,
                action=action,
                qty=qty,
                price=price,
            )

            order_id = result.get("orderId") or result.get("id", 0)
            if not order_id:
                break

            await asyncio.sleep(strat.limit_order_retry_delay_seconds)

            if self._order_manager.is_order_filled(order_id):
                log.info(
                    "limit_simple_filled",
                    symbol=symbol,
                    action=action,
                    price=price,
                    attempt=attempt,
                )
                return True

            await self._order_manager.cancel_order(order_id)
            await asyncio.sleep(0.3)

            adjust = tick_size * strat.limit_order_price_adjust_ticks
            if action == "Buy":
                price += adjust
            else:
                price -= adjust

        # Fallback to market
        if strat.limit_order_fallback_to_market:
            log.info("limit_simple_fallback_market", symbol=symbol, action=action)
            result = await self._order_manager.place_market_order(
                symbol=symbol, action=action, qty=qty
            )
            failure = result.get("failureReason", "Success")
            if failure == "Success":
                return True

        return False

    async def _close_position_smart(self, symbol: str, signal) -> None:
        """Close an open position using limit order with retry logic.

        Steps:
        1. Cancel all existing orders for the symbol (bracket exits)
        2. Determine close side based on current position
        3. Limit order retry loop (sell at ask / buy at bid)
        4. Fallback: liquidate_symbol (market order)
        """
        contract_id = self._symbol_to_contract_id.get(symbol, 0)
        net_pos = self._position_manager.get_net_position(contract_id)
        if net_pos == 0:
            log.info("close_position_no_position", symbol=symbol)
            return

        pinfo = self._product_info.get(contract_id)
        tick = pinfo.tick_size if pinfo else 0.25

        log.info(
            "close_position_smart",
            symbol=symbol,
            net_pos=net_pos,
            reasoning=signal.reasoning[:200],
        )

        # Step 1: Cancel all existing orders (bracket exits)
        await self._order_manager.cancel_all_orders(symbol)
        await asyncio.sleep(0.5)

        # Step 2: Determine close side
        # Long position → Sell to close; Short position → Buy to close
        close_action = "Sell" if net_pos > 0 else "Buy"
        qty = abs(net_pos)

        # Step 3: Limit order retry loop
        quote = self._get_latest_quote(symbol, contract_id)
        ref_price = (quote.last if quote else None) or 0
        bid = (quote.bid if quote else None) or ref_price
        ask = (quote.ask if quote else None) or ref_price

        # Sell at ask (passive), Buy at bid (passive)
        price = ask if close_action == "Sell" else bid

        strat = self._config.strategy
        filled = False

        for attempt in range(1, strat.limit_order_max_retries + 1):
            log.info(
                "close_limit_attempt",
                symbol=symbol,
                action=close_action,
                attempt=attempt,
                price=price,
            )

            result = await self._order_manager.place_limit_order(
                symbol=symbol,
                action=close_action,
                qty=qty,
                price=price,
            )

            order_id = result.get("orderId") or result.get("id", 0)
            if not order_id:
                break

            await asyncio.sleep(strat.limit_order_retry_delay_seconds)

            if self._order_manager.is_order_filled(order_id):
                log.info(
                    "close_limit_filled",
                    symbol=symbol,
                    action=close_action,
                    price=price,
                    attempt=attempt,
                )
                filled = True
                break

            await self._order_manager.cancel_order(order_id)
            await asyncio.sleep(0.3)

            # Adjust: sell lower (toward bid), buy higher (toward ask)
            adjust = tick * strat.limit_order_price_adjust_ticks
            if close_action == "Sell":
                price -= adjust
            else:
                price += adjust

        # Step 4: Fallback to market liquidation
        if not filled:
            log.info("close_position_fallback_market", symbol=symbol)
            await self._order_manager.liquidate_symbol(symbol)

        self._risk_manager.record_order_placed()

        # Record in database
        from src.data.models import TradeRecord

        trade = TradeRecord(
            symbol=symbol,
            action=close_action,
            entry_price=price,
            qty=qty,
            entry_time=datetime.now(UTC),
            contract_id=contract_id,
            strategy_signal="close_position",
            ai_action="close_position",
            ai_confidence=signal.confidence,
            ai_reasoning=signal.reasoning[:500],
        )
        await self._db.insert_trade(trade)

    async def _handle_contract_rollover(
        self, sym_cfg, new_name: str, new_id: int
    ) -> None:
        """Hot-swap to a new front-month contract after rollover detection.

        Steps:
        1. Flatten any remaining position in the old contract
        2. Unsubscribe old symbol from market data provider
        3. Update all lookup maps
        4. Re-subscribe market data for new symbol
        """
        old_name = self._resolved_names.get(sym_cfg.product_name, "")
        old_id = self._symbol_to_contract_id.get(old_name, 0)

        log.warning(
            "contract_rollover_handling",
            product=sym_cfg.product_name,
            old_contract=old_name,
            new_contract=new_name,
        )

        # 1. Flatten any position in the old contract
        if old_id:
            net_pos = self._position_manager.get_net_position(old_id)
            if net_pos != 0:
                log.info(
                    "rollover_flattening_position",
                    symbol=old_name,
                    net_pos=net_pos,
                )
                await self._order_manager.cancel_all_orders(old_name)
                await self._order_manager.liquidate_symbol(old_name)
                await asyncio.sleep(1)

        # 2. Unsubscribe old symbol via provider
        if self._config.market_data_provider == "tradovate":
            from src.api.tradovate_market_provider import TradovateMarketDataProvider

            if isinstance(self._md_provider, TradovateMarketDataProvider):
                await self._md_provider.unsubscribe(old_name)
        elif self._config.market_data_provider == "schwab":
            from src.api.schwab_market_provider import SchwabMarketDataProvider

            if isinstance(self._md_provider, SchwabMarketDataProvider):
                old_sch = self._symbol_mapper.get_schwab_symbol(
                    sym_cfg.product_name
                )
                await self._md_provider.unsubscribe(old_sch)

        # 3. Update all lookup maps
        self._symbol_to_contract_id.pop(old_name, None)
        self._contract_id_to_symbol.pop(old_id, None)
        self._symbol_to_contract_id[new_name] = new_id
        self._contract_id_to_symbol[new_id] = new_name

        if old_id in self._product_info:
            self._product_info[new_id] = self._product_info.pop(old_id)

        self._order_manager.update_contract_mapping(old_name, new_name, new_id)

        engine = self._strategy_engines.pop(old_name, None)
        if engine:
            self._strategy_engines[new_name] = engine

        self._resolved_names[sym_cfg.product_name] = new_name
        sym_cfg.name = new_name

        # Update symbol mapper
        self._symbol_mapper.register(sym_cfg.product_name, new_name)

        # 4. Register new symbol in market data and re-subscribe
        self._market_data.register_symbol(new_name)

        if self._config.market_data_provider == "tradovate":
            from src.api.tradovate_market_provider import TradovateMarketDataProvider

            if isinstance(self._md_provider, TradovateMarketDataProvider):
                interval = self._config.strategy.bar_interval_minutes
                await self._md_provider.subscribe(
                    new_name, interval,
                    self._config.strategy.additional_timeframes,
                )
        elif self._config.market_data_provider == "schwab":
            from src.api.schwab_market_provider import SchwabMarketDataProvider

            if isinstance(self._md_provider, SchwabMarketDataProvider):
                new_sch = self._symbol_mapper.get_schwab_symbol(
                    sym_cfg.product_name
                )
                await self._md_provider.subscribe_additional(new_sch)

        log.info(
            "contract_rollover_complete",
            product=sym_cfg.product_name,
            new_contract=new_name,
            new_contract_id=new_id,
        )

    async def _flatten_symbol(self, symbol: str) -> None:
        """Flatten position for a symbol (cancel orders + liquidate)."""
        contract_id = self._symbol_to_contract_id.get(symbol, 0)
        net_pos = self._position_manager.get_net_position(contract_id)
        if net_pos == 0:
            return

        log.info("flattening_position", symbol=symbol, net_pos=net_pos)
        await self._order_manager.cancel_all_orders(symbol)
        await self._order_manager.liquidate_symbol(symbol)

    # ── Background Tasks ─────────────────────────────────────

    async def _token_renewal_task(self) -> None:
        """Background task for token renewal."""
        try:
            await self._auth.run_renewal_loop(self._shutdown_event)
        except Exception as e:
            log.error("token_renewal_failed", error=str(e))

    async def _health_check_task(self) -> None:
        """Periodically write a health file for Docker health checks."""
        while not self._shutdown_event.is_set():
            try:
                with open(self._config.health_file, "w") as f:
                    f.write(datetime.now(UTC).isoformat())
            except OSError:
                pass
            try:
                await asyncio.wait_for(
                    self._shutdown_event.wait(), timeout=30
                )
                break
            except TimeoutError:
                pass

    async def _daily_reset_task(self) -> None:
        """Reset daily counters at midnight UTC."""
        while not self._shutdown_event.is_set():
            now = datetime.now(UTC)
            # Calculate seconds until next midnight UTC
            tomorrow = now.replace(
                hour=0, minute=0, second=0, microsecond=0
            )
            if tomorrow <= now:
                tomorrow = tomorrow.replace(day=tomorrow.day + 1)
            wait_seconds = (tomorrow - now).total_seconds()

            try:
                await asyncio.wait_for(
                    self._shutdown_event.wait(), timeout=wait_seconds
                )
                break
            except TimeoutError:
                pass

            # Save daily summary before reset
            date_str = now.strftime("%Y-%m-%d")
            try:
                await self._db.insert_daily_summary(
                    date=date_str,
                    realized_pnl=self._position_manager.daily_pnl,
                    unrealized_pnl=0.0,
                    trade_count=self._position_manager.trade_count_today,
                    win_count=self._position_manager.win_count_today,
                    loss_count=self._position_manager.loss_count_today,
                    starting_balance=self._position_manager.starting_balance,
                )
            except Exception as e:
                log.warning("daily_summary_save_failed", error=str(e))

            # Save market data CSV
            for sym_cfg in self._config.symbols:
                symbol = self._resolved_names.get(
                    sym_cfg.product_name, sym_cfg.name
                )
                try:
                    await self._market_data.save_bars_to_csv(symbol, "5min")
                except Exception as e:
                    log.warning("csv_save_failed", symbol=symbol, error=str(e))

            # Check for contract rollovers
            if self._resolver:
                for sym_cfg in self._config.symbols:
                    try:
                        buffer = (
                            sym_cfg.contract_roll_buffer_days
                            or self._config.contract_roll_buffer_days
                        )
                        result = await self._resolver.check_rollover(
                            sym_cfg.product_name, roll_buffer_days=buffer
                        )
                        if result:
                            new_name, new_id = result
                            await self._handle_contract_rollover(
                                sym_cfg, new_name, new_id
                            )
                    except Exception as e:
                        log.warning(
                            "rollover_check_failed",
                            product=sym_cfg.product_name,
                            error=str(e),
                        )

            # Reset counters
            self._position_manager.reset_daily()
            self._risk_manager.reset_daily()
            log.info("daily_reset_complete", date=date_str)

    async def _csv_cache_task(self) -> None:
        """Periodically save bar data to CSV (every 30 min)."""
        while not self._shutdown_event.is_set():
            try:
                await asyncio.wait_for(
                    self._shutdown_event.wait(), timeout=1800
                )
                break
            except TimeoutError:
                pass

            for sym_cfg in self._config.symbols:
                symbol = self._resolved_names.get(
                    sym_cfg.product_name, sym_cfg.name
                )
                for tf_name in ["5min"] + list(
                    self._config.strategy.additional_timeframes.keys()
                ):
                    try:
                        await self._market_data.save_bars_to_csv(
                            symbol, tf_name
                        )
                    except Exception as e:
                        log.warning(
                            "csv_save_failed",
                            symbol=symbol,
                            timeframe=tf_name,
                            error=str(e),
                        )

    async def _eod_monitor_task(self) -> None:
        """Background task: periodically check for flatten conditions.

        Runs every 30 seconds.  When should_flatten() is True for any
        symbol and that symbol has an open position, flatten it.  This
        ensures positions are closed even if no new bar arrives near
        market close.
        """
        while not self._shutdown_event.is_set():
            try:
                await asyncio.wait_for(
                    self._shutdown_event.wait(), timeout=30
                )
                break  # Shutdown requested
            except TimeoutError:
                pass  # 30 seconds elapsed — run the check

            for symbol, engine in self._strategy_engines.items():
                try:
                    if engine.should_flatten():
                        contract_id = self._symbol_to_contract_id.get(symbol, 0)
                        net_pos = self._position_manager.get_net_position(
                            contract_id
                        )
                        if net_pos != 0:
                            log.warning(
                                "eod_monitor_flattening",
                                symbol=symbol,
                                net_pos=net_pos,
                            )
                            await self._flatten_symbol(symbol)

                            # Pushover notification for EOD flatten
                            if self._notifier:
                                asyncio.create_task(
                                    self._notifier.notify_eod_flatten(
                                        symbol=symbol,
                                        net_pos=net_pos,
                                    )
                                )
                except Exception as e:
                    log.error(
                        "eod_monitor_error",
                        symbol=symbol,
                        error=str(e),
                    )

    # ── Shutdown ──────────────────────────────────────────────

    async def shutdown(self) -> None:
        """Graceful shutdown: cancel orders, close connections."""
        log.info("bot_shutting_down")
        self._shutdown_event.set()

        # Cancel all open orders
        try:
            await self._order_manager.cancel_all_orders()
        except Exception as e:
            log.warning("shutdown_cancel_orders_failed", error=str(e))

        # Save final CSV data
        for sym_cfg in self._config.symbols:
            symbol = self._resolved_names.get(
                sym_cfg.product_name, sym_cfg.name
            )
            try:
                await self._market_data.save_bars_to_csv(symbol, "5min")
            except Exception:
                pass

        # Close market data provider
        if self._md_provider:
            try:
                await self._md_provider.close()
            except Exception:
                pass

        if self._trading_ws:
            try:
                await self._trading_ws.close()
            except Exception:
                pass

        # Close notifier
        if self._notifier:
            await self._notifier.close()

        # Close search provider
        if self._ai_advisor and getattr(self._ai_advisor, "_search", None):
            await self._ai_advisor._search.close()

        # Close REST client and auth
        await self._client.close()
        await self._auth.close()

        # Close database
        await self._db.close()

        # Remove health file
        try:
            os.remove(self._config.health_file)
        except OSError:
            pass

        log.info("bot_stopped")

    # ── Run ──────────────────────────────────────────────────

    async def run(self) -> None:
        """Main entry point: start, run background tasks, wait for shutdown."""
        await self.start()

        # Create background tasks
        tasks = [
            asyncio.create_task(self._token_renewal_task(), name="token_renewal"),
            asyncio.create_task(self._health_check_task(), name="health_check"),
            asyncio.create_task(self._daily_reset_task(), name="daily_reset"),
            asyncio.create_task(self._csv_cache_task(), name="csv_cache"),
            asyncio.create_task(self._eod_monitor_task(), name="eod_monitor"),
        ]

        # Wait for shutdown signal
        await self._shutdown_event.wait()

        # Cancel background tasks
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

        await self.shutdown()


def _setup_signal_handlers(bot: TradingBot) -> None:
    """Register SIGTERM/SIGINT handlers for graceful shutdown."""
    loop = asyncio.get_running_loop()

    def _signal_handler(sig: signal.Signals) -> None:
        log.info("signal_received", signal=sig.name)
        bot._shutdown_event.set()

    for sig in (signal.SIGTERM, signal.SIGINT):
        loop.add_signal_handler(sig, _signal_handler, sig)


async def async_main() -> None:
    """Async entry point."""
    config_path = os.environ.get("CONFIG_PATH", "/app/config/config.yaml")
    if not os.path.exists(config_path):
        # Try local path
        config_path = os.path.join(
            os.path.dirname(os.path.dirname(__file__)), "config", "config.yaml"
        )

    config = load_config(config_path)
    setup_logging(config.log_level, config.log_dir)
    log.info(
        "config_loaded",
        mode=config.mode,
        products=[s.product_name for s in config.symbols],
    )

    bot = TradingBot(config)
    _setup_signal_handlers(bot)

    try:
        await bot.run()
    except KeyboardInterrupt:
        bot._shutdown_event.set()
        await bot.shutdown()
    except Exception as e:
        log.error("fatal_error", error=str(e), exc_info=True)
        await bot.shutdown()
        sys.exit(1)


def main() -> None:
    """Synchronous entry point."""
    # Note: uvloop is incompatible with websockets v16 (additional_headers
    # parameter not supported in uvloop's create_connection). Use the
    # default asyncio event loop instead.
    asyncio.run(async_main())


if __name__ == "__main__":
    main()
