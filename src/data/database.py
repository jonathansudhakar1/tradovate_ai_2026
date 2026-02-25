"""Async SQLite database for trade logging and persistence."""

from __future__ import annotations

import os
from datetime import UTC, datetime

import aiosqlite

from src.data.models import TradeRecord
from src.utils.logging import get_logger

log = get_logger("trader.db")

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS trades (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    symbol TEXT NOT NULL,
    contract_id INTEGER NOT NULL,
    action TEXT NOT NULL,
    entry_price REAL NOT NULL,
    exit_price REAL,
    qty INTEGER NOT NULL,
    pnl REAL,
    fees REAL DEFAULT 0,
    entry_time TEXT NOT NULL,
    exit_time TEXT,
    entry_order_id INTEGER,
    exit_order_id INTEGER,
    strategy_signal TEXT,
    ai_action TEXT,
    ai_confidence REAL,
    ai_reasoning TEXT,
    created_at TEXT DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS orders (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    tradovate_order_id INTEGER UNIQUE NOT NULL,
    account_id INTEGER NOT NULL,
    contract_id INTEGER NOT NULL,
    symbol TEXT NOT NULL,
    action TEXT NOT NULL,
    order_type TEXT NOT NULL,
    status TEXT NOT NULL,
    price REAL,
    stop_price REAL,
    qty INTEGER NOT NULL,
    filled_qty INTEGER DEFAULT 0,
    failure_reason TEXT,
    is_bracket_child INTEGER DEFAULT 0,
    parent_order_id INTEGER,
    created_at TEXT NOT NULL,
    updated_at TEXT DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS position_snapshots (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    symbol TEXT NOT NULL,
    contract_id INTEGER NOT NULL,
    net_pos INTEGER NOT NULL,
    net_price REAL NOT NULL,
    unrealized_pnl REAL,
    timestamp TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS daily_summaries (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    date TEXT UNIQUE NOT NULL,
    starting_balance REAL,
    ending_balance REAL,
    realized_pnl REAL NOT NULL,
    unrealized_pnl REAL,
    total_fees REAL DEFAULT 0,
    trade_count INTEGER NOT NULL,
    win_count INTEGER NOT NULL,
    loss_count INTEGER NOT NULL,
    win_rate REAL,
    max_drawdown REAL,
    largest_win REAL,
    largest_loss REAL,
    created_at TEXT DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS ai_decisions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    symbol TEXT NOT NULL,
    timestamp TEXT NOT NULL,
    prompt_summary TEXT NOT NULL,
    response_json TEXT NOT NULL,
    action TEXT NOT NULL,
    confidence REAL NOT NULL,
    reasoning TEXT,
    was_executed INTEGER DEFAULT 0,
    model_used TEXT,
    tokens_used INTEGER,
    created_at TEXT DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS fills (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    tradovate_fill_id INTEGER UNIQUE,
    order_id INTEGER NOT NULL,
    contract_id INTEGER NOT NULL,
    action TEXT NOT NULL,
    qty INTEGER NOT NULL,
    price REAL NOT NULL,
    timestamp TEXT NOT NULL,
    created_at TEXT DEFAULT (datetime('now'))
);

CREATE INDEX IF NOT EXISTS idx_trades_symbol_date ON trades(symbol, entry_time);
CREATE INDEX IF NOT EXISTS idx_orders_symbol ON orders(symbol, created_at);
CREATE INDEX IF NOT EXISTS idx_orders_status ON orders(status);
CREATE INDEX IF NOT EXISTS idx_ai_decisions_symbol ON ai_decisions(symbol, timestamp);
CREATE INDEX IF NOT EXISTS idx_fills_order ON fills(order_id);
CREATE INDEX IF NOT EXISTS idx_daily_summaries_date ON daily_summaries(date);
"""


class Database:
    def __init__(self, db_path: str = "/app/data/trades.db") -> None:
        self._db_path = db_path
        self._db: aiosqlite.Connection | None = None

    async def initialize(self) -> None:
        os.makedirs(os.path.dirname(self._db_path), exist_ok=True)
        self._db = await aiosqlite.connect(self._db_path)
        self._db.row_factory = aiosqlite.Row
        await self._db.execute("PRAGMA journal_mode=WAL")
        await self._db.execute("PRAGMA foreign_keys=ON")
        await self._db.executescript(SCHEMA_SQL)
        await self._db.commit()
        log.info("database_initialized", path=self._db_path)

    async def close(self) -> None:
        if self._db:
            await self._db.close()
            self._db = None

    @property
    def db(self) -> aiosqlite.Connection:
        if self._db is None:
            raise RuntimeError("Database not initialized")
        return self._db

    # ── Trades ──────────────────────────────────────────────

    async def insert_trade(self, trade: TradeRecord) -> int:
        cursor = await self.db.execute(
            """INSERT INTO trades (symbol, contract_id, action, entry_price, exit_price,
               qty, pnl, fees, entry_time, exit_time, entry_order_id, exit_order_id,
               strategy_signal, ai_action, ai_confidence, ai_reasoning)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                trade.symbol,
                trade.contract_id,
                trade.action,
                trade.entry_price,
                trade.exit_price,
                trade.qty,
                trade.pnl,
                trade.fees,
                trade.entry_time.isoformat(),
                trade.exit_time.isoformat() if trade.exit_time else None,
                trade.entry_order_id,
                trade.exit_order_id,
                trade.strategy_signal,
                trade.ai_action,
                trade.ai_confidence,
                trade.ai_reasoning,
            ),
        )
        await self.db.commit()
        return cursor.lastrowid  # type: ignore[return-value]

    async def update_trade_exit(
        self,
        trade_id: int,
        exit_price: float,
        exit_time: datetime,
        pnl: float,
        fees: float = 0.0,
        exit_order_id: int | None = None,
    ) -> None:
        await self.db.execute(
            """UPDATE trades SET exit_price=?, exit_time=?, pnl=?, fees=?,
               exit_order_id=? WHERE id=?""",
            (exit_price, exit_time.isoformat(), pnl, fees, exit_order_id, trade_id),
        )
        await self.db.commit()

    async def get_recent_trades(
        self, symbol: str, limit: int = 10
    ) -> list[dict]:
        cursor = await self.db.execute(
            "SELECT * FROM trades WHERE symbol=? ORDER BY entry_time DESC LIMIT ?",
            (symbol, limit),
        )
        rows = await cursor.fetchall()
        return [dict(r) for r in rows]

    async def get_daily_trades(self, symbol: str, date: str) -> list[dict]:
        cursor = await self.db.execute(
            "SELECT * FROM trades WHERE symbol=? AND entry_time LIKE ? ORDER BY entry_time",
            (symbol, f"{date}%"),
        )
        rows = await cursor.fetchall()
        return [dict(r) for r in rows]

    # ── Orders ──────────────────────────────────────────────

    async def insert_order(self, order: dict) -> int:
        cursor = await self.db.execute(
            """INSERT OR REPLACE INTO orders (tradovate_order_id, account_id, contract_id,
               symbol, action, order_type, status, price, stop_price, qty, filled_qty,
               failure_reason, is_bracket_child, parent_order_id, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                order["tradovate_order_id"],
                order["account_id"],
                order["contract_id"],
                order["symbol"],
                order["action"],
                order["order_type"],
                order["status"],
                order.get("price"),
                order.get("stop_price"),
                order["qty"],
                order.get("filled_qty", 0),
                order.get("failure_reason"),
                order.get("is_bracket_child", 0),
                order.get("parent_order_id"),
                order.get("created_at", datetime.now(UTC).isoformat()),
            ),
        )
        await self.db.commit()
        return cursor.lastrowid  # type: ignore[return-value]

    async def update_order_status(
        self, tradovate_order_id: int, status: str, filled_qty: int | None = None
    ) -> None:
        if filled_qty is not None:
            await self.db.execute(
                "UPDATE orders SET status=?, filled_qty=?, updated_at=datetime('now') WHERE tradovate_order_id=?",
                (status, filled_qty, tradovate_order_id),
            )
        else:
            await self.db.execute(
                "UPDATE orders SET status=?, updated_at=datetime('now') WHERE tradovate_order_id=?",
                (status, tradovate_order_id),
            )
        await self.db.commit()

    # ── Daily Summaries ─────────────────────────────────────

    async def insert_daily_summary(
        self,
        date: str,
        realized_pnl: float,
        unrealized_pnl: float,
        trade_count: int,
        win_count: int,
        loss_count: int,
        starting_balance: float | None = None,
        ending_balance: float | None = None,
        total_fees: float = 0.0,
        max_drawdown: float | None = None,
        largest_win: float | None = None,
        largest_loss: float | None = None,
    ) -> None:
        win_rate = win_count / trade_count if trade_count > 0 else 0.0
        await self.db.execute(
            """INSERT OR REPLACE INTO daily_summaries
               (date, starting_balance, ending_balance, realized_pnl, unrealized_pnl,
                total_fees, trade_count, win_count, loss_count, win_rate,
                max_drawdown, largest_win, largest_loss)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                date,
                starting_balance,
                ending_balance,
                realized_pnl,
                unrealized_pnl,
                total_fees,
                trade_count,
                win_count,
                loss_count,
                win_rate,
                max_drawdown,
                largest_win,
                largest_loss,
            ),
        )
        await self.db.commit()

    async def get_daily_summary(self, date: str) -> dict | None:
        cursor = await self.db.execute(
            "SELECT * FROM daily_summaries WHERE date=?", (date,)
        )
        row = await cursor.fetchone()
        return dict(row) if row else None

    # ── AI Decisions ────────────────────────────────────────

    async def insert_ai_decision(
        self,
        symbol: str,
        timestamp: datetime,
        prompt_summary: str,
        response_json: str,
        action: str,
        confidence: float,
        reasoning: str | None = None,
        model_used: str | None = None,
        tokens_used: int | None = None,
    ) -> int:
        cursor = await self.db.execute(
            """INSERT INTO ai_decisions (symbol, timestamp, prompt_summary,
               response_json, action, confidence, reasoning, model_used, tokens_used)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                symbol,
                timestamp.isoformat(),
                prompt_summary,
                response_json,
                action,
                confidence,
                reasoning,
                model_used,
                tokens_used,
            ),
        )
        await self.db.commit()
        return cursor.lastrowid  # type: ignore[return-value]

    async def mark_ai_decision_executed(self, decision_id: int) -> None:
        await self.db.execute(
            "UPDATE ai_decisions SET was_executed=1 WHERE id=?", (decision_id,)
        )
        await self.db.commit()

    # ── Fills ───────────────────────────────────────────────

    async def insert_fill(self, fill: dict) -> int:
        cursor = await self.db.execute(
            """INSERT OR IGNORE INTO fills (tradovate_fill_id, order_id, contract_id,
               action, qty, price, timestamp)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (
                fill.get("tradovate_fill_id"),
                fill["order_id"],
                fill["contract_id"],
                fill["action"],
                fill["qty"],
                fill["price"],
                fill["timestamp"],
            ),
        )
        await self.db.commit()
        return cursor.lastrowid  # type: ignore[return-value]

    # ── Position Snapshots ──────────────────────────────────

    async def insert_position_snapshot(
        self,
        symbol: str,
        contract_id: int,
        net_pos: int,
        net_price: float,
        unrealized_pnl: float,
        timestamp: datetime,
    ) -> None:
        await self.db.execute(
            """INSERT INTO position_snapshots (symbol, contract_id, net_pos,
               net_price, unrealized_pnl, timestamp)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (symbol, contract_id, net_pos, net_price, unrealized_pnl, timestamp.isoformat()),
        )
        await self.db.commit()
