"""Tests for the SQLite database layer."""

import os
import tempfile
from datetime import datetime

import pytest
import pytest_asyncio

from src.data.database import Database
from src.data.models import TradeRecord


@pytest_asyncio.fixture
async def db():
    """Create a temporary database for each test."""
    fd, path = tempfile.mkstemp(suffix=".db")
    os.close(fd)
    database = Database(db_path=path)
    await database.initialize()
    yield database
    await database.close()
    os.unlink(path)


@pytest.mark.asyncio
async def test_initialize_creates_tables(db: Database):
    cursor = await db.db.execute(
        "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name"
    )
    tables = [row[0] for row in await cursor.fetchall()]
    assert "trades" in tables
    assert "orders" in tables
    assert "position_snapshots" in tables
    assert "daily_summaries" in tables
    assert "ai_decisions" in tables
    assert "fills" in tables


@pytest.mark.asyncio
async def test_insert_and_get_trade(db: Database):
    trade = TradeRecord(
        symbol="ESH6",
        contract_id=12345,
        action="Buy",
        entry_price=5100.25,
        qty=1,
        entry_time=datetime(2026, 2, 14, 15, 30, 0),
        strategy_signal='{"ema": "bullish"}',
        ai_action="buy",
        ai_confidence=0.85,
        ai_reasoning="Strong trend",
    )
    trade_id = await db.insert_trade(trade)
    assert trade_id is not None
    assert trade_id > 0

    trades = await db.get_recent_trades("ESH6", limit=5)
    assert len(trades) == 1
    assert trades[0]["entry_price"] == 5100.25
    assert trades[0]["action"] == "Buy"
    assert trades[0]["exit_price"] is None


@pytest.mark.asyncio
async def test_update_trade_exit(db: Database):
    trade = TradeRecord(
        symbol="ESH6",
        contract_id=12345,
        action="Buy",
        entry_price=5100.00,
        qty=1,
        entry_time=datetime(2026, 2, 14, 15, 30, 0),
    )
    trade_id = await db.insert_trade(trade)

    await db.update_trade_exit(
        trade_id=trade_id,
        exit_price=5102.00,
        exit_time=datetime(2026, 2, 14, 15, 45, 0),
        pnl=100.0,
        fees=4.50,
    )

    trades = await db.get_recent_trades("ESH6")
    assert trades[0]["exit_price"] == 5102.00
    assert trades[0]["pnl"] == 100.0
    assert trades[0]["fees"] == 4.50


@pytest.mark.asyncio
async def test_insert_order(db: Database):
    order = {
        "tradovate_order_id": 99999,
        "account_id": 1,
        "contract_id": 12345,
        "symbol": "ESH6",
        "action": "Buy",
        "order_type": "Market",
        "status": "Working",
        "qty": 1,
    }
    order_id = await db.insert_order(order)
    assert order_id > 0


@pytest.mark.asyncio
async def test_update_order_status(db: Database):
    order = {
        "tradovate_order_id": 88888,
        "account_id": 1,
        "contract_id": 12345,
        "symbol": "ESH6",
        "action": "Sell",
        "order_type": "Limit",
        "status": "Working",
        "price": 5100.00,
        "qty": 1,
    }
    await db.insert_order(order)
    await db.update_order_status(88888, "Filled", filled_qty=1)

    cursor = await db.db.execute(
        "SELECT status, filled_qty FROM orders WHERE tradovate_order_id=?",
        (88888,),
    )
    row = await cursor.fetchone()
    assert row[0] == "Filled"
    assert row[1] == 1


@pytest.mark.asyncio
async def test_daily_summary(db: Database):
    await db.insert_daily_summary(
        date="2026-02-14",
        realized_pnl=250.0,
        unrealized_pnl=50.0,
        trade_count=10,
        win_count=7,
        loss_count=3,
        starting_balance=10000.0,
        ending_balance=10300.0,
    )
    summary = await db.get_daily_summary("2026-02-14")
    assert summary is not None
    assert summary["realized_pnl"] == 250.0
    assert summary["win_rate"] == 0.7
    assert summary["trade_count"] == 10


@pytest.mark.asyncio
async def test_ai_decision(db: Database):
    dec_id = await db.insert_ai_decision(
        symbol="ESH6",
        timestamp=datetime(2026, 2, 14, 16, 0, 0),
        prompt_summary="EMA bullish, StochRSI oversold...",
        response_json='{"action":"buy","confidence":0.8}',
        action="buy",
        confidence=0.8,
        reasoning="Strong buy signal",
        model_used="claude-sonnet-4-20250514",
        tokens_used=500,
    )
    assert dec_id > 0
    await db.mark_ai_decision_executed(dec_id)

    cursor = await db.db.execute(
        "SELECT was_executed FROM ai_decisions WHERE id=?", (dec_id,)
    )
    row = await cursor.fetchone()
    assert row[0] == 1


@pytest.mark.asyncio
async def test_insert_fill(db: Database):
    fill = {
        "tradovate_fill_id": 77777,
        "order_id": 99999,
        "contract_id": 12345,
        "action": "Buy",
        "qty": 1,
        "price": 5100.25,
        "timestamp": "2026-02-14T15:30:00Z",
    }
    fill_id = await db.insert_fill(fill)
    assert fill_id > 0


@pytest.mark.asyncio
async def test_position_snapshot(db: Database):
    await db.insert_position_snapshot(
        symbol="ESH6",
        contract_id=12345,
        net_pos=1,
        net_price=5100.00,
        unrealized_pnl=50.0,
        timestamp=datetime(2026, 2, 14, 16, 0, 0),
    )
    cursor = await db.db.execute("SELECT * FROM position_snapshots")
    rows = await cursor.fetchall()
    assert len(rows) == 1


@pytest.mark.asyncio
async def test_get_daily_trades(db: Database):
    for i in range(3):
        trade = TradeRecord(
            symbol="ESH6",
            contract_id=12345,
            action="Buy",
            entry_price=5100.00 + i,
            qty=1,
            entry_time=datetime(2026, 2, 14, 15, 30 + i, 0),
        )
        await db.insert_trade(trade)

    trades = await db.get_daily_trades("ESH6", "2026-02-14")
    assert len(trades) == 3
