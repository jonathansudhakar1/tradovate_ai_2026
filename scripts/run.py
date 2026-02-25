#!/usr/bin/env python3
"""CLI entry point for the Tradovate AI Trading Bot (non-Docker usage).

Usage:
    python scripts/run.py start  [--config PATH] [--data-dir PATH] [--log-dir PATH] [--daemon]
    python scripts/run.py stop
    python scripts/run.py status
"""

from __future__ import annotations

import argparse
import asyncio
import os
import signal
import sys
import time

# ---------------------------------------------------------------------------
# Project root on sys.path so `from src.* import ...` works
# ---------------------------------------------------------------------------
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

# ── Defaults ──────────────────────────────────────────────────────────────

DEFAULT_CONFIG = os.path.join(PROJECT_ROOT, "config", "config.yaml")
DEFAULT_DATA_DIR = os.path.join(PROJECT_ROOT, "data")
DEFAULT_LOG_DIR = os.path.join(PROJECT_ROOT, "logs")


def _pid_file_path(data_dir: str | None = None) -> str:
    return os.path.join(data_dir or DEFAULT_DATA_DIR, "trader.pid")


# ── PID file utilities ────────────────────────────────────────────────────


def read_pid(data_dir: str | None = None) -> int | None:
    """Read PID from the PID file.  Returns None if not found or invalid."""
    try:
        with open(_pid_file_path(data_dir)) as f:
            return int(f.read().strip())
    except (FileNotFoundError, ValueError):
        return None


def write_pid(pid: int, data_dir: str | None = None) -> None:
    path = _pid_file_path(data_dir)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(str(pid))


def remove_pid(data_dir: str | None = None) -> None:
    try:
        os.remove(_pid_file_path(data_dir))
    except FileNotFoundError:
        pass


def is_process_alive(pid: int) -> bool:
    """Check whether a process with the given PID is running."""
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True  # exists but owned by another user
    except OSError:
        return False


# ── start command ─────────────────────────────────────────────────────────


def cmd_start(args: argparse.Namespace) -> None:
    """Start the trading bot."""
    from src.config import load_config

    data_dir = os.path.abspath(args.data_dir or DEFAULT_DATA_DIR)

    # Check for already-running instance
    existing = read_pid(data_dir)
    if existing and is_process_alive(existing):
        print(f"Bot is already running (PID {existing}).  Use 'stop' first.")
        sys.exit(1)

    # Load config and override Docker paths with local paths
    config = load_config(args.config)

    log_dir = os.path.abspath(args.log_dir or DEFAULT_LOG_DIR)
    config.data_dir = data_dir
    config.log_dir = log_dir
    config.health_file = os.path.join(data_dir, "health.lock")

    # Create local directories
    os.makedirs(data_dir, exist_ok=True)
    os.makedirs(os.path.join(data_dir, "cache"), exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)

    print(f"Config:   {args.config}")
    print(f"Mode:     {config.mode}")
    print(f"Symbols:  {[s.name for s in config.symbols]}")
    print(f"Data dir: {data_dir}")
    print(f"Log dir:  {log_dir}")

    if args.daemon:
        _start_daemon(config, data_dir)
    else:
        _start_foreground(config, data_dir)


def _start_foreground(config, data_dir: str) -> None:
    """Run the bot in the foreground (blocking)."""
    from src.main import TradingBot, _setup_signal_handlers
    from src.utils.logging import setup_logging

    setup_logging(config.log_level, config.log_dir)
    write_pid(os.getpid(), data_dir)

    print(f"Starting bot (PID {os.getpid()})…  Press Ctrl+C to stop.\n")

    async def _run() -> None:
        bot = TradingBot(config)
        _setup_signal_handlers(bot)
        try:
            await bot.run()
        except KeyboardInterrupt:
            bot._shutdown_event.set()
            await bot.shutdown()
        except Exception as e:
            print(f"Fatal error: {e}", file=sys.stderr)
            await bot.shutdown()
            sys.exit(1)
        finally:
            remove_pid(data_dir)

    try:
        import uvloop

        uvloop.install()
    except ImportError:
        pass

    asyncio.run(_run())


def _start_daemon(config, data_dir: str) -> None:
    """Double-fork into a background daemon."""
    # First fork
    pid = os.fork()
    if pid > 0:
        # Parent: wait for PID file to appear (up to 5 s)
        for _ in range(50):
            time.sleep(0.1)
            daemon_pid = read_pid(data_dir)
            if daemon_pid and daemon_pid != os.getpid():
                print(f"Bot started in background (PID {daemon_pid})")
                sys.exit(0)
        print("Bot started — PID file not yet written.  Check logs.")
        sys.exit(0)

    # Child: new session
    os.setsid()

    # Second fork (prevent re-acquiring controlling terminal)
    pid = os.fork()
    if pid > 0:
        sys.exit(0)

    # Redirect stdio
    log_path = os.path.join(config.log_dir, "trader.out")
    sys.stdout.flush()
    sys.stderr.flush()

    devnull = open(os.devnull, "r")
    log_out = open(log_path, "a")

    os.dup2(devnull.fileno(), sys.stdin.fileno())
    os.dup2(log_out.fileno(), sys.stdout.fileno())
    os.dup2(log_out.fileno(), sys.stderr.fileno())

    # Write daemon PID
    write_pid(os.getpid(), data_dir)

    from src.main import TradingBot, _setup_signal_handlers
    from src.utils.logging import setup_logging

    setup_logging(config.log_level, config.log_dir)

    async def _run() -> None:
        bot = TradingBot(config)
        _setup_signal_handlers(bot)
        try:
            await bot.run()
        except Exception:
            await bot.shutdown()
        finally:
            remove_pid(data_dir)

    try:
        import uvloop

        uvloop.install()
    except ImportError:
        pass

    asyncio.run(_run())


# ── stop command ──────────────────────────────────────────────────────────


def cmd_stop(args: argparse.Namespace) -> None:
    """Stop a running bot by sending SIGTERM."""
    pid = read_pid()
    if pid is None:
        print("No PID file found.  Bot may not be running.")
        sys.exit(1)

    if not is_process_alive(pid):
        print(f"Process {pid} is not running.  Cleaning up stale PID file.")
        remove_pid()
        sys.exit(1)

    print(f"Sending SIGTERM to PID {pid}…")
    os.kill(pid, signal.SIGTERM)

    # Wait up to 30 s (matches Docker stop_grace_period)
    for _ in range(60):
        time.sleep(0.5)
        if not is_process_alive(pid):
            print("Bot stopped successfully.")
            remove_pid()
            return

    print(
        f"Process {pid} did not exit within 30 s.  "
        "You may need to send SIGKILL manually."
    )
    sys.exit(1)


# ── status command ────────────────────────────────────────────────────────


def cmd_status(args: argparse.Namespace) -> None:
    """Check whether the bot is running."""
    pid = read_pid()

    if pid is None:
        print("Status: STOPPED (no PID file)")
        sys.exit(1)

    if not is_process_alive(pid):
        print(f"Status: STOPPED (stale PID file for PID {pid})")
        remove_pid()
        sys.exit(1)

    # Check health file freshness
    health_file = os.path.join(DEFAULT_DATA_DIR, "health.lock")
    if os.path.exists(health_file):
        age = time.time() - os.path.getmtime(health_file)
        if age < 60:
            health = f"healthy (last heartbeat {int(age)}s ago)"
        else:
            health = f"stale (last heartbeat {int(age)}s ago)"
    else:
        health = "no health file (bot may still be starting)"

    print(f"Status: RUNNING (PID {pid})")
    print(f"Health: {health}")
    sys.exit(0)


# ── CLI parser ────────────────────────────────────────────────────────────


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="run.py",
        description="Start, stop, or check status of the Tradovate AI Trading Bot",
    )
    sub = parser.add_subparsers(dest="command")

    # start
    start_p = sub.add_parser("start", help="Start the trading bot")
    start_p.add_argument(
        "--config",
        default=os.environ.get("CONFIG_PATH", DEFAULT_CONFIG),
        help="Path to config YAML file (default: config/config.yaml)",
    )
    start_p.add_argument(
        "--data-dir",
        default=None,
        help="Override data directory (default: ./data)",
    )
    start_p.add_argument(
        "--log-dir",
        default=None,
        help="Override log directory (default: ./logs)",
    )
    start_p.add_argument(
        "--daemon",
        action="store_true",
        help="Run in background as a daemon",
    )

    # stop
    sub.add_parser("stop", help="Stop a running bot daemon")

    # status
    sub.add_parser("status", help="Check if the bot is running")

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if not args.command:
        parser.print_help()
        sys.exit(1)

    dispatch = {
        "start": cmd_start,
        "stop": cmd_stop,
        "status": cmd_status,
    }

    handler = dispatch.get(args.command)
    if handler:
        handler(args)
    else:
        parser.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()
