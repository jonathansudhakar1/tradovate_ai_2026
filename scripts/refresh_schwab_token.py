#!/usr/bin/env python3
"""Refresh the Schwab OAuth2 token.

Run this at least once every 7 days to keep the refresh token alive.
If the token file exists and is still valid, it refreshes silently.
If expired, it opens a browser for re-authorization.

Usage:
    python scripts/refresh_schwab_token.py
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import load_config


async def main() -> None:
    config_path = str(Path(__file__).resolve().parent.parent / "config" / "config.yaml")
    config = load_config(config_path)

    if config.schwab is None:
        print("No schwab credentials in config/config.yaml")
        sys.exit(1)

    token_path = str(Path(config.schwab.token_path).expanduser())
    app_key = config.schwab.app_key
    app_secret = config.schwab.app_secret.get_secret_value()
    callback_url = config.schwab.callback_url

    # Show token age if file exists
    if os.path.exists(token_path):
        mtime = os.path.getmtime(token_path)
        age_hours = (datetime.now(timezone.utc).timestamp() - mtime) / 3600
        print(f"Token file: {token_path}")
        print(f"Last updated: {age_hours:.1f} hours ago")
        if age_hours > 168:  # 7 days
            print("WARNING: Token is older than 7 days — refresh token likely expired.")
            print("A browser window will open for re-authorization.")
    else:
        print(f"No token file at {token_path} — will create one via browser OAuth.")

    import schwab.auth

    try:
        # client_from_token_file auto-refreshes the access token if refresh token is valid
        if os.path.exists(token_path):
            client = schwab.auth.client_from_token_file(
                token_path=token_path,
                api_key=app_key,
                app_secret=app_secret,
                asyncio=True,
            )
            print("Token refreshed successfully (from existing token file).")
        else:
            client = schwab.auth.easy_client(
                api_key=app_key,
                app_secret=app_secret,
                callback_url=callback_url,
                token_path=token_path,
                asyncio=True,
            )
            print("New token created via browser OAuth.")

        # Verify the token works by making an API call
        resp = await client.get_account_numbers()
        data = resp.json()
        if data:
            print(f"Verified — account: {data[0].get('accountNumber', '?')}")
        else:
            print("Warning: No accounts returned. Token may be invalid.")

    except Exception as e:
        error_msg = str(e)
        if "RefreshTokenExpired" in error_msg or "refresh" in error_msg.lower():
            print(f"\nRefresh token expired. Deleting stale token and re-authorizing...")
            os.remove(token_path)
            client = schwab.auth.easy_client(
                api_key=app_key,
                app_secret=app_secret,
                callback_url=callback_url,
                token_path=token_path,
                asyncio=True,
            )
            print("New token created via browser OAuth.")
            resp = await client.get_account_numbers()
            data = resp.json()
            if data:
                print(f"Verified — account: {data[0].get('accountNumber', '?')}")
        else:
            print(f"Error: {e}")
            sys.exit(1)


if __name__ == "__main__":
    asyncio.run(main())
