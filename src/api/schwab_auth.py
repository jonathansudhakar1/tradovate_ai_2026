"""Schwab OAuth2 authentication manager using schwab-py.

Handles token management, client creation, and account hash retrieval.
Token auto-refreshes via schwab-py (30-min access, 7-day refresh).
"""

from __future__ import annotations

import os
from pathlib import Path

import schwab
import schwab.auth
import schwab.streaming
from schwab.client import AsyncClient

from src.utils.logging import get_logger

log = get_logger("trader.schwab_auth")


class SchwabAuth:
    """Manages Schwab OAuth2 authentication and client lifecycle."""

    def __init__(
        self,
        app_key: str,
        app_secret: str,
        callback_url: str = "https://127.0.0.1:8182/",
        token_path: str = "~/.sch/token.json",
    ) -> None:
        self._app_key = app_key
        self._app_secret = app_secret
        self._callback_url = callback_url
        self._token_path = str(Path(token_path).expanduser())
        self._client: AsyncClient | None = None
        self._account_hash: str | None = None

    @property
    def client(self) -> AsyncClient:
        """The authenticated Schwab client. Call authenticate() first."""
        if self._client is None:
            raise RuntimeError("Not authenticated. Call authenticate() first.")
        return self._client

    @property
    def account_hash(self) -> str | None:
        """The account hash needed for StreamClient. Available after authenticate()."""
        return self._account_hash

    async def authenticate(self) -> None:
        """Authenticate with Schwab.

        Tries to load existing token file first (auto-refreshes if expired).
        Falls back to browser-based OAuth flow if no token file exists.
        """
        os.makedirs(os.path.dirname(self._token_path), exist_ok=True)

        if os.path.exists(self._token_path):
            log.info("schwab_auth_from_token", token_path=self._token_path)
            self._client = schwab.auth.client_from_token_file(
                token_path=self._token_path,
                api_key=self._app_key,
                app_secret=self._app_secret,
                asyncio=True,
            )
        else:
            log.info("schwab_auth_manual_flow", token_path=self._token_path)
            self._client = schwab.auth.easy_client(
                api_key=self._app_key,
                app_secret=self._app_secret,
                callback_url=self._callback_url,
                token_path=self._token_path,
                asyncio=True,
            )

        # Fetch account hash (needed for StreamClient)
        await self._fetch_account_hash()
        log.info("schwab_authenticated", account_hash=self._account_hash)

    async def _fetch_account_hash(self) -> None:
        """Get the account hash from Schwab API."""
        resp = await self.client.get_account_numbers()
        data = resp.json()
        if data:
            self._account_hash = data[0].get("hashValue")
            log.info(
                "schwab_account_hash",
                account_number=data[0].get("accountNumber", "?"),
            )

    async def create_stream_client(self) -> schwab.streaming.StreamClient:
        """Create a new StreamClient for WebSocket streaming."""
        return schwab.streaming.StreamClient(
            self.client, account_id=self._account_hash
        )
