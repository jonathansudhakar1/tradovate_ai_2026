"""Authentication and token management for Tradovate API."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta

import aiohttp

from src.config import AppConfig
from src.utils.logging import get_logger

log = get_logger("trader.auth")


class AuthenticationError(Exception):
    pass


class AuthManager:
    def __init__(self, config: AppConfig) -> None:
        self._config = config
        self._access_token: str | None = None
        self._md_access_token: str | None = None
        self._expiration_time: datetime | None = None
        self._user_id: int | None = None
        self._lock = asyncio.Lock()
        self._session: aiohttp.ClientSession | None = None

    @property
    def access_token(self) -> str:
        if self._access_token is None:
            raise AuthenticationError("Not authenticated")
        return self._access_token

    @property
    def md_access_token(self) -> str:
        if self._md_access_token is None:
            raise AuthenticationError("Not authenticated")
        return self._md_access_token

    @property
    def user_id(self) -> int:
        if self._user_id is None:
            raise AuthenticationError("Not authenticated")
        return self._user_id

    @property
    def is_authenticated(self) -> bool:
        return self._access_token is not None

    @property
    def headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self.access_token}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        }

    async def _get_session(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession(
                timeout=aiohttp.ClientTimeout(total=30)
            )
        return self._session

    async def authenticate(self) -> None:
        """Acquire a new access token from Tradovate."""
        async with self._lock:
            creds = self._config.tradovate
            body = {
                "name": creds.name,
                "password": creds.password.get_secret_value(),
                "appId": creds.app_id,
                "appVersion": creds.app_version,
                "cid": creds.cid,
                "sec": creds.sec.get_secret_value(),
                "deviceId": creds.device_id,
            }

            url = f"{self._config.base_url}/auth/accesstokenrequest"
            session = await self._get_session()

            for attempt in range(3):
                try:
                    async with session.post(url, json=body) as resp:
                        data = await resp.json()
                except Exception as e:
                    log.error(
                        "auth_request_failed",
                        attempt=attempt + 1,
                        error=str(e),
                    )
                    if attempt < 2:
                        await asyncio.sleep(10)
                        continue
                    raise AuthenticationError(f"Auth request failed: {e}") from e

                # Handle penalty ticket (rate limiting on auth)
                if "p-ticket" in data:
                    wait_secs = data.get("p-time", 5)
                    log.warning("auth_penalty", wait_seconds=wait_secs)
                    await asyncio.sleep(wait_secs)
                    body["p-ticket"] = data["p-ticket"]
                    continue

                if data.get("errorText"):
                    raise AuthenticationError(data["errorText"])

                self._access_token = data["accessToken"]
                self._md_access_token = data.get("mdAccessToken", self._access_token)
                self._user_id = data["userId"]
                exp_str = data.get("expirationTime", "")
                if exp_str:
                    self._expiration_time = datetime.fromisoformat(
                        exp_str.replace("Z", "+00:00")
                    )
                else:
                    self._expiration_time = datetime.now(UTC) + timedelta(minutes=85)

                log.info(
                    "authenticated",
                    user_id=self._user_id,
                    user_name=data.get("name"),
                    expires=self._expiration_time.isoformat(),
                )

                # Dual-auth: get live mdAccessToken when in demo mode
                if (
                    self._config.md_auth_mode == "live"
                    and self._config.mode == "demo"
                ):
                    await self._acquire_live_md_token(session, body)

                return

            raise AuthenticationError("Failed to authenticate after 3 attempts")

    async def _acquire_live_md_token(
        self,
        session: aiohttp.ClientSession,
        body: dict,
    ) -> None:
        """Authenticate against the live API to get an mdAccessToken with CME data.

        Falls back to the demo mdAccessToken if the live auth fails.
        """
        live_url = f"{self._config.live_base_url}/auth/accesstokenrequest"
        live_body = {k: v for k, v in body.items() if k != "p-ticket"}
        log.info("live_md_auth_starting")

        for attempt in range(3):
            try:
                async with session.post(live_url, json=live_body) as resp:
                    data = await resp.json()
            except Exception as e:
                log.warning("live_md_auth_request_failed", attempt=attempt + 1, error=str(e))
                if attempt < 2:
                    await asyncio.sleep(5)
                    continue
                log.warning("live_md_auth_failed_fallback_to_demo")
                return

            # Handle penalty ticket
            if "p-ticket" in data:
                wait_secs = data.get("p-time", 5)
                captcha = data.get("p-captcha", False)
                if captcha:
                    log.error(
                        "live_md_auth_captcha_required",
                        msg="Too many live auth attempts. Please try again in ~1 hour.",
                    )
                    return
                log.warning("live_md_auth_penalty", wait_seconds=wait_secs)
                await asyncio.sleep(wait_secs)
                live_body["p-ticket"] = data["p-ticket"]
                continue

            if data.get("errorText"):
                error = data["errorText"]
                log.warning("live_md_auth_error", error=error)
                if "2-factor" in error.lower() or "new machine" in error.lower():
                    log.error(
                        "live_md_auth_2fa_required",
                        msg="Check your email to approve this device for live API, then re-run.",
                    )
                return

            live_md_token = data.get("mdAccessToken")
            if live_md_token:
                self._md_access_token = live_md_token
                log.info(
                    "live_md_auth_success",
                    has_market_data=data.get("hasMarketData"),
                )
            else:
                log.warning("live_md_auth_no_md_token", msg="Live response missing mdAccessToken")
            return

        log.warning("live_md_auth_failed_after_retries")

    async def renew_token(self) -> None:
        """Renew the current access token."""
        async with self._lock:
            if not self._access_token:
                log.warning("renew_skipped_no_token")
                return

            url = f"{self._config.base_url}/auth/renewaccesstoken"
            session = await self._get_session()

            try:
                async with session.get(
                    url,
                    headers={
                        "Authorization": f"Bearer {self._access_token}",
                        "Content-Type": "application/json",
                    },
                ) as resp:
                    data = await resp.json()
            except Exception as e:
                log.error("renew_failed", error=str(e))
                # Fall back to full auth
                await self._force_reauthenticate()
                return

            if data.get("errorText"):
                log.error("renew_error", error=data["errorText"])
                await self._force_reauthenticate()
                return

            self._access_token = data["accessToken"]
            exp_str = data.get("expirationTime", "")
            if exp_str:
                self._expiration_time = datetime.fromisoformat(
                    exp_str.replace("Z", "+00:00")
                )
            else:
                self._expiration_time = datetime.now(UTC) + timedelta(minutes=85)

            log.info("token_renewed", expires=self._expiration_time.isoformat())

    async def _force_reauthenticate(self) -> None:
        """Release lock and re-authenticate from scratch."""
        self._access_token = None
        # Release lock temporarily for full auth
        try:
            # authenticate() acquires its own lock, so we call it outside the lock
            pass
        except Exception:
            pass
        # We'll handle this at the caller level
        log.warning("forcing_reauthentication")

    async def run_renewal_loop(self, shutdown_event: asyncio.Event) -> None:
        """Background task that renews the token before expiration."""
        while not shutdown_event.is_set():
            try:
                if self._expiration_time:
                    now = datetime.now(UTC)
                    time_until_expiry = (self._expiration_time - now).total_seconds()
                    # Renew 15 minutes before expiration
                    sleep_time = max(time_until_expiry - 900, 60)
                else:
                    sleep_time = 4500  # 75 minutes default

                try:
                    await asyncio.wait_for(
                        shutdown_event.wait(), timeout=sleep_time
                    )
                    break  # shutdown requested
                except asyncio.TimeoutError:
                    pass

                log.info("renewing_token")
                await self.renew_token()
                if not self._access_token:
                    # Renewal failed and cleared token, need full re-auth
                    await self.authenticate()

            except Exception as e:
                log.error("renewal_loop_error", error=str(e))
                await asyncio.sleep(60)

    async def close(self) -> None:
        if self._session and not self._session.closed:
            await self._session.close()
