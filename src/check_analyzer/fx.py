import logging
from datetime import date
from decimal import Decimal

import httpx

logger = logging.getLogger(__name__)

API_URL = "https://api.frankfurter.app"


class FxRateProvider:
    """
    Currency rate to the base (EUR by default) on the purchase date.
    Source — Frankfurter (ECB data). On non-trading days ECB returns the previous trading day's rate.
    For currencies not in the feed (e.g. RUB post-2022), returns None — stored as NULL,
    and analytics excludes such receipts from base-currency aggregates.
    """

    def __init__(self, base: str = "EUR", timeout_sec: float = 10.0) -> None:
        self._base = base.upper()
        self._client = httpx.AsyncClient(timeout=timeout_sec)

    async def rate_to_base(self, from_currency: str, on_date: date) -> Decimal | None:
        from_currency = from_currency.upper()
        if from_currency == self._base:
            return Decimal("1")
        url = f"{API_URL}/{on_date.isoformat()}"
        try:
            r = await self._client.get(url, params={"from": from_currency, "to": self._base})
            r.raise_for_status()
            data = r.json()
            rate = data.get("rates", {}).get(self._base)
            if rate is None:
                logger.warning("fx: no rate for %s→%s on %s", from_currency, self._base, on_date)
                return None
            return Decimal(str(rate))
        except Exception:
            logger.exception("fx fetch failed: %s→%s on %s", from_currency, self._base, on_date)
            return None

    async def aclose(self) -> None:
        await self._client.aclose()
