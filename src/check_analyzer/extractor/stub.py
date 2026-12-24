import hashlib
from datetime import datetime, timedelta, timezone
from decimal import Decimal

from check_analyzer.bot.ingest import Series
from check_analyzer.extractor.schema import ExtractedItem, ExtractedReceipt


def extract(series: Series) -> ExtractedReceipt:
    """
    Deterministic stub: same series_id produces the same "receipt".
    Used for end-to-end pipeline runs before the real VLM is wired in.
    """
    n = max(len(series.photos), 1)
    seed = int(hashlib.sha256(series.series_id.encode()).hexdigest()[:8], 16)
    purchased_at = datetime(2026, 1, 1, tzinfo=timezone.utc) + timedelta(seconds=seed % 31_536_000)

    items = [
        ExtractedItem(
            raw_name=f"Teststück {i + 1}",
            qty=Decimal("1"),
            unit_price=Decimal("1.00"),
            line_total=Decimal("1.00"),
        )
        for i in range(n)
    ]
    return ExtractedReceipt(
        shop_name="Stub Store",
        shop_country="DE",
        purchased_at=purchased_at,
        currency="EUR",
        total=Decimal(n) * Decimal("1.00"),
        items=items,
    )
