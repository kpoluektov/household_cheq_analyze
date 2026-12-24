from datetime import datetime
from decimal import Decimal

from pydantic import BaseModel, ConfigDict


class ExtractedItem(BaseModel):
    model_config = ConfigDict(frozen=True)

    raw_name: str
    qty: Decimal = Decimal("1")
    unit_price: Decimal | None = None
    line_total: Decimal


class ExtractedReceipt(BaseModel):
    model_config = ConfigDict(frozen=True)

    shop_name: str
    shop_country: str | None = None
    purchased_at: datetime
    currency: str
    total: Decimal
    items: list[ExtractedItem]
