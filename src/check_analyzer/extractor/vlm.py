import asyncio
import base64
import logging
from decimal import Decimal

from check_analyzer.bot.ingest import Series
from check_analyzer.extractor.schema import ExtractedReceipt
from check_analyzer.llm.base import LlmClient
from check_analyzer.llm.types import (
    AssistantMessage,
    ImageBlock,
    TextBlock,
    ToolChoice,
    ToolResultBlock,
    ToolSchema,
    UserMessage,
)
from check_analyzer.storage.s3 import S3Store

logger = logging.getLogger(__name__)

MAX_RETRIES = 1
SUM_TOLERANCE = Decimal("0.02")
MAX_TOKENS = 4096


SYSTEM_PROMPT = """You are a receipt extraction assistant. You receive one or more photos of a single shopping receipt (potentially split across multiple images because the receipt is long). Extract structured data by calling the `report_receipt` tool exactly once.

Rules:
- Extract ALL line items visible across all provided images. Items may be split across photos; deduplicate carefully if an item appears on two overlapping photos.
- Receipts may be in German, Russian, English or other languages. Preserve the original item name as it appears on the receipt (do not translate, do not expand abbreviations).
- Use the receipt's own total line as `total`. Verify that sum(items.line_total) is within 0.02 of `total` before reporting. If off by more than 0.02, re-read the images and correct items (missing / duplicated / misread).
- `purchased_at` must be ISO 8601. If only a date is visible, use time 00:00:00. If no timezone is shown, omit the offset.
- `currency` must be a 3-letter ISO 4217 code (EUR, RUB, USD, …).
- `qty` defaults to "1" when not explicitly stated. For weighted items (e.g. 0.465 kg), set qty accordingly.
- `unit_price` is optional: include it only when the receipt shows a per-unit price separate from `line_total`.
- Skip non-item lines: subtotal, total, VAT breakdown, loyalty points, change, payment method, cashback. Include Pfand charges (deposit) as separate positive items when they appear as own lines.
- If a per-product discount appears on its own negative line attached to the product above, merge it into that product's `line_total` instead of reporting it as a separate item.

Call the `report_receipt` tool exactly once with the extracted data."""


REPORT_RECEIPT_TOOL = ToolSchema(
    name="report_receipt",
    description="Report the extracted receipt data in structured form.",
    input_schema={
        "type": "object",
        "properties": {
            "shop_name": {"type": "string"},
            "shop_country": {
                "type": "string",
                "description": "ISO 3166-1 alpha-2 country code if detectable from the receipt (e.g. 'DE', 'RU'). Omit if unknown.",
            },
            "purchased_at": {
                "type": "string",
                "description": "ISO 8601 datetime, e.g. '2026-03-15T14:32:00' or '2026-03-15T14:32:00Z'.",
            },
            "currency": {
                "type": "string",
                "description": "ISO 4217 3-letter code.",
            },
            "total": {
                "type": "string",
                "description": "Numeric string with '.' as decimal separator, e.g. '45.60'.",
            },
            "items": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "raw_name": {
                            "type": "string",
                            "description": "Item name exactly as printed on the receipt.",
                        },
                        "qty": {"type": "string", "description": "Numeric string, default '1'."},
                        "unit_price": {
                            "type": "string",
                            "description": "Optional numeric string; omit if receipt has no per-unit price.",
                        },
                        "line_total": {"type": "string", "description": "Numeric string."},
                    },
                    "required": ["raw_name", "line_total"],
                },
            },
        },
        "required": ["shop_name", "purchased_at", "currency", "total", "items"],
    },
)


class ExtractionError(Exception):
    pass


class VlmExtractor:
    def __init__(self, llm: LlmClient, s3: S3Store, model: str) -> None:
        self._llm = llm
        self._s3 = s3
        self._model = model

    async def extract(self, series: Series) -> ExtractedReceipt:
        image_blocks = await self._load_image_blocks(series)
        messages = [
            UserMessage(
                content=[
                    *image_blocks,
                    TextBlock(
                        text=(
                            f"Here are {len(image_blocks)} photo(s) of a single receipt. "
                            "Extract its content by calling the `report_receipt` tool."
                        )
                    ),
                ]
            )
        ]

        for attempt in range(MAX_RETRIES + 1):
            response = await self._llm.call(
                model=self._model,
                system=SYSTEM_PROMPT,
                messages=messages,
                tools=[REPORT_RECEIPT_TOOL],
                tool_choice=ToolChoice.forced("report_receipt"),
                max_tokens=MAX_TOKENS,
            )
            logger.info(
                "vlm call: attempt=%d in=%s out=%s cache_read=%s cache_write=%s stop=%s",
                attempt + 1,
                response.input_tokens,
                response.output_tokens,
                response.cache_read_tokens,
                response.cache_write_tokens,
                response.stop_reason,
            )

            tool_use = response.find_tool_use("report_receipt")
            if tool_use is None:
                raise ExtractionError("model returned no tool_use for report_receipt")

            extracted = ExtractedReceipt.model_validate(tool_use.input)
            mismatch = _verify_sum(extracted)
            if mismatch is None:
                logger.info(
                    "extraction ok: shop=%s items=%d total=%s %s",
                    extracted.shop_name,
                    len(extracted.items),
                    extracted.total,
                    extracted.currency,
                )
                return extracted

            logger.warning("sum mismatch (attempt %d): %s", attempt + 1, mismatch)
            if attempt >= MAX_RETRIES:
                break

            messages.append(AssistantMessage(content=response.content))
            messages.append(
                UserMessage(
                    content=[
                        ToolResultBlock(
                            tool_use_id=tool_use.id,
                            content=(
                                f"Sum check failed: {mismatch}. "
                                "Re-read the images and call `report_receipt` again with corrected items."
                            ),
                            is_error=True,
                        )
                    ]
                )
            )

        raise ExtractionError(f"sum verification failed after {MAX_RETRIES + 1} attempts")

    async def _load_image_blocks(self, series: Series) -> list[ImageBlock]:
        if not series.photos:
            raise ExtractionError("series has no photos")
        image_bytes = await asyncio.gather(
            *[asyncio.to_thread(self._s3.download_bytes, p.s3_key) for p in series.photos]
        )
        return [
            ImageBlock(media_type="image/jpeg", base64_data=base64.b64encode(b).decode("ascii"))
            for b in image_bytes
        ]


def _verify_sum(e: ExtractedReceipt) -> str | None:
    items_sum = sum((item.line_total for item in e.items), start=Decimal("0"))
    diff = (items_sum - e.total).copy_abs()
    if diff <= SUM_TOLERANCE:
        return None
    return f"sum(items)={items_sum}, total={e.total}, diff={diff}"
