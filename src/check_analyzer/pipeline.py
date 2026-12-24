import asyncio
import hashlib
import logging
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from typing import Literal

from check_analyzer.bot.ingest import Series
from check_analyzer.catalog.classify import FALLBACK_CATEGORY, ClassifiedProduct
from check_analyzer.catalog.normalize import normalize
from check_analyzer.config import Config
from check_analyzer.extractor.schema import ExtractedReceipt
from check_analyzer.store import repo

logger = logging.getLogger(__name__)


Status = Literal["ok", "duplicate", "failed"]
ExtractFn = Callable[[Series], Awaitable[ExtractedReceipt]]
ClassifyFn = Callable[[str], Awaitable[ClassifiedProduct]]
FxFn = Callable[[str, date], Awaitable[Decimal | None]]


@dataclass
class ProcessResult:
    status: Status
    extracted: ExtractedReceipt | None = None
    receipt_id: str | None = None
    new_catalog_entries: int = 0
    fx_to_eur: Decimal | None = None


def compute_idempotency_key(owner_id: int, extracted: ExtractedReceipt) -> str:
    parts = (
        f"{owner_id}|{extracted.shop_name}|{extracted.purchased_at.isoformat()}"
        f"|{extracted.total}|{len(extracted.items)}"
    )
    return hashlib.sha256(parts.encode()).hexdigest()[:32]


async def process_series_async(
    series: Series,
    cfg: Config,
    taxonomy_version: int,
    extract: ExtractFn,
    classify: ClassifyFn,
    fx_rate: FxFn,
) -> ProcessResult:
    try:
        extracted = await extract(series)
    except Exception:
        logger.exception("extraction failed for series_id=%s", series.series_id)
        return ProcessResult(status="failed")

    normalized = [(item, normalize(item.raw_name)) for item in extracted.items]
    canonicals = sorted({c for _, c in normalized})

    existing_map = await asyncio.to_thread(_fetch_existing, cfg, canonicals)
    new_canonicals = [c for c in canonicals if c not in existing_map]

    classify_task = asyncio.create_task(_classify_all(new_canonicals, classify))
    fx_task = asyncio.create_task(fx_rate(extracted.currency, extracted.purchased_at.date()))

    classifications = await classify_task
    fx_to_eur = await fx_task

    return await asyncio.to_thread(
        _persist,
        series,
        extracted,
        cfg,
        taxonomy_version,
        normalized,
        existing_map,
        classifications,
        fx_to_eur,
    )


async def _classify_all(
    canonicals: list[str],
    classify: ClassifyFn,
) -> dict[str, ClassifiedProduct]:
    if not canonicals:
        return {}

    async def _one(c: str) -> tuple[str, ClassifiedProduct]:
        try:
            return c, await classify(c)
        except Exception:
            logger.exception("classification failed for %s", c)
            return c, ClassifiedProduct(category=FALLBACK_CATEGORY, product_family=c)

    results = await asyncio.gather(*(_one(c) for c in canonicals))
    return dict(results)


def _fetch_existing(
    cfg: Config,
    canonicals: list[str],
) -> dict[str, tuple[str | None, str]]:
    existing: dict[str, tuple[str | None, str]] = {}
    with repo.connect(cfg) as conn:
        for c in canonicals:
            result = repo.lookup_product(conn, c)
            if result is not None:
                existing[c] = result
    return existing


def _persist(
    series: Series,
    extracted: ExtractedReceipt,
    cfg: Config,
    taxonomy_version: int,
    normalized: list[tuple],
    existing_map: dict[str, tuple[str | None, str]],
    classifications: dict[str, ClassifiedProduct],
    fx_to_eur: Decimal | None,
) -> ProcessResult:
    key = compute_idempotency_key(series.owner_id, extracted)

    with repo.connect(cfg) as conn:
        if repo.receipt_exists(conn, key):
            logger.info("duplicate receipt skipped: key=%s", key)
            return ProcessResult(status="duplicate", extracted=extracted, fx_to_eur=fx_to_eur)

        # Write new catalog decisions in one batch (dedup already handled upstream).
        for canonical, cls in classifications.items():
            repo.upsert_product_catalog(
                conn,
                canonical_name=canonical,
                product_family=cls.product_family,
                category=cls.category,
                taxonomy_version=taxonomy_version,
                decided_by="llm",
            )
            if cls.suggested_new_category:
                repo.upsert_category_candidate(
                    conn,
                    canonical_name=canonical,
                    suggested_slug=cls.suggested_new_category,
                    reason=cls.suggested_new_category_reason,
                    taxonomy_version=taxonomy_version,
                )

        shop_id = repo.upsert_shop(conn, extracted.shop_name, extracted.shop_country)
        receipt_id = uuid.uuid4().hex
        repo.insert_receipt(
            conn,
            id=receipt_id,
            owner_id=series.owner_id,
            shop_id=shop_id,
            shop_name_raw=extracted.shop_name,
            purchased_at=extracted.purchased_at,
            currency=extracted.currency,
            total=extracted.total,
            fx_to_eur=fx_to_eur,
            item_count=len(extracted.items),
            source_chat_id=series.source_chat_id,
            idempotency_key=key,
        )

        for item, canonical in normalized:
            if canonical in existing_map:
                family, category = existing_map[canonical]
            else:
                cls = classifications[canonical]
                family, category = cls.product_family, cls.category

            repo.insert_receipt_item(
                conn,
                receipt_id=receipt_id,
                raw_name=item.raw_name,
                canonical_name=canonical,
                product_family=family,
                category=category,
                qty=item.qty,
                unit_price=item.unit_price,
                line_total=item.line_total,
                taxonomy_version=taxonomy_version,
            )

        repo.sync_tables_to_s3(conn, cfg)

    logger.info(
        "receipt stored: id=%s shop=%s items=%d new_catalog=%d fx_to_eur=%s",
        receipt_id,
        extracted.shop_name,
        len(extracted.items),
        len(classifications),
        fx_to_eur,
    )
    return ProcessResult(
        status="ok",
        extracted=extracted,
        receipt_id=receipt_id,
        new_catalog_entries=len(classifications),
        fx_to_eur=fx_to_eur,
    )
