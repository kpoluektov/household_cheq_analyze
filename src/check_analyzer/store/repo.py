import logging
from datetime import datetime
from decimal import Decimal
from pathlib import Path
from urllib.parse import urlparse

import duckdb

from check_analyzer.config import Config

logger = logging.getLogger(__name__)

_SCHEMA_PATH = Path(__file__).parent / "schema.sql"

# Tables exported to Parquet for cross-VM portability.
PERSISTED_TABLES: tuple[str, ...] = (
    "shops",
    "receipts",
    "receipt_items",
    "product_catalog",
    "category_candidates",
    "households",
    "household_members",
    "household_chats",
)


def init_db(cfg: Config) -> None:
    schema = _SCHEMA_PATH.read_text()
    with duckdb.connect(str(cfg.database_path)) as conn:
        _configure_s3(conn, cfg)
        conn.execute(schema)
        _hydrate_from_s3(conn, cfg)
    logger.info("DuckDB schema applied at %s", cfg.database_path)


def connect(cfg: Config) -> duckdb.DuckDBPyConnection:
    conn = duckdb.connect(str(cfg.database_path))
    _configure_s3(conn, cfg)
    return conn


def sync_tables_to_s3(conn: duckdb.DuckDBPyConnection, cfg: Config) -> None:
    prefix = cfg.s3_parquet_prefix.rstrip("/")
    for table in PERSISTED_TABLES:
        path = f"s3://{cfg.s3_bucket}/{prefix}/{table}.parquet"
        conn.execute(
            f"COPY (SELECT * FROM {table}) TO '{path}' (FORMAT PARQUET, OVERWRITE_OR_IGNORE 1)"
        )
    logger.info("parquet sync to s3://%s/%s/ completed", cfg.s3_bucket, prefix)


# ---- CRUD ----


def upsert_shop(
    conn: duckdb.DuckDBPyConnection,
    name: str,
    country: str | None = None,
) -> int:
    row = conn.execute("SELECT id FROM shops WHERE name = ?", [name]).fetchone()
    if row is not None:
        return row[0]
    next_id = conn.execute("SELECT COALESCE(MAX(id), 0) + 1 FROM shops").fetchone()[0]
    conn.execute(
        "INSERT INTO shops (id, name, country) VALUES (?, ?, ?)",
        [next_id, name, country],
    )
    return next_id


def receipt_exists(conn: duckdb.DuckDBPyConnection, idempotency_key: str) -> bool:
    row = conn.execute(
        "SELECT 1 FROM receipts WHERE idempotency_key = ? LIMIT 1",
        [idempotency_key],
    ).fetchone()
    return row is not None


def insert_receipt(
    conn: duckdb.DuckDBPyConnection,
    *,
    id: str,
    owner_id: int,
    shop_id: int,
    shop_name_raw: str,
    purchased_at: datetime,
    currency: str,
    total: Decimal,
    fx_to_eur: Decimal | None,
    item_count: int,
    source_chat_id: int,
    idempotency_key: str,
) -> None:
    conn.execute(
        """
        INSERT INTO receipts (
            id, owner_id, shop_id, shop_name_raw, purchased_at, currency,
            total, fx_to_eur, item_count, source_chat_id, idempotency_key
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        [id, owner_id, shop_id, shop_name_raw, purchased_at, currency,
         total, fx_to_eur, item_count, source_chat_id, idempotency_key],
    )


def lookup_product(
    conn: duckdb.DuckDBPyConnection,
    canonical_name: str,
) -> tuple[str | None, str] | None:
    row = conn.execute(
        "SELECT product_family, category FROM product_catalog WHERE canonical_name = ?",
        [canonical_name],
    ).fetchone()
    return row


def upsert_product_catalog(
    conn: duckdb.DuckDBPyConnection,
    *,
    canonical_name: str,
    product_family: str | None,
    category: str,
    taxonomy_version: int,
    decided_by: str,
) -> None:
    conn.execute(
        """
        INSERT INTO product_catalog (canonical_name, product_family, category,
                                     taxonomy_version, decided_by)
        VALUES (?, ?, ?, ?, ?)
        ON CONFLICT (canonical_name) DO NOTHING
        """,
        [canonical_name, product_family, category, taxonomy_version, decided_by],
    )


def insert_receipt_item(
    conn: duckdb.DuckDBPyConnection,
    *,
    receipt_id: str,
    raw_name: str,
    canonical_name: str,
    product_family: str | None,
    category: str,
    qty: Decimal,
    unit_price: Decimal | None,
    line_total: Decimal,
    taxonomy_version: int,
) -> None:
    conn.execute(
        """
        INSERT INTO receipt_items (
            receipt_id, raw_name, canonical_name, product_family, category,
            qty, unit_price, line_total, taxonomy_version
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        [receipt_id, raw_name, canonical_name, product_family, category,
         qty, unit_price, line_total, taxonomy_version],
    )


def upsert_category_candidate(
    conn: duckdb.DuckDBPyConnection,
    *,
    canonical_name: str,
    suggested_slug: str,
    reason: str | None,
    taxonomy_version: int,
) -> None:
    conn.execute(
        """
        INSERT INTO category_candidates (canonical_name, suggested_slug, reason, taxonomy_version)
        VALUES (?, ?, ?, ?)
        ON CONFLICT (canonical_name) DO NOTHING
        """,
        [canonical_name, suggested_slug, reason, taxonomy_version],
    )


def list_category_candidates(
    conn: duckdb.DuckDBPyConnection,
    limit: int = 20,
) -> list[tuple[str, int, list[str]]]:
    """Returns [(suggested_slug, count, top-3 example canonical_names), ...] sorted by count desc."""
    rows = conn.execute(
        """
        SELECT suggested_slug,
               COUNT(*) AS cnt,
               ARRAY_AGG(canonical_name ORDER BY first_seen_at DESC) AS examples
        FROM category_candidates
        GROUP BY suggested_slug
        ORDER BY cnt DESC
        LIMIT ?
        """,
        [limit],
    ).fetchall()
    return [(slug, int(cnt), list(examples)[:3]) for slug, cnt, examples in rows]


# ---- S3 integration helpers ----


def _esc(v: str) -> str:
    return v.replace("'", "''")


def _configure_s3(conn: duckdb.DuckDBPyConnection, cfg: Config) -> None:
    endpoint_host = urlparse(cfg.s3_endpoint_url).netloc or cfg.s3_endpoint_url
    use_ssl = cfg.s3_endpoint_url.startswith("https")
    conn.execute("INSTALL httpfs")
    conn.execute("LOAD httpfs")
    conn.execute(
        f"""
        CREATE OR REPLACE SECRET duckdb_s3 (
            TYPE S3,
            KEY_ID '{_esc(cfg.s3_access_key_id)}',
            SECRET '{_esc(cfg.s3_secret_access_key)}',
            REGION '{_esc(cfg.s3_region)}',
            ENDPOINT '{_esc(endpoint_host)}',
            URL_STYLE '{_esc(cfg.s3_url_style)}',
            USE_SSL {str(use_ssl).lower()}
        )
        """
    )


def _hydrate_from_s3(conn: duckdb.DuckDBPyConnection, cfg: Config) -> None:
    prefix = cfg.s3_parquet_prefix.rstrip("/")
    for table in PERSISTED_TABLES:
        path = f"s3://{cfg.s3_bucket}/{prefix}/{table}.parquet"
        local_count = conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
        if local_count > 0:
            continue
        try:
            conn.execute(f"INSERT INTO {table} SELECT * FROM '{path}'")
            new_count = conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
            logger.info("hydrated %s from s3 (%d rows)", table, new_count)
        except duckdb.Error as e:
            # Normally — missing Parquet on first run. Logged for visibility.
            logger.info("skip hydrate %s: %s", table, e)
