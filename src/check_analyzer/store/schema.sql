CREATE TABLE IF NOT EXISTS shops (
    id       INTEGER PRIMARY KEY,
    name     TEXT NOT NULL,
    chain    TEXT,
    country  TEXT
);

CREATE TABLE IF NOT EXISTS receipts (
    id                TEXT PRIMARY KEY,
    owner_id          BIGINT NOT NULL,
    shop_id           INTEGER REFERENCES shops(id),
    shop_name_raw     TEXT,
    purchased_at      TIMESTAMP,
    currency          TEXT,
    total             DECIMAL(12,2),
    fx_to_eur         DECIMAL(18,8),
    item_count        INTEGER,
    source_chat_id    BIGINT,
    idempotency_key   TEXT UNIQUE,
    created_at        TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE SEQUENCE IF NOT EXISTS receipt_items_seq START 1;

CREATE TABLE IF NOT EXISTS receipt_items (
    id                BIGINT PRIMARY KEY DEFAULT nextval('receipt_items_seq'),
    receipt_id        TEXT REFERENCES receipts(id),
    raw_name          TEXT NOT NULL,
    canonical_name    TEXT NOT NULL,
    product_family    TEXT,
    category          TEXT,
    qty               DECIMAL(10,3),
    unit_price        DECIMAL(10,2),
    line_total        DECIMAL(12,2),
    taxonomy_version  INTEGER
);

CREATE TABLE IF NOT EXISTS product_catalog (
    canonical_name    TEXT PRIMARY KEY,
    product_family    TEXT,
    category          TEXT NOT NULL,
    taxonomy_version  INTEGER NOT NULL,
    decided_by        TEXT NOT NULL,
    first_seen_at     TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS category_candidates (
    canonical_name    TEXT PRIMARY KEY,
    suggested_slug    TEXT NOT NULL,
    reason            TEXT,
    taxonomy_version  INTEGER NOT NULL,
    first_seen_at     TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS households (
    id    INTEGER PRIMARY KEY,
    name  TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS household_members (
    household_id  INTEGER NOT NULL REFERENCES households(id),
    owner_id      BIGINT NOT NULL,
    PRIMARY KEY (household_id, owner_id)
);

CREATE TABLE IF NOT EXISTS household_chats (
    household_id  INTEGER NOT NULL REFERENCES households(id),
    tg_chat_id    BIGINT NOT NULL,
    PRIMARY KEY (household_id, tg_chat_id)
);
