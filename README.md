# check_analyzer

Personal grocery-receipt analyst delivered as a Telegram bot. Send photos of a receipt to the bot, and it extracts the line items with a VLM, normalises and classifies them into a fixed taxonomy, stores everything in DuckDB (with Parquet mirrors in S3 for portability), and answers natural-language questions about your spending.

---

## What it does

- **Ingest.** Accepts receipt photos in a 1:1 chat with the bot. Groups photos from the same sender into a single *series* (configurable time window, default 120 s) so a long receipt split across multiple shots is handled as one document. Photos are never ingested from group chats — DM only, as a hard safety rule.
- **Extract.** A vision-capable LLM (`claude-sonnet-4-6` by default) reads all photos of the series via a forced tool call, returning structured items (name, qty, unit price, line total), the receipt total, currency, shop name and purchase date. The pipeline verifies `sum(items.line_total) ≈ total` and retries the call once if it diverges.
- **Classify.** Each new canonical product name is sent to an LLM classifier that picks a category from a fixed, closed taxonomy (defined in `config/taxonomy.yaml`) and extracts a generic `product_family` (e.g. `wheat beer`, `salmon`, `milk`). Decisions are cached in `product_catalog` and never re-asked on later receipts.
- **Convert.** For each receipt the EUR exchange rate on the purchase date is fetched from Frankfurter (ECB-backed), stored alongside the receipt, and used by the analyst to produce aggregates in the configured reporting currency.
- **Analyse.** The `/ask` command accepts free-form questions in the DM (personal scope) or a configured household group (household scope). An LLM agent is given a scope-filtered view of the data and the taxonomy and runs read-only SQL through a tool-use loop before composing a natural-language answer.
- **Persist.** DuckDB on a local volume is the hot cache; after every receipt the DB tables are exported as Parquet files into S3. On a cold start, empty tables are rehydrated from S3 Parquets — so losing the VM only costs you the local cache, not the data.

## How it fits together

```
Telegram ──► bot (aiogram)
              │  photos → series buffer ──► S3 (images/{owner_id}/{series_id}/…)
              │
              └─ on series close (timer / /done)
                    │
                    ▼
                  pipeline
                    │
                    ├─► VLM extractor  (LLM, forced tool_use)
                    ├─► FX provider    (Frankfurter, historical rate on purchase date)
                    ├─► classifier     (LLM, closed taxonomy, cached)
                    └─► DuckDB writes  ──► S3 Parquet mirror
              
/ask (DM or household group) ──► analyst
                                   │  temp views filter to the asker's scope
                                   └─► LLM ⇄ run_sql tool over DuckDB ──► answer
```

Everything runs in a single always-on Python process, because DuckDB is single-writer and `SeriesBuffer`'s per-user timers live in memory. Deployment target is a small VPS with docker-compose.

## Requirements

- Docker + docker-compose
- A Telegram bot token (`@BotFather`)
- An LLM provider key (Anthropic, or any OpenAI-compatible endpoint — OpenAI, OpenRouter, Yandex AI Studio, Groq, local Ollama in OpenAI mode, …)
- An S3-compatible bucket with keys (AWS S3, Hetzner Object Storage, MinIO, …). The bucket stores receipt photos and Parquet dumps of DB tables.

## Setup

```bash
git clone <this repo>
cd check_analyzer
cp .env.example .env
# edit .env — see "Configuration" below
docker compose up --build
```

On first launch the bot applies the DuckDB schema, tries to rehydrate tables from S3 Parquets (silent no-op if the bucket is empty), and starts long-polling Telegram.

## Configuration

### `.env`

Required:
- `TELEGRAM_BOT_TOKEN` — bot token from `@BotFather`
- `LLM_PROVIDER` — `anthropic` or `openai`
- `LLM_API_KEY` — key for the chosen provider
- `S3_*` — bucket URL, credentials, region, bucket name

Optional / useful:
- `LLM_BASE_URL` — override SDK endpoint (OpenRouter: `https://openrouter.ai/api/v1`; Ollama: `http://localhost:11434/v1`)
- `LLM_AUTH_SCHEME` — `Bearer` (default, fits OpenAI/OpenRouter/Together/Groq) or `Api-Key` 
- `LLM_OPENAI_PROJECT` — OpenAI project id for project-scoped keys
- `LLM_OPENAI_STORE` — `false` (default) opts out of OpenAI's 30-day request retention (Model Distillation / Evals)
- `LLM_MODEL_VLM` / `LLM_MODEL_CLASSIFIER` / `LLM_MODEL_ANALYST` — per-role model override. Defaults: `claude-sonnet-4-6` for Anthropic, `gpt-5` for OpenAI. 
- `LLM_MAX_RETRIES` — SDK-level retries on 429/5xx with exponential backoff (default 5)
- `LLM_MAX_PARALLEL_CLASSIFY` — cap on concurrent classifier calls per receipt (default 3). Lower if you hit provider rate limits
- `ANALYTICS_CURRENCY` — reporting currency (default `EUR`). Storage is always in the receipt's original currency; conversion happens at query time
- `LOG_LEVEL` — default `INFO`
- `S3_IMAGES_PREFIX` / `S3_PARQUET_PREFIX` — key prefixes inside the bucket
- `S3_URL_STYLE` — `path` (default, works for MinIO) or `virtual` (AWS)

### `config/taxonomy.yaml`

The closed list of categories. All IDs and prompt-facing text are English; display names can be customised. Each category has `id`, `name`, `description` and a list of `examples` (used both in the classifier prompt as few-shot hints and in a defensive keyword-based rescue when the LLM returns an unparseable category).

To add a category: append an entry, bump `version`. Existing rows in `product_catalog` keep their old `taxonomy_version` — adding a category does **not** retroactively reclassify old items (intentional, for analytics stability).

### `config/households.yaml`

Access control + analytics scope.

```yaml
households:
  - id: 1
    name: Family
    members:
      - 123456789        # Telegram user_id, from /whoami in DM
      - 987654321
    chats:
      - -1001234567890   # group chat_id, from /whoami inside the group
```

Only user_ids listed under *any* `members` can use the bot. Analytics in a group chat are scoped to that household's members. The bot reloads this file only on process start — restart after edits.

### How to find user_ids and chat_ids

Send `/whoami` to the bot in DM or inside a group (the bot must be in the group first). It replies with `user_id`, `chat_id`, and `chat_type`. `/whoami` is open to anyone even if they aren't in the allowlist, so a new household member can report their id without being granted access first.

## Usage

In DM with the bot:
- Send one or more photos of a receipt. The bot acknowledges the first photo and starts a 120-second series window. Send more photos to extend the window.
- `/done` closes the window immediately (instead of waiting 120 s).
- Once closed, the bot extracts, classifies, converts, persists, and replies with a short confirmation card (`Чек принят: …`).
- `/ask <question>` — personal analytics, e.g. `/ask сколько я потратил на кофе в декабре`.
- `/categories` — list of candidate new categories the classifier suggested (items that didn't fit the closed list). Approve by editing `taxonomy.yaml`, bumping `version`, and restarting.

In a household group:
- Photo ingestion is intentionally disabled — group chats are not safe sources for analysis-bound photos.
- `/ask <question>` — household-wide analytics across all `members`.
- `/whoami` — print chat_id and your user_id (useful for one-time setup).

## LLM provider examples

**Anthropic (default):**
```
LLM_PROVIDER=anthropic
LLM_API_KEY=sk-ant-...
LLM_MODEL_VLM=claude-sonnet-4-6
LLM_MODEL_CLASSIFIER=claude-sonnet-4-6
LLM_MODEL_ANALYST=claude-sonnet-4-6
```

**OpenAI:**
```
LLM_PROVIDER=openai
LLM_API_KEY=sk-...
LLM_OPENAI_PROJECT=proj_...
LLM_MODEL_VLM=gpt-5
LLM_MODEL_CLASSIFIER=gpt-5-mini
LLM_MODEL_ANALYST=gpt-5
```

**OpenRouter (any OpenAI-compatible model):**
```
LLM_PROVIDER=openai
LLM_BASE_URL=https://openrouter.ai/api/v1
LLM_API_KEY=sk-or-...
LLM_MODEL_VLM=anthropic/claude-sonnet-4.6
LLM_MODEL_CLASSIFIER=openai/gpt-5-mini
LLM_MODEL_ANALYST=deepseek/deepseek-chat
```
## Data model

- `receipts(id, owner_id, shop_id, purchased_at, currency, total, fx_to_eur, item_count, idempotency_key, …)` — one row per receipt. `idempotency_key = sha256(owner_id | shop | purchased_at | total | item_count)` prevents the same receipt being ingested twice.
- `receipt_items(id, receipt_id, raw_name, canonical_name, product_family, category, qty, unit_price, line_total, taxonomy_version)` — one row per line item.
- `product_catalog(canonical_name PK, product_family, category, taxonomy_version, decided_by, first_seen_at)` — global cache so each unique product is classified only once.
- `category_candidates(canonical_name PK, suggested_slug, reason, …)` — suggestions from the classifier when nothing fit. Shown by `/categories`.
- `shops(id, name, chain, country)` — deduplicated shops.
- `households`, `household_members`, `household_chats` — currently reserved tables; the live scope resolution reads `config/households.yaml`.

The analyst queries two scope-filtered temp views built per request — `my_receipts` and `my_items` — which also expose pre-computed `total_eur`, `total_display`, `line_total_eur`, `line_total_display` so the LLM doesn't have to multiply manually. Only `SELECT`/`WITH` statements are accepted; DDL/DML is rejected at a safety layer before execution.

## Persistence and portability

- DuckDB file lives on a Docker volume (`./data/db/check_analyzer.duckdb`) — hot path.
- After every receipt commit all tables are exported to `s3://<bucket>/<parquet_prefix>/<table>.parquet` (overwrite).
- On start, if a table is empty, it is rehydrated from its Parquet file (silent skip if missing — first-run case).
- Migration between VMs is therefore simply: spin up a new VM with the same `.env` and bucket, run `docker compose up`. The bot reconstructs the local DB from S3 Parquets on boot.

## Troubleshooting

- **`TelegramConflictError: can't use getUpdates method while webhook is active`** — a webhook was previously set on this bot. The bot clears it on start now, but if the clearing call itself times out, delete it manually with `curl "https://api.telegram.org/bot<TOKEN>/deleteWebhook?drop_pending_updates=true"`.
- **Everything classified to `other`** — look for `classify →` lines in logs. If the raw category returned by the model is empty or odd, the classifier model is weak at tool-use. Move `LLM_MODEL_CLASSIFIER` to a stronger model. For 429s, lower `LLM_MAX_PARALLEL_CLASSIFY`.
- **`openai.NotFoundError: 404` on classify/analyst** — wrong `LLM_BASE_URL`. The SDK appends `/chat/completions`; your base must be the API root.
- **FX missing for some receipts** — Frankfurter uses the ECB feed. Currencies not in that feed (e.g. RUB post-2022) will store `NULL` in `fx_to_eur` and be excluded from base-currency aggregates. The analyst mentions this when relevant.
- **`Unclosed client session` warning on shutdown** — the bot closes its aiohttp session in `finally`; if you see this persistently it means `run_bot` raised before the finally block. Check the traceback above the warning.

## Repository layout

```
check_analyzer/
├── docker-compose.yml
├── Dockerfile
├── pyproject.toml
├── .env.example
├── config/
│   ├── taxonomy.yaml       — closed category list
│   └── households.yaml     — access control + analytics scope
├── data/                   — Docker volume (DuckDB file)
└── src/check_analyzer/
    ├── __main__.py         — entry point
    ├── config.py           — env + YAML loaders
    ├── households.py       — scope resolver
    ├── fx.py               — Frankfurter client
    ├── pipeline.py         — orchestrates extract → classify → persist → sync
    ├── bot/
    │   ├── app.py          — aiogram dispatcher, handlers, startup
    │   ├── ingest.py       — SeriesBuffer (per-user photo window, S3 upload)
    │   └── allowlist.py    — middleware that gates on members
    ├── extractor/
    │   ├── schema.py       — Pydantic ExtractedReceipt / ExtractedItem
    │   ├── vlm.py          — LLM VLM extractor with sum-check retry
    │   └── stub.py         — deterministic no-LLM fallback
    ├── catalog/
    │   ├── normalize.py    — raw → canonical_name
    │   └── classify.py     — LLM classifier with fuzzy / family-based fallback
    ├── analyst/
    │   ├── schema_prompt.py — DB schema description for the agent
    │   ├── safety.py        — SELECT-only SQL guard
    │   └── text2sql.py      — tool-use loop over scoped views
    ├── llm/
    │   ├── types.py        — normalized message / content / response types
    │   ├── base.py         — LlmClient protocol
    │   ├── anthropic_client.py
    │   ├── openai_client.py — Chat Completions (any OpenAI-compat endpoint)
    │   └── factory.py
    ├── storage/
    │   └── s3.py           — boto3 image upload / download
    └── store/
        ├── schema.sql      — DuckDB DDL
        └── repo.py         — CRUD + S3 secret config + hydrate / sync Parquets
```
