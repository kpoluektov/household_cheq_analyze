import asyncio
import logging
import tempfile
from pathlib import Path

from aiogram import Bot, Dispatcher, F
from aiogram.enums import ChatType
from aiogram.filters import Command, CommandObject, CommandStart
from aiogram.types import Message

from check_analyzer.analyst.text2sql import Analyst
from check_analyzer.bot.allowlist import AllowlistMiddleware, collect_allowed_users
from check_analyzer.bot.ingest import Series, SeriesBuffer
from check_analyzer.catalog.classify import LlmClassifier
from check_analyzer.config import Config, load_households, load_taxonomy
from check_analyzer.extractor.vlm import VlmExtractor
from check_analyzer.fx import FxRateProvider
from check_analyzer.households import resolve_scope
from check_analyzer.llm.factory import build_llm_client
from check_analyzer.pipeline import process_series_async
from check_analyzer.storage.s3 import S3Store
from check_analyzer.store import repo

logger = logging.getLogger(__name__)


async def run_bot(cfg: Config) -> None:
    bot = Bot(token=cfg.telegram_bot_token)
    dp = Dispatcher()

    s3 = S3Store(
        endpoint_url=cfg.s3_endpoint_url,
        region=cfg.s3_region,
        access_key_id=cfg.s3_access_key_id,
        secret_access_key=cfg.s3_secret_access_key,
        bucket=cfg.s3_bucket,
        images_prefix=cfg.s3_images_prefix,
    )

    taxonomy = load_taxonomy(cfg.config_dir)
    households_cfg = load_households(cfg.config_dir)
    taxonomy_version = int(taxonomy["version"])
    pipeline_lock = asyncio.Lock()

    allowed_users = collect_allowed_users(households_cfg)
    if not allowed_users:
        logger.warning(
            "households.yaml: no members in any household — the bot will reject everyone "
            "except /start and /whoami. Learn your user_id via /whoami and add it to config."
        )
    else:
        logger.info("allowlist: %d authorized user(s)", len(allowed_users))
    dp.message.middleware(AllowlistMiddleware(allowed_users))

    llm = build_llm_client(cfg)
    logger.info(
        "llm: provider=%s vlm=%s classifier=%s analyst=%s",
        cfg.llm_provider,
        cfg.llm_model_vlm,
        cfg.llm_model_classifier,
        cfg.llm_model_analyst,
    )
    extractor = VlmExtractor(llm=llm, s3=s3, model=cfg.llm_model_vlm)
    classifier = LlmClassifier(llm=llm, taxonomy=taxonomy, model=cfg.llm_model_classifier)
    fx = FxRateProvider(base="EUR")

    # Cap concurrent classifier calls to stay under provider rate limits.
    classify_semaphore = asyncio.Semaphore(cfg.llm_max_parallel_classify)
    logger.info(
        "classify concurrency: max_parallel=%d sdk_max_retries=%d",
        cfg.llm_max_parallel_classify,
        cfg.llm_max_retries,
    )

    async def classify_rate_limited(name: str):
        async with classify_semaphore:
            return await classifier.classify(name)
    analyst = Analyst(
        llm=llm,
        cfg=cfg,
        taxonomy=taxonomy,
        fx=fx,
        model=cfg.llm_model_analyst,
    )

    async def on_series_close(series: Series) -> None:
        n = len(series.photos)
        logger.info(
            "series closed: owner_id=%s series_id=%s photos=%d",
            series.owner_id,
            series.series_id,
            n,
        )
        try:
            await bot.send_message(series.source_chat_id, f"Got {n} photo(s), processing…")
        except Exception:
            logger.exception("failed initial ack")

        async with pipeline_lock:
            try:
                result = await process_series_async(
                    series,
                    cfg,
                    taxonomy_version,
                    extractor.extract,
                    classify_rate_limited,
                    fx.rate_to_base,
                )
            except Exception:
                logger.exception("pipeline failed for series_id=%s", series.series_id)
                await _safe_send(bot, series.source_chat_id, "Something went wrong, could not process the receipt.")
                return

        if result.status == "duplicate":
            await _safe_send(bot, series.source_chat_id, "This receipt is already uploaded.")
            return
        if result.status == "failed":
            await _safe_send(bot, series.source_chat_id, "Could not parse the receipt.")
            return

        e = result.extracted
        assert e is not None
        text = (
            f"Receipt accepted: {e.shop_name}, {e.purchased_at:%d.%m.%Y}, "
            f"{e.total} {e.currency}, {len(e.items)} item(s)"
        )
        if result.fx_to_eur is None and e.currency.upper() != "EUR":
            text += f"\nFX rate {e.currency}→EUR not found — this receipt won't be included in the EUR analytics summary."
        if result.new_catalog_entries > 0:
            text += f"\nNew products in catalog: {result.new_catalog_entries}"
        await _safe_send(bot, series.source_chat_id, text)

    buffer = SeriesBuffer(s3=s3, on_close=on_series_close)

    @dp.message(CommandStart())
    async def on_start(msg: Message) -> None:
        await msg.answer(
            "Hi! I collect grocery receipts.\n\n"
            "Send one or more photos of a receipt in this chat — I'll process them "
            "2 minutes after the last photo, or when you send /done.\n\n"
            "Commands:\n"
            "/done — close the current series immediately\n"
            "/categories — candidates for new categories\n"
            "/ask <question> — analytics query (e.g.: /ask how much did I spend on beer in December)"
        )

    @dp.message(Command("whoami"))
    async def on_whoami(msg: Message) -> None:
        await msg.answer(
            f"user_id: {msg.from_user.id}\n"
            f"chat_id: {msg.chat.id}\n"
            f"chat_type: {msg.chat.type}"
        )

    @dp.message(Command("done"), F.chat.type == ChatType.PRIVATE)
    async def on_done(msg: Message) -> None:
        series = await buffer.close_now(msg.from_user.id)
        if series is None:
            await msg.answer("No open series.")

    @dp.message(Command("categories"), F.chat.type == ChatType.PRIVATE)
    async def on_categories(msg: Message) -> None:
        def fetch() -> list[tuple[str, int, list[str]]]:
            with repo.connect(cfg) as conn:
                return repo.list_category_candidates(conn, limit=20)

        candidates = await asyncio.to_thread(fetch)
        if not candidates:
            await msg.answer("No new category candidates yet.")
            return

        lines = ["New category candidates (slug × count — examples):"]
        for slug, count, examples in candidates:
            lines.append(f"• {slug} × {count} — {', '.join(examples)}")
        lines.append(
            "\nTo approve, add an entry to config/taxonomy.yaml, bump version "
            "and restart the bot. Existing items in `other` will stay as they are."
        )
        await msg.answer("\n".join(lines))

    @dp.message(Command("ask"))
    async def on_ask(msg: Message, command: CommandObject) -> None:
        question = (command.args or "").strip()
        if not question:
            await msg.answer(
                "Send your question after /ask.\n"
                "Example: /ask how much did I spend on beer in December 2026"
            )
            return

        scope = resolve_scope(
            households_cfg,
            chat_type=msg.chat.type,
            from_user_id=msg.from_user.id,
            chat_id=msg.chat.id,
        )
        if scope is None:
            await msg.answer(
                "This group chat is not linked to a household. "
                "Add its chat_id to `chats` and the member user_ids to `members` in config/households.yaml."
            )
            return

        try:
            answer = await analyst.ask(question, scope)
        except Exception:
            logger.exception("analyst failed")
            await msg.answer("Couldn't answer, please try again.")
            return

        await msg.answer(answer)

    @dp.message(F.photo, F.chat.type == ChatType.PRIVATE)
    async def on_photo_dm(msg: Message) -> None:
        owner_id = msg.from_user.id
        with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
            tmp_path = Path(tmp.name)
        try:
            await bot.download(msg.photo[-1], destination=tmp_path)
        except Exception:
            logger.exception("photo download failed")
            tmp_path.unlink(missing_ok=True)
            return

        try:
            series = await buffer.add_photo(
                owner_id=owner_id,
                source_chat_id=msg.chat.id,
                tmp_file=tmp_path,
            )
            logger.info(
                "photo uploaded: owner_id=%s series_id=%s total=%d",
                owner_id,
                series.series_id,
                len(series.photos),
            )
            if len(series.photos) == 1:
                await _safe_send(
                    bot,
                    msg.chat.id,
                    "Got the photo. Waiting for the rest of the receipt — send more photos or "
                    "/done. Without new photos I'll close the series in 2 minutes.",
                )
        except Exception:
            await _safe_send(bot, msg.chat.id, "Failed to save the photo. Please try again.")

    @dp.message(F.photo, F.chat.type.in_({ChatType.GROUP, ChatType.SUPERGROUP}))
    async def on_photo_group(msg: Message) -> None:
        # Safety: don't accept photos from groups — DM only.
        logger.debug("photo in group chat ignored (chat_id=%s)", msg.chat.id)

    logger.info("Bot starting")
    try:
        # Best-effort: drop any previously-set webhook so getUpdates doesn't conflict.
        # If the call times out (e.g. flaky network to api.telegram.org), we proceed anyway —
        # start_polling will surface the conflict explicitly if a webhook is actually still set.
        try:
            await bot.delete_webhook(drop_pending_updates=True, request_timeout=10)
        except Exception as e:
            logger.warning("delete_webhook failed, continuing: %s", e)
        await dp.start_polling(bot)
    finally:
        await fx.aclose()
        await bot.session.close()


async def _safe_send(bot: Bot, chat_id: int, text: str) -> None:
    try:
        await bot.send_message(chat_id, text)
    except Exception:
        logger.exception("send_message failed chat_id=%s", chat_id)
