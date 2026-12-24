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
            "households.yaml: нет members ни в одном household — бот отклонит всех, "
            "кроме /start и /whoami. Узнай свой user_id через /whoami и добавь в config."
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
            await bot.send_message(series.source_chat_id, f"Получил {n} фото, обрабатываю…")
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
                await _safe_send(bot, series.source_chat_id, "Что-то пошло не так, не удалось обработать.")
                return

        if result.status == "duplicate":
            await _safe_send(bot, series.source_chat_id, "Этот чек уже загружен.")
            return
        if result.status == "failed":
            await _safe_send(bot, series.source_chat_id, "Не удалось распарсить чек.")
            return

        e = result.extracted
        assert e is not None
        text = (
            f"Чек принят: {e.shop_name}, {e.purchased_at:%d.%m.%Y}, "
            f"{e.total} {e.currency}, {len(e.items)} позиций"
        )
        if result.fx_to_eur is None and e.currency.upper() != "EUR":
            text += f"\nКурс {e.currency}→EUR не найден — чек не войдёт в сводную аналитику в EUR."
        if result.new_catalog_entries > 0:
            text += f"\nНовых товаров в каталоге: {result.new_catalog_entries}"
        await _safe_send(bot, series.source_chat_id, text)

    buffer = SeriesBuffer(s3=s3, on_close=on_series_close)

    @dp.message(CommandStart())
    async def on_start(msg: Message) -> None:
        await msg.answer(
            "Привет! Я собираю чеки.\n\n"
            "В этом чате пришли фото чека (одно или серию) — через 2 минуты "
            "после последнего или по /done обработаю.\n\n"
            "Команды:\n"
            "/done — закрыть серию прямо сейчас\n"
            "/categories — кандидаты в новые категории\n"
            "/ask <вопрос> — аналитический запрос (например: /ask сколько я потратил на пиво в декабре)"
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
            await msg.answer("Открытой серии нет.")

    @dp.message(Command("categories"), F.chat.type == ChatType.PRIVATE)
    async def on_categories(msg: Message) -> None:
        def fetch() -> list[tuple[str, int, list[str]]]:
            with repo.connect(cfg) as conn:
                return repo.list_category_candidates(conn, limit=20)

        candidates = await asyncio.to_thread(fetch)
        if not candidates:
            await msg.answer("Пока нет кандидатов в новые категории.")
            return

        lines = ["Кандидаты в новые категории (slug × частота — примеры):"]
        for slug, count, examples in candidates:
            lines.append(f"• {slug} × {count} — {', '.join(examples)}")
        lines.append(
            "\nЧтобы одобрить — добавь строку в config/taxonomy.yaml, подними version "
            "и перезапусти бота. Старые позиции в other останутся как есть."
        )
        await msg.answer("\n".join(lines))

    @dp.message(Command("ask"))
    async def on_ask(msg: Message, command: CommandObject) -> None:
        question = (command.args or "").strip()
        if not question:
            await msg.answer(
                "Пришли вопрос после /ask.\n"
                "Пример: /ask сколько я потратил на пиво за декабрь 2026"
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
                "Этот групповой чат не привязан к household. "
                "Добавь chat_id в `chats` и список user_id в `members` в config/households.yaml."
            )
            return

        try:
            answer = await analyst.ask(question, scope)
        except Exception:
            logger.exception("analyst failed")
            await msg.answer("Не получилось ответить, попробуй ещё раз.")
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
                    "Фото получил. Жду продолжение чека — пришли следующие фото или "
                    "/done. Без новых фото закрою серию через 2 минуты.",
                )
        except Exception:
            await _safe_send(bot, msg.chat.id, "Не удалось сохранить фото. Попробуй ещё раз.")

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
