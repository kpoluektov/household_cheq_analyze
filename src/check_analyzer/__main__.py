import asyncio
import logging

from check_analyzer.bot.app import run_bot
from check_analyzer.config import load_config
from check_analyzer.store.repo import init_db


def main() -> None:
    cfg = load_config()
    logging.basicConfig(
        level=cfg.log_level,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    init_db(cfg)
    asyncio.run(run_bot(cfg))


if __name__ == "__main__":
    main()
