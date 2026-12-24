import logging
from collections.abc import Awaitable, Callable
from typing import Any

from aiogram import BaseMiddleware
from aiogram.types import Message, TelegramObject

logger = logging.getLogger(__name__)

# Public commands — available to anyone (minimum needed for onboarding).
PUBLIC_COMMANDS = frozenset({"start", "whoami"})


def collect_allowed_users(households_cfg: dict) -> set[int]:
    allowed: set[int] = set()
    for h in households_cfg.get("households", []):
        for m in h.get("members", []):
            allowed.add(int(m))
    return allowed


class AllowlistMiddleware(BaseMiddleware):
    """
    Pass only user_ids from the allowlist (union of members across households) or public commands.
    In DMs, unauthorized users get a short rejection carrying their user_id (to forward to the owner).
    In groups, non-commands are silently ignored (to avoid flooding on random chatter); commands are rejected with a reply.
    Key property: the request never reaches handlers → zero tokens spent.
    """

    def __init__(self, allowed_user_ids: set[int]) -> None:
        self._allowed = allowed_user_ids

    async def __call__(
        self,
        handler: Callable[[TelegramObject, dict[str, Any]], Awaitable[Any]],
        event: TelegramObject,
        data: dict[str, Any],
    ) -> Any:
        if not isinstance(event, Message):
            return await handler(event, data)

        user = event.from_user
        user_id = user.id if user else None
        if user_id is not None and user_id in self._allowed:
            return await handler(event, data)

        text = event.text or ""
        is_command = text.startswith("/")
        is_private = event.chat.type == "private"

        if is_command:
            cmd = text.split(maxsplit=1)[0].lstrip("/").split("@")[0].lower()
            if cmd in PUBLIC_COMMANDS:
                return await handler(event, data)

        logger.info(
            "allowlist reject: user_id=%s chat_id=%s chat_type=%s text=%r",
            user_id,
            event.chat.id,
            event.chat.type,
            (text[:40] + "…") if len(text) > 40 else text,
        )

        if is_private or is_command:
            try:
                await event.answer(
                    f"Этот бот приватный. Твой user_id: {user_id}. "
                    "Попроси владельца добавить тебя в household."
                )
            except Exception:
                logger.exception("allowlist: failed to send rejection")
        return None
