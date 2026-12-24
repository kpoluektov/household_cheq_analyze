from typing import Any


def resolve_scope(
    households_cfg: dict[str, Any],
    chat_type: str,
    from_user_id: int,
    chat_id: int,
) -> list[int] | None:
    """
    Returns the list of owner_ids the analyst should filter by.
    - DM: always [from_user_id].
    - group/supergroup: members of the household this chat_id belongs to. None if the chat is not configured.
    """
    if chat_type == "private":
        return [from_user_id]

    for h in households_cfg.get("households", []):
        if chat_id in h.get("chats", []):
            members = [int(m) for m in h.get("members", [])]
            return members or None
    return None
