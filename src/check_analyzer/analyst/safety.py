import re

_FORBIDDEN = re.compile(
    r"\b(insert|update|delete|drop|alter|create|attach|detach|copy|truncate|grant|revoke|replace|export|import|install|load|set|pragma|vacuum)\b",
    re.IGNORECASE,
)
_ALLOWED_PREFIX = re.compile(r"^\s*(with|select)\b", re.IGNORECASE)


class UnsafeSqlError(ValueError):
    pass


def assert_safe_sql(sql: str) -> None:
    """
    Allows only SELECT/WITH queries; rejects DDL/DML and control statements.
    Simple defense — the analyst has no write access by design.
    """
    if not _ALLOWED_PREFIX.match(sql):
        raise UnsafeSqlError("only SELECT/WITH queries are allowed")
    if _FORBIDDEN.search(sql):
        raise UnsafeSqlError("forbidden keyword detected")
    if ";" in sql.rstrip(" ;"):
        raise UnsafeSqlError("multiple statements are not allowed")
