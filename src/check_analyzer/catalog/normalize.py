import re

_DECIMAL_SEP = re.compile(r"(\d),(\d)")
_WHITESPACE = re.compile(r"\s+")


def normalize(raw_name: str) -> str:
    """
    Minimal normalization of a receipt line into canonical_name.
    Preserves brand and volume ('Franziskaner Hefeweizen 0,5L' → 'franziskaner hefeweizen 0.5l').
    Unifies decimal separator (comma → dot) and collapses whitespace.
    """
    s = raw_name.strip().lower()
    s = _DECIMAL_SEP.sub(r"\1.\2", s)
    s = _WHITESPACE.sub(" ", s)
    return s
