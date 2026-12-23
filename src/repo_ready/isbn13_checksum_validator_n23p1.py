"""Validate and normalize ISBN-10 and ISBN-13 identifiers.

Hyphens and spaces are accepted as separators and stripped. A lowercase
``x`` check digit on ISBN-10 is treated as ``X``. All functions are pure and
deterministic; malformed input raises :class:`InvalidISBNError` (or
``TypeError`` for non-string arguments), while the ``is_valid_*`` helpers
return ``False`` instead of raising.
"""

from __future__ import annotations

__all__ = [
    "InvalidISBNError",
    "compact_isbn",
    "isbn10_check_digit",
    "isbn13_check_digit",
    "is_valid_isbn10",
    "is_valid_isbn13",
    "is_valid_isbn",
    "isbn10_to_isbn13",
    "normalize_isbn",
]

_SEPARATORS = frozenset("- ")
_ISBN10_CHECK_CHARS = frozenset("0123456789X")
_ISBN13_PREFIX = "978"
_ISBN13_PREFIXES = ("978", "979")


class InvalidISBNError(ValueError):
    """Raised when an ISBN is malformed or its check digit is wrong."""


def _require_str(value: object, name: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a str, got {type(value).__name__}")
    return value


def _require_digits(value: str, length: int, name: str) -> None:
    if len(value) != length or not (value.isascii() and value.isdigit()):
        raise InvalidISBNError(f"{name} must be exactly {length} ASCII digits, got {value!r}")


def compact_isbn(raw: str) -> str:
    """Strip separators and uppercase ``x``; check structure but not the checksum."""
    _require_str(raw, "raw")
    compact = "".join(ch for ch in raw.strip() if ch not in _SEPARATORS).upper()
    if not compact:
        raise InvalidISBNError("ISBN is empty")
    if len(compact) == 10:
        body, check = compact[:9], compact[9]
        if not (body.isascii() and body.isdigit()) or check not in _ISBN10_CHECK_CHARS:
            raise InvalidISBNError(f"malformed ISBN-10: {raw!r}")
    elif len(compact) == 13:
        if not (compact.isascii() and compact.isdigit()):
            raise InvalidISBNError(f"malformed ISBN-13: {raw!r}")
    else:
        raise InvalidISBNError(f"ISBN must have 10 or 13 characters, got {len(compact)}: {raw!r}")
    return compact


def isbn10_check_digit(first9: str) -> str:
    """Return the ISBN-10 check character (``0``-``9`` or ``X``) for 9 digits."""
    _require_str(first9, "first9")
    _require_digits(first9, 9, "first9")
    total = sum((10 - i) * int(d) for i, d in enumerate(first9))
    value = (11 - total % 11) % 11
    return "X" if value == 10 else str(value)


def isbn13_check_digit(first12: str) -> str:
    """Return the ISBN-13 check digit for 12 digits."""
    _require_str(first12, "first12")
    _require_digits(first12, 12, "first12")
    total = sum(int(d) * (3 if i % 2 else 1) for i, d in enumerate(first12))
    return str((10 - total % 10) % 10)


def is_valid_isbn10(raw: str) -> bool:
    """Return True if ``raw`` is a well-formed ISBN-10 with a correct check digit."""
    try:
        compact = compact_isbn(raw)
    except (InvalidISBNError, TypeError):
        return False
    return len(compact) == 10 and isbn10_check_digit(compact[:9]) == compact[9]


def is_valid_isbn13(raw: str) -> bool:
    """Return True if ``raw`` is a well-formed ISBN-13 with a correct check digit."""
    try:
        compact = compact_isbn(raw)
    except (InvalidISBNError, TypeError):
        return False
    return (
        len(compact) == 13
        and compact.startswith(_ISBN13_PREFIXES)
        and isbn13_check_digit(compact[:12]) == compact[12]
    )


def is_valid_isbn(raw: str) -> bool:
    """Return True if ``raw`` is a valid ISBN-10 or ISBN-13."""
    return is_valid_isbn10(raw) or is_valid_isbn13(raw)


def isbn10_to_isbn13(isbn10: str) -> str:
    """Convert a valid ISBN-10 to its compact ``978``-prefixed ISBN-13."""
    compact = compact_isbn(isbn10)
    if not is_valid_isbn10(compact):
        raise InvalidISBNError(f"not a valid ISBN-10: {isbn10!r}")
    body = _ISBN13_PREFIX + compact[:9]
    return body + isbn13_check_digit(body)


def normalize_isbn(raw: str) -> str:
    """Return the canonical compact ISBN-13 for a valid ISBN-10 or ISBN-13."""
    compact = compact_isbn(raw)
    if len(compact) == 10:
        return isbn10_to_isbn13(compact)
    if not is_valid_isbn13(compact):
        raise InvalidISBNError(f"not a valid ISBN-13: {raw!r}")
    return compact
