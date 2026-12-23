"""Validate and normalize ISBN-10 and ISBN-13 identifiers.

Hyphens and spaces are accepted as separators and stripped; any other
character is invalid.  Invalid input raises :class:`IsbnError`.
"""

from __future__ import annotations

__all__ = [
    "IsbnError",
    "isbn10_check_digit",
    "isbn13_check_digit",
    "is_valid_isbn10",
    "is_valid_isbn13",
    "is_valid_isbn",
    "isbn10_to_isbn13",
    "normalize_isbn",
]


class IsbnError(ValueError):
    """Raised when an ISBN is malformed or has a wrong check digit."""


def _clean(value: str) -> str:
    if not isinstance(value, str):
        raise IsbnError("ISBN must be a string")
    cleaned = value.replace("-", "").replace(" ", "")
    if not cleaned:
        raise IsbnError("ISBN is empty")
    return cleaned


def _digits(body: str, length: int) -> list[int]:
    if len(body) != length:
        raise IsbnError(f"expected {length} digits, got {len(body)}")
    if not all(c in "0123456789" for c in body):
        raise IsbnError("ISBN body must contain only ASCII digits")
    return [int(c) for c in body]


def isbn10_check_digit(body: str) -> str:
    """Return the check character ('0'-'9' or 'X') for 9 digits."""
    d = _digits(body, 9)
    total = sum((10 - i) * n for i, n in enumerate(d))
    check = (11 - total % 11) % 11
    return "X" if check == 10 else str(check)


def isbn13_check_digit(body: str) -> str:
    """Return the check digit for the first 12 digits of an ISBN-13."""
    d = _digits(body, 12)
    total = sum(n * (3 if i % 2 else 1) for i, n in enumerate(d))
    return str((10 - total % 10) % 10)


def is_valid_isbn10(value: str) -> bool:
    try:
        c = _clean(value)
        return len(c) == 10 and c[9] == isbn10_check_digit(c[:9])
    except IsbnError:
        return False


def is_valid_isbn13(value: str) -> bool:
    try:
        c = _clean(value)
        return len(c) == 13 and c[12] == isbn13_check_digit(c[:12])
    except IsbnError:
        return False


def is_valid_isbn(value: str) -> bool:
    return is_valid_isbn10(value) or is_valid_isbn13(value)


def isbn10_to_isbn13(value: str) -> str:
    """Convert a valid ISBN-10 to a 13-digit ISBN with the 978 prefix."""
    c = _clean(value)
    if len(c) != 10:
        raise IsbnError("ISBN-10 must have 10 characters")
    if c[9] != isbn10_check_digit(c[:9]):
        raise IsbnError("invalid ISBN-10 check digit")
    body = "978" + c[:9]
    return body + isbn13_check_digit(body)


def normalize_isbn(value: str) -> str:
    """Return a canonical 13-digit ISBN without separators.

    ISBN-10 input is converted; ISBN-13 input is verified.
    """
    c = _clean(value)
    if len(c) == 10:
        return isbn10_to_isbn13(c)
    if len(c) == 13:
        if c[12] != isbn13_check_digit(c[:12]):
            raise IsbnError("invalid ISBN-13 check digit")
        return c
    raise IsbnError(f"ISBN must have 10 or 13 characters, got {len(c)}")
