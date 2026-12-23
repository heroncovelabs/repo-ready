"""Validate and normalize ISBN-10 and ISBN-13 identifiers.

Provides check-digit calculation for both formats, strict validation that
reports why an identifier is invalid, and ISBN-10 to ISBN-13 conversion.
Hyphens and spaces are accepted as separators and removed on normalization;
a trailing lowercase ``x`` in an ISBN-10 is normalized to ``X``.
"""

from __future__ import annotations

from typing import Callable

__all__ = [
    "InvalidISBNError",
    "compact_isbn",
    "isbn10_check_digit",
    "isbn13_check_digit",
    "is_valid_isbn10",
    "is_valid_isbn13",
    "is_valid_isbn",
    "validate_isbn10",
    "validate_isbn13",
    "normalize_isbn",
    "isbn10_to_isbn13",
    "to_isbn13",
]

_SEPARATORS = frozenset("- ")
_ISBN13_PREFIX = "978"


class InvalidISBNError(ValueError):
    """Raised when a value is not a well-formed ISBN."""


def _require_str(value: object, name: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a str, got {type(value).__name__}")
    return value


def _require_digits(value: str, length: int, name: str) -> None:
    if len(value) != length or not (value.isascii() and value.isdigit()):
        raise InvalidISBNError(f"{name} must be exactly {length} ASCII digits, got {value!r}")


def compact_isbn(raw: str) -> str:
    """Strip separators (hyphens, spaces) and uppercase the value."""
    _require_str(raw, "raw")
    compact = "".join(ch for ch in raw.strip() if ch not in _SEPARATORS).upper()
    if not compact:
        raise InvalidISBNError("ISBN is empty")
    return compact


def isbn10_check_digit(first_nine: str) -> str:
    """Return the ISBN-10 check digit (``0``-``9`` or ``X``) for nine digits."""
    _require_str(first_nine, "first_nine")
    _require_digits(first_nine, 9, "ISBN-10 body")
    total = sum((10 - i) * int(ch) for i, ch in enumerate(first_nine))
    check = (11 - total % 11) % 11
    return "X" if check == 10 else str(check)


def isbn13_check_digit(first_twelve: str) -> str:
    """Return the ISBN-13 check digit (``0``-``9``) for twelve digits."""
    _require_str(first_twelve, "first_twelve")
    _require_digits(first_twelve, 12, "ISBN-13 body")
    total = sum(int(ch) * (3 if i % 2 else 1) for i, ch in enumerate(first_twelve))
    return str((10 - total % 10) % 10)


def validate_isbn10(raw: str) -> str:
    """Return the compact ISBN-10 or raise :class:`InvalidISBNError`."""
    isbn = compact_isbn(raw)
    if len(isbn) != 10:
        raise InvalidISBNError(f"ISBN-10 must have 10 characters, got {len(isbn)}")
    body, check = isbn[:9], isbn[9]
    _require_digits(body, 9, "ISBN-10 body")
    if check != "X" and not (check.isascii() and check.isdigit()):
        raise InvalidISBNError(f"ISBN-10 check character must be a digit or X, got {check!r}")
    expected = isbn10_check_digit(body)
    if check != expected:
        raise InvalidISBNError(f"ISBN-10 check digit mismatch: expected {expected}, got {check}")
    return isbn


def validate_isbn13(raw: str) -> str:
    """Return the compact ISBN-13 or raise :class:`InvalidISBNError`."""
    isbn = compact_isbn(raw)
    _require_digits(isbn, 13, "ISBN-13")
    if not isbn.startswith(("978", "979")):
        raise InvalidISBNError(f"ISBN-13 must start with 978 or 979, got {isbn[:3]}")
    expected = isbn13_check_digit(isbn[:12])
    if isbn[12] != expected:
        raise InvalidISBNError(f"ISBN-13 check digit mismatch: expected {expected}, got {isbn[12]}")
    return isbn


def _is_valid(validator: Callable[[str], str], raw: object) -> bool:
    try:
        validator(raw)  # type: ignore[arg-type]
    except (InvalidISBNError, TypeError):
        return False
    return True


def is_valid_isbn10(raw: object) -> bool:
    """Return ``True`` if ``raw`` is a valid ISBN-10 (separators allowed)."""
    return _is_valid(validate_isbn10, raw)


def is_valid_isbn13(raw: object) -> bool:
    """Return ``True`` if ``raw`` is a valid ISBN-13 (separators allowed)."""
    return _is_valid(validate_isbn13, raw)


def is_valid_isbn(raw: object) -> bool:
    """Return ``True`` if ``raw`` is a valid ISBN-10 or ISBN-13."""
    return is_valid_isbn10(raw) or is_valid_isbn13(raw)


def normalize_isbn(raw: str) -> str:
    """Validate an ISBN-10 or ISBN-13 and return its compact form unchanged in kind."""
    isbn = compact_isbn(raw)
    if len(isbn) == 10:
        return validate_isbn10(isbn)
    if len(isbn) == 13:
        return validate_isbn13(isbn)
    raise InvalidISBNError(f"ISBN must have 10 or 13 characters, got {len(isbn)}")


def isbn10_to_isbn13(raw: str) -> str:
    """Convert a valid ISBN-10 to its ``978``-prefixed ISBN-13 equivalent."""
    body = _ISBN13_PREFIX + validate_isbn10(raw)[:9]
    return body + isbn13_check_digit(body)


def to_isbn13(raw: str) -> str:
    """Validate an ISBN-10 or ISBN-13 and return the compact ISBN-13 form."""
    isbn = normalize_isbn(raw)
    return isbn10_to_isbn13(isbn) if len(isbn) == 10 else isbn
