"""ISBN-10 and ISBN-13 validation, check-digit calculation and conversion.

Inputs may contain hyphens or spaces as separators; they are removed before
validation.  An ISBN-10 check character may be ``X`` (value 10), in upper or
lower case.  Only the standard library is used and all results are
deterministic.

Invalid input raises :class:`ISBNError` (a ``ValueError`` subclass).  Non-string
input raises ``TypeError``.
"""

from __future__ import annotations

__all__ = [
    "ISBNError",
    "clean_isbn",
    "isbn10_check_digit",
    "isbn10_to_isbn13",
    "isbn13_check_digit",
    "is_valid_isbn10",
    "is_valid_isbn13",
    "normalize_isbn",
    "validate_isbn10",
    "validate_isbn13",
]

_SEPARATORS = (" ", "-")
_ISBN13_PREFIXES = ("978", "979")


class ISBNError(ValueError):
    """Raised when an ISBN is malformed or has an invalid check digit."""


def _require_str(value: object) -> str:
    if not isinstance(value, str):
        raise TypeError(f"ISBN must be a str, not {type(value).__name__}")
    return value


def clean_isbn(value: str) -> str:
    """Return ``value`` with spaces and hyphens removed and ``x`` upper-cased.

    No other validation is performed.
    """
    text = _require_str(value)
    for separator in _SEPARATORS:
        text = text.replace(separator, "")
    return text.upper()


def _digits_only(text: str, length: int, label: str) -> None:
    if len(text) != length or not text.isascii() or not text.isdigit():
        raise ISBNError(f"{label} must be exactly {length} digits: {text!r}")


def isbn10_check_digit(nine_digits: str) -> str:
    """Return the ISBN-10 check character for the first nine digits.

    The result is a single character: ``"0"``-``"9"`` or ``"X"``.
    """
    text = _require_str(nine_digits)
    _digits_only(text, 9, "ISBN-10 body")
    total = sum((10 - index) * int(digit) for index, digit in enumerate(text))
    check = (11 - total % 11) % 11
    return "X" if check == 10 else str(check)


def isbn13_check_digit(twelve_digits: str) -> str:
    """Return the ISBN-13 check digit (``"0"``-``"9"``) for the first twelve digits."""
    text = _require_str(twelve_digits)
    _digits_only(text, 12, "ISBN-13 body")
    total = sum(
        int(digit) * (1 if index % 2 == 0 else 3)
        for index, digit in enumerate(text)
    )
    return str((10 - total % 10) % 10)


def validate_isbn10(value: str) -> str:
    """Validate an ISBN-10 and return its cleaned form (10 chars, ``X`` upper-case).

    Raises :class:`ISBNError` if the length, characters or check digit are wrong.
    """
    text = clean_isbn(value)
    if len(text) != 10:
        raise ISBNError(f"ISBN-10 must have 10 characters after cleaning: {text!r}")
    body = text[:9]
    if not body.isascii() or not body.isdigit():
        raise ISBNError(f"ISBN-10 body must be 9 digits: {text!r}")
    if text[9] not in "0123456789X":
        raise ISBNError(f"ISBN-10 check character must be a digit or X: {text!r}")
    if isbn10_check_digit(text[:9]) != text[9]:
        raise ISBNError(f"ISBN-10 check digit mismatch: {text!r}")
    return text


def validate_isbn13(value: str) -> str:
    """Validate an ISBN-13 and return its cleaned 13-digit form.

    The prefix must be ``978`` or ``979``.  Raises :class:`ISBNError` otherwise.
    """
    text = clean_isbn(value)
    _digits_only(text, 13, "ISBN-13")
    if text[:3] not in _ISBN13_PREFIXES:
        raise ISBNError(f"ISBN-13 must start with 978 or 979: {text!r}")
    if isbn13_check_digit(text[:12]) != text[12]:
        raise ISBNError(f"ISBN-13 check digit mismatch: {text!r}")
    return text


def is_valid_isbn10(value: str) -> bool:
    """Return ``True`` if ``value`` is a valid ISBN-10, ``False`` otherwise."""
    try:
        validate_isbn10(value)
    except ISBNError:
        return False
    return True


def is_valid_isbn13(value: str) -> bool:
    """Return ``True`` if ``value`` is a valid ISBN-13, ``False`` otherwise."""
    try:
        validate_isbn13(value)
    except ISBNError:
        return False
    return True


def isbn10_to_isbn13(value: str) -> str:
    """Convert a valid ISBN-10 to its 13-digit ISBN-13 equivalent.

    The result uses the ``978`` prefix, keeps the nine body digits and
    recalculates the check digit.  Raises :class:`ISBNError` for invalid input.
    """
    text = validate_isbn10(value)
    body = "978" + text[:9]
    return body + isbn13_check_digit(body)


def normalize_isbn(value: str) -> str:
    """Return the canonical 13-digit ISBN for a valid ISBN-10 or ISBN-13.

    Separators are removed, ISBN-10 values are converted to ISBN-13.
    Raises :class:`ISBNError` if the value is neither a valid ISBN-10 nor ISBN-13.
    """
    text = clean_isbn(value)
    if len(text) == 10:
        return isbn10_to_isbn13(text)
    if len(text) == 13:
        return validate_isbn13(text)
    raise ISBNError(f"ISBN must have 10 or 13 characters after cleaning: {text!r}")
