"""Validate and normalize ISBN-10 and ISBN-13 identifiers.

Inputs may contain hyphens or spaces as group separators and a lowercase
``x`` check character; normalized output is always the bare digit string
(with an uppercase ``X`` for an ISBN-10 check value of ten).

Invalid input raises :class:`InvalidISBNError` (a ``ValueError``); non-string
input raises ``TypeError``. The ``is_valid_*`` helpers return ``False`` for
malformed strings instead of raising.
"""

from __future__ import annotations

_SEPARATORS = "- "
_ISBN13_PREFIX = "978"


class InvalidISBNError(ValueError):
    """Raised when a value is not a well-formed or checksum-valid ISBN."""


def _require_str(value: object, name: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a str, got {type(value).__name__}")
    return value


def _is_ascii_digits(text: str) -> bool:
    return text.isascii() and text.isdigit()


def _require_digits(value: object, length: int, name: str) -> str:
    text = _require_str(value, name)
    if len(text) != length or not _is_ascii_digits(text):
        raise InvalidISBNError(f"{name} must be exactly {length} ASCII digits, got {text!r}")
    return text


def normalize_isbn(value: str) -> str:
    """Strip separators and return the bare ISBN-10 or ISBN-13 string.

    Only the shape is checked here (length and allowed characters); the
    check digit is not verified. Use :func:`validate_isbn` for that.
    """
    text = _require_str(value, "isbn").strip()
    if not text:
        raise InvalidISBNError("ISBN is empty")
    if text[0] in _SEPARATORS or text[-1] in _SEPARATORS:
        raise InvalidISBNError(f"ISBN must not start or end with a separator: {value!r}")
    compact = "".join(ch for ch in text if ch not in _SEPARATORS).upper()
    if len(compact) == 10 and _is_ascii_digits(compact[:9]):
        if compact[9] == "X" or _is_ascii_digits(compact[9]):
            return compact
    elif len(compact) == 13 and _is_ascii_digits(compact):
        return compact
    raise InvalidISBNError(f"not a well-formed ISBN-10 or ISBN-13: {value!r}")


def isbn10_check_digit(first_nine: str) -> str:
    """Return the ISBN-10 check character ('0'-'9' or 'X') for nine digits."""
    digits = _require_digits(first_nine, 9, "ISBN-10 body")
    total = sum((10 - index) * int(digit) for index, digit in enumerate(digits))
    remainder = (11 - total % 11) % 11
    return "X" if remainder == 10 else str(remainder)


def isbn13_check_digit(first_twelve: str) -> str:
    """Return the ISBN-13 check digit for twelve digits."""
    digits = _require_digits(first_twelve, 12, "ISBN-13 body")
    total = sum((3 if index % 2 else 1) * int(digit) for index, digit in enumerate(digits))
    return str((10 - total % 10) % 10)


def validate_isbn(value: str) -> str:
    """Return the normalized ISBN, raising if its check digit is wrong."""
    compact = normalize_isbn(value)
    if len(compact) == 10:
        expected = isbn10_check_digit(compact[:9])
    else:
        expected = isbn13_check_digit(compact[:12])
    if compact[-1] != expected:
        raise InvalidISBNError(
            f"invalid check digit in {value!r}: expected {expected!r}, got {compact[-1]!r}"
        )
    return compact


def is_valid_isbn(value: str) -> bool:
    """Return True if ``value`` is a valid ISBN-10 or ISBN-13."""
    try:
        validate_isbn(value)
    except InvalidISBNError:
        return False
    return True


def is_valid_isbn10(value: str) -> bool:
    """Return True if ``value`` is a valid ISBN-10."""
    try:
        return len(validate_isbn(value)) == 10
    except InvalidISBNError:
        return False


def is_valid_isbn13(value: str) -> bool:
    """Return True if ``value`` is a valid ISBN-13."""
    try:
        return len(validate_isbn(value)) == 13
    except InvalidISBNError:
        return False


def isbn10_to_isbn13(value: str) -> str:
    """Convert a valid ISBN-10 to its '978'-prefixed ISBN-13 form."""
    compact = validate_isbn(value)
    if len(compact) != 10:
        raise InvalidISBNError(f"expected an ISBN-10, got {value!r}")
    body = _ISBN13_PREFIX + compact[:9]
    return body + isbn13_check_digit(body)


def to_isbn13(value: str) -> str:
    """Return the normalized ISBN-13 for any valid ISBN-10 or ISBN-13."""
    compact = validate_isbn(value)
    return compact if len(compact) == 13 else isbn10_to_isbn13(compact)
