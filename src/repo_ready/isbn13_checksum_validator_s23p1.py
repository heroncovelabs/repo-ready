"""Validate, normalize and convert ISBN-10 and ISBN-13 identifiers.

Pure standard library. Functions:

- ``normalize_isbn``: strip hyphen/space separators, upper-case, and return the
  bare 10- or 13-character form. Raises ``ISBNError`` on malformed input.
- ``isbn10_check_digit`` / ``isbn13_check_digit``: compute the check character
  for a 9-digit / 12-digit body.
- ``is_valid_isbn10`` / ``is_valid_isbn13`` / ``is_valid_isbn``: checksum-aware
  validity predicates (never raise for bad input; return ``False``).
- ``isbn10_to_isbn13``: convert a valid ISBN-10 to its ISBN-13 form (``978``
  prefix, recomputed check digit).
- ``normalize_to_isbn13``: normalize any valid ISBN-10/13 to ISBN-13.

Non-string input raises ``TypeError`` from the normalizing functions.
"""

from __future__ import annotations

__all__ = [
    "ISBNError",
    "normalize_isbn",
    "isbn10_check_digit",
    "isbn13_check_digit",
    "is_valid_isbn10",
    "is_valid_isbn13",
    "is_valid_isbn",
    "isbn10_to_isbn13",
    "normalize_to_isbn13",
]

_SEPARATORS = ("-", " ")
_ISBN13_PREFIX = "978"


class ISBNError(ValueError):
    """Raised when an ISBN is malformed or has an incorrect checksum."""


def _strip_separators(value: str) -> str:
    for sep in _SEPARATORS:
        value = value.replace(sep, "")
    return value.upper()


def _require_str(value: object) -> str:
    if not isinstance(value, str):
        raise TypeError(f"ISBN must be a str, not {type(value).__name__}")
    return value


def _digits(body: str, expected: int) -> list[int]:
    if len(body) != expected or not body.isascii() or not body.isdigit():
        raise ISBNError(f"expected {expected} digits, got {body!r}")
    return [int(ch) for ch in body]


def isbn10_check_digit(body: str) -> str:
    """Return the check character for a 9-digit ISBN-10 body ('0'-'9' or 'X')."""
    digits = _digits(_require_str(body), 9)
    total = sum((10 - i) * d for i, d in enumerate(digits))
    check = (11 - total % 11) % 11
    return "X" if check == 10 else str(check)


def isbn13_check_digit(body: str) -> str:
    """Return the check digit for a 12-digit ISBN-13 body."""
    digits = _digits(_require_str(body), 12)
    total = sum(d * (1 if i % 2 == 0 else 3) for i, d in enumerate(digits))
    return str((10 - total % 10) % 10)


def normalize_isbn(value: str) -> str:
    """Return the canonical bare form of an ISBN-10 or ISBN-13.

    Hyphens and spaces are removed and a trailing ``x`` is upper-cased. The
    result is validated for length, character set and checksum.

    Raises:
        TypeError: if ``value`` is not a string.
        ISBNError: if the value is not a valid ISBN-10 or ISBN-13.
    """
    bare = _strip_separators(_require_str(value))
    if len(bare) == 10:
        if not _is_valid_isbn10_bare(bare):
            raise ISBNError(f"invalid ISBN-10 checksum: {value!r}")
        return bare
    if len(bare) == 13:
        if not _is_valid_isbn13_bare(bare):
            raise ISBNError(f"invalid ISBN-13 checksum: {value!r}")
        return bare
    raise ISBNError(f"ISBN must have 10 or 13 characters after stripping separators: {value!r}")


def _is_valid_isbn10_bare(bare: str) -> bool:
    if len(bare) != 10:
        return False
    body, last = bare[:9], bare[9]
    if not body.isascii() or not body.isdigit():
        return False
    if last != "X" and not ("0" <= last <= "9"):
        return False
    try:
        expected = isbn10_check_digit(body)
    except ISBNError:
        return False
    return last == expected


def _is_valid_isbn13_bare(bare: str) -> bool:
    if len(bare) != 13 or not bare.isascii() or not bare.isdigit():
        return False
    return bare[12] == isbn13_check_digit(bare[:12])


def is_valid_isbn10(value: object) -> bool:
    """Return True if ``value`` is a well-formed ISBN-10 with a valid checksum."""
    if not isinstance(value, str):
        return False
    bare = _strip_separators(value)
    return len(bare) == 10 and _is_valid_isbn10_bare(bare)


def is_valid_isbn13(value: object) -> bool:
    """Return True if ``value`` is a well-formed ISBN-13 with a valid checksum."""
    if not isinstance(value, str):
        return False
    bare = _strip_separators(value)
    return len(bare) == 13 and _is_valid_isbn13_bare(bare)


def is_valid_isbn(value: object) -> bool:
    """Return True if ``value`` is a valid ISBN-10 or ISBN-13."""
    return is_valid_isbn10(value) or is_valid_isbn13(value)


def isbn10_to_isbn13(value: str) -> str:
    """Convert a valid ISBN-10 to its 13-character ISBN-13 form.

    The ``978`` prefix is applied to the first nine digits, and a new ISBN-13
    check digit is computed. The result is bare (no hyphens).

    Raises:
        TypeError: if ``value`` is not a string.
        ISBNError: if ``value`` is not a valid ISBN-10 (including ISBN-13 input).
    """
    bare = _strip_separators(_require_str(value))
    if len(bare) != 10 or not _is_valid_isbn10_bare(bare):
        raise ISBNError(f"not a valid ISBN-10: {value!r}")
    body12 = _ISBN13_PREFIX + bare[:9]
    return body12 + isbn13_check_digit(body12)


def normalize_to_isbn13(value: str) -> str:
    """Return the canonical ISBN-13 form of a valid ISBN-10 or ISBN-13.

    Raises:
        TypeError: if ``value`` is not a string.
        ISBNError: if ``value`` is not a valid ISBN-10 or ISBN-13.
    """
    bare = normalize_isbn(value)
    if len(bare) == 10:
        return isbn10_to_isbn13(bare)
    return bare
