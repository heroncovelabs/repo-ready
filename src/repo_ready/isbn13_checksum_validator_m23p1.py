"""Validate and normalize ISBN-10 and ISBN-13 identifiers.

Pure standard-library helpers: nothing is read from disk or the network and
the results depend only on the arguments.

Input handling
--------------
Hyphens and spaces are formatting only and are removed before checking, and
the check character of an ISBN-10 may be ``X`` or ``x`` (meaning 10).

Errors
------
``TypeError`` when a value is not a ``str``.  ``ValueError`` when a string is
malformed (wrong length, unexpected characters, misplaced ``X``) or when a
check digit does not match.  The ``is_valid_*`` predicates never raise for a
string; they return ``False`` instead.
"""

from __future__ import annotations

__all__ = [
    "clean_isbn",
    "isbn10_check_digit",
    "isbn13_check_digit",
    "isbn10_to_isbn13",
    "is_valid_isbn10",
    "is_valid_isbn13",
    "normalize_isbn13",
]

_DIGITS = frozenset("0123456789")
_FORMATTING = frozenset("- ")
_ISBN10_CHECK_VALUE = 10  # the check character "X" stands for ten


def _require_str(value: object) -> str:
    if not isinstance(value, str):
        raise TypeError(f"ISBN must be a str, not {type(value).__name__}")
    return value


def _require_digits(text: str, length: int, label: str) -> None:
    if len(text) != length or not _DIGITS.issuperset(text):
        raise ValueError(f"{label} must be exactly {length} ASCII digits: {text!r}")


def clean_isbn(value: str) -> str:
    """Return ``value`` without hyphens or spaces, with ``x`` upper-cased.

    Only the shape is checked here (ten or thirteen characters, digits only,
    with an optional ``X`` as the final ISBN-10 character); check digits are
    verified by the other functions.
    """
    text = "".join(ch for ch in _require_str(value) if ch not in _FORMATTING).upper()
    if len(text) == 10:
        body, check = text[:9], text[9]
        _require_digits(body, 9, "ISBN-10 body")
        if check != "X" and check not in _DIGITS:
            raise ValueError(f"ISBN-10 check character must be a digit or X: {text!r}")
        return text
    if len(text) == 13:
        _require_digits(text, 13, "ISBN-13")
        return text
    raise ValueError(f"ISBN must have 10 or 13 characters after cleaning: {text!r}")


def isbn10_check_digit(first_nine: str) -> str:
    """Return the ISBN-10 check character for the first nine digits.

    The weighted sum of digits ``d1..d9`` (weights 10..2) is chosen so that
    the total plus the check value is divisible by 11; a check value of 10 is
    written as ``X``.
    """
    body = _require_str(first_nine)
    _require_digits(body, 9, "ISBN-10 body")
    total = sum((10 - index) * int(digit) for index, digit in enumerate(body))
    check = (11 - total % 11) % 11
    return "X" if check == _ISBN10_CHECK_VALUE else str(check)


def isbn13_check_digit(first_twelve: str) -> str:
    """Return the ISBN-13 check digit for the first twelve digits.

    Digits are weighted 1, 3, 1, 3, ... and the check digit brings the total
    up to the next multiple of ten.
    """
    body = _require_str(first_twelve)
    _require_digits(body, 12, "ISBN-13 body")
    total = sum(int(digit) * (1 if index % 2 == 0 else 3) for index, digit in enumerate(body))
    return str((10 - total % 10) % 10)


def is_valid_isbn10(value: str) -> bool:
    """Return ``True`` when ``value`` is a well-formed ISBN-10 with a correct check character."""
    try:
        text = clean_isbn(value)
    except ValueError:
        return False
    if len(text) != 10:
        return False
    return isbn10_check_digit(text[:9]) == text[9]


def is_valid_isbn13(value: str) -> bool:
    """Return ``True`` when ``value`` is a well-formed ISBN-13 with a correct check digit."""
    try:
        text = clean_isbn(value)
    except ValueError:
        return False
    if len(text) != 13:
        return False
    return isbn13_check_digit(text[:12]) == text[12]


def isbn10_to_isbn13(value: str) -> str:
    """Convert a valid ISBN-10 to its ISBN-13 form (978 prefix, recomputed check digit).

    Returns the thirteen-digit string without hyphens.  Raises ``ValueError``
    if ``value`` is not a valid ISBN-10.
    """
    text = clean_isbn(value)
    if len(text) != 10 or not is_valid_isbn10(text):
        raise ValueError(f"not a valid ISBN-10: {value!r}")
    core = "978" + text[:9]
    return core + isbn13_check_digit(core)


def normalize_isbn13(value: str) -> str:
    """Return the canonical ISBN-13 (digits only) for a valid ISBN-10 or ISBN-13.

    ISBN-10 input is converted with :func:`isbn10_to_isbn13`.  Raises
    ``ValueError`` when ``value`` is neither a valid ISBN-10 nor a valid ISBN-13.
    """
    text = clean_isbn(value)
    if len(text) == 10:
        return isbn10_to_isbn13(text)
    if not is_valid_isbn13(text):
        raise ValueError(f"not a valid ISBN-13: {value!r}")
    return text
