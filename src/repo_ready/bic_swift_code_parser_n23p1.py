"""Parse and validate ISO 9362 BIC (SWIFT) codes.

A BIC is 8 or 11 characters long and is laid out as follows:

====================  ===========  =========================
Field                 Positions    Allowed characters
====================  ===========  =========================
bank code             1-4          ``A-Z`` and ``0-9``
country code          5-6          ``A-Z``
location code         7-8          ``A-Z`` and ``0-9``
branch code (opt.)    9-11         ``A-Z`` and ``0-9``
====================  ===========  =========================

Input is taken exactly as given: it is not stripped or upper-cased, so
whitespace, separators, lowercase and non-ASCII characters are all rejected.
Only the structure is validated; the country code is not looked up in the
ISO 3166 registry and no check is made that the BIC has been assigned.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_VALID_LENGTHS = (8, 11)

# Explicit ASCII ranges: ``str.isalnum`` and ``\d`` also accept non-ASCII.
_ALNUM_RE = re.compile(r"[A-Z0-9]+")
_ALPHA_RE = re.compile(r"[A-Z]+")

# (field name, slice, pattern, description), in the order they are checked.
_FIELDS = (
    ("bank code", slice(0, 4), _ALNUM_RE, "A-Z or 0-9"),
    ("country code", slice(4, 6), _ALPHA_RE, "A-Z"),
    ("location code", slice(6, 8), _ALNUM_RE, "A-Z or 0-9"),
    ("branch code", slice(8, 11), _ALNUM_RE, "A-Z or 0-9"),
)


class BicError(ValueError):
    """Raised when a string is not a structurally valid BIC."""


@dataclass(frozen=True)
class Bic:
    """The fields of a parsed BIC.

    ``branch_code`` is ``None`` for an 8-character BIC; an explicit ``XXX``
    branch in an 11-character BIC is preserved as written.
    """

    bank_code: str
    country_code: str
    location_code: str
    branch_code: str | None = None


def parse_bic(code: str) -> Bic:
    """Parse ``code`` into its bank, country, location and branch fields.

    Raises:
        TypeError: if ``code`` is not a string.
        BicError: if the length is not 8 or 11, or a field contains a
            character it does not allow.  The first invalid field is reported.
    """
    if not isinstance(code, str):
        raise TypeError(f"BIC must be a str, not {type(code).__name__}")
    if len(code) not in _VALID_LENGTHS:
        raise BicError(f"BIC must be 8 or 11 characters long, got {len(code)}")
    for name, span, pattern, allowed in _FIELDS:
        value = code[span]
        # The branch code is empty for an 8-character BIC.
        if value and not pattern.fullmatch(value):
            raise BicError(f"BIC {name} must contain only {allowed}: {value!r}")
    return Bic(
        bank_code=code[0:4],
        country_code=code[4:6],
        location_code=code[6:8],
        branch_code=code[8:11] or None,
    )


def is_valid_bic(code: str) -> bool:
    """Return whether ``code`` is a structurally valid BIC.

    Raises:
        TypeError: if ``code`` is not a string.
    """
    try:
        parse_bic(code)
    except BicError:
        return False
    return True
