"""Parse and validate ISO 9362 BIC/SWIFT codes.

A BIC is either 8 or 11 characters long and has the layout::

    AAAA BB CC DDD
    |    |  |  |
    |    |  |  +-- branch code (optional, 3 alphanumerics)
    |    |  +----- location code (2 alphanumerics)
    |    +-------- ISO 3166-1 country code (2 letters)
    +------------- institution / bank code (4 letters)

:func:`parse_bic` returns a :class:`BicCode` with those fields split out.
Input is stripped of surrounding whitespace and upper-cased before
validation, so ``" deutdeff500 "`` parses as ``DEUTDEFF500``.  Characters
inside the code are never altered otherwise, and no lookups are performed
against any registry: only the format is checked.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

BIC_LENGTHS: tuple[int, ...] = (8, 11)

_BIC_RE = re.compile(r"[A-Z]{4}[A-Z]{2}[A-Z0-9]{2}(?:[A-Z0-9]{3})?")


@dataclass(frozen=True)
class BicCode:
    """The fields of a validated BIC/SWIFT code.

    ``branch_code`` is ``None`` for an 8-character code.
    """

    bank_code: str
    country_code: str
    location_code: str
    branch_code: str | None

    @property
    def code(self) -> str:
        """The full normalized code, 8 or 11 characters long."""
        return (
            self.bank_code
            + self.country_code
            + self.location_code
            + (self.branch_code or "")
        )


def parse_bic(value: str) -> BicCode:
    """Parse and validate a BIC/SWIFT code.

    The value is stripped and upper-cased first.  It must then be exactly
    8 or 11 characters of the form ``AAAA``, ``BB`` (letters), ``CC``
    (letters or digits) and an optional ``DDD`` (letters or digits).

    Raises:
        TypeError: if ``value`` is not a string.
        ValueError: if the normalized value is empty, has a length other
            than 8 or 11, or does not match the BIC layout.
    """
    if not isinstance(value, str):
        raise TypeError("BIC must be a str")
    normalized = value.strip().upper()
    if not normalized:
        raise ValueError("BIC must not be empty")
    if len(normalized) not in BIC_LENGTHS:
        raise ValueError(
            f"BIC must be 8 or 11 characters, got {len(normalized)}"
        )
    if _BIC_RE.fullmatch(normalized) is None:
        raise ValueError("BIC does not match the ISO 9362 layout")
    return BicCode(
        bank_code=normalized[0:4],
        country_code=normalized[4:6],
        location_code=normalized[6:8],
        branch_code=normalized[8:] or None,
    )


def is_valid_bic(value: object) -> bool:
    """Return ``True`` if ``value`` is a well-formed BIC/SWIFT code.

    Never raises: any non-string or malformed value yields ``False``.
    """
    if not isinstance(value, str):
        return False
    try:
        parse_bic(value)
    except ValueError:
        return False
    return True
