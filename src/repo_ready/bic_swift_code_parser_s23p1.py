"""Parse and validate ISO 9362 BIC (SWIFT) codes.

Pure standard library. A BIC is either 8 or 11 characters:

- ``BBBB``: 4-letter institution (bank) code.
- ``CC``: 2-letter ISO 3166-1 country code.
- ``LL``: 2-character location code (letters or digits).
- ``BBB``: optional 3-character branch code (letters or digits). ``XXX`` denotes
  the primary office; other branch codes must not start with ``X``.

``parse_bic`` returns a frozen :class:`BicCode` or raises ``ValueError`` (or
``TypeError`` for non-string input). ``is_valid_bic`` returns a boolean.

Input is stripped of surrounding whitespace and upper-cased before validation,
so ``" deutdeff500 "`` parses the same as ``"DEUTDEFF500"``. Internal whitespace
and any other punctuation are rejected.

Location-code flags follow the SWIFT convention for the second location
character: ``0`` marks a test BIC, ``1`` a passive participant and ``2`` a
reverse-billing BIC.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

__all__ = ["BicCode", "is_valid_bic", "parse_bic"]

_BIC_RE = re.compile(
    r"^(?P<bank>[A-Z]{4})"
    r"(?P<country>[A-Z]{2})"
    r"(?P<location>[A-Z0-9]{2})"
    r"(?P<branch>[A-Z0-9]{3})?$"
)

_PRIMARY_OFFICE_BRANCH = "XXX"
_RESERVED_BRANCH_PREFIX = "X"


@dataclass(frozen=True)
class BicCode:
    """Components of a validated BIC code."""

    code: str
    bank_code: str
    country_code: str
    location_code: str
    branch_code: str | None
    is_primary_office: bool
    is_test_bic: bool
    is_passive_participant: bool
    is_reverse_billing: bool

    @property
    def is_eleven_character(self) -> bool:
        """True when the code carries an explicit branch code."""
        return self.branch_code is not None


def _normalise(value: object) -> str:
    if not isinstance(value, str):
        raise TypeError(f"BIC code must be a str, not {type(value).__name__}")
    return value.strip().upper()


def parse_bic(value: object) -> BicCode:
    """Parse an 8- or 11-character BIC into its bank, country, location and branch parts.

    Raises:
        TypeError: if ``value`` is not a string.
        ValueError: if ``value`` is not a well-formed BIC.
    """
    code = _normalise(value)
    if len(code) not in (8, 11):
        raise ValueError(f"BIC code must be 8 or 11 characters, got {len(code)}: {code!r}")

    match = _BIC_RE.match(code)
    if match is None:
        raise ValueError(f"malformed BIC code: {code!r}")

    branch = match.group("branch")
    if branch is not None and branch != _PRIMARY_OFFICE_BRANCH and branch.startswith(_RESERVED_BRANCH_PREFIX):
        raise ValueError(f"branch code {branch!r} is reserved; only 'XXX' may start with 'X'")

    location = match.group("location")
    second = location[1]
    return BicCode(
        code=code,
        bank_code=match.group("bank"),
        country_code=match.group("country"),
        location_code=location,
        branch_code=branch,
        is_primary_office=branch == _PRIMARY_OFFICE_BRANCH,
        is_test_bic=second == "0",
        is_passive_participant=second == "1",
        is_reverse_billing=second == "2",
    )


def is_valid_bic(value: object) -> bool:
    """Return True when ``value`` is a well-formed BIC; never raises on bad input."""
    try:
        parse_bic(value)
    except (TypeError, ValueError):
        return False
    return True
