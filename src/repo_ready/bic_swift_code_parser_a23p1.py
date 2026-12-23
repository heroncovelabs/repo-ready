"""Parse and validate ISO 9362 business identifier codes (BIC / SWIFT codes).

Pure standard library, no network or registry lookups. A code is 8 or 11
characters long:

- ``bank_code``: 4 characters, ``A-Z`` or ``0-9`` (the "business party prefix";
  digits are permitted since ISO 9362:2014).
- ``country_code``: 2 letters, an ISO 3166-1 alpha-2 code, or ``XK`` (Kosovo,
  user-assigned but used by SWIFT).
- ``location_code``: 2 characters, ``A-Z`` or ``0-9``.
- ``branch_code``: optional 3 characters, ``A-Z`` or ``0-9``; ``None`` for
  8-character codes.

Input is matched strictly: lowercase letters, whitespace and separators are
rejected rather than normalised. A successful parse means the code is
well-formed, not that it is registered to any institution.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

__all__ = ["BicCode", "BicError", "is_valid_bic", "parse_bic"]

_COUNTRY_CODES = frozenset(
    """
    AD AE AF AG AI AL AM AO AQ AR AS AT AU AW AX AZ
    BA BB BD BE BF BG BH BI BJ BL BM BN BO BQ BR BS BT BV BW BY BZ
    CA CC CD CF CG CH CI CK CL CM CN CO CR CU CV CW CX CY CZ
    DE DJ DK DM DO DZ
    EC EE EG EH ER ES ET
    FI FJ FK FM FO FR
    GA GB GD GE GF GG GH GI GL GM GN GP GQ GR GS GT GU GW GY
    HK HM HN HR HT HU
    ID IE IL IM IN IO IQ IR IS IT
    JE JM JO JP
    KE KG KH KI KM KN KP KR KW KY KZ
    LA LB LC LI LK LR LS LT LU LV LY
    MA MC MD ME MF MG MH MK ML MM MN MO MP MQ MR MS MT MU MV MW MX MY MZ
    NA NC NE NF NG NI NL NO NP NR NU NZ
    OM
    PA PE PF PG PH PK PL PM PN PR PS PT PW PY
    QA
    RE RO RS RU RW
    SA SB SC SD SE SG SH SI SJ SK SL SM SN SO SR SS ST SV SX SY SZ
    TC TD TF TG TH TJ TK TL TM TN TO TR TT TV TW TZ
    UA UG UM US UY UZ
    VA VC VE VG VI VN VU
    WF WS
    XK
    YE YT
    ZA ZM ZW
    """.split()
)

_BIC_RE = re.compile(
    r"(?P<bank>[A-Z0-9]{4})"
    r"(?P<country>[A-Z]{2})"
    r"(?P<location>[A-Z0-9]{2})"
    r"(?P<branch>[A-Z0-9]{3})?"
)


class BicError(ValueError):
    """Raised when a value is not a well-formed BIC."""


@dataclass(frozen=True)
class BicCode:
    """The fields of a parsed BIC. ``str()`` returns the original code."""

    bank_code: str
    country_code: str
    location_code: str
    branch_code: str | None = None

    def __str__(self) -> str:
        return (
            self.bank_code
            + self.country_code
            + self.location_code
            + (self.branch_code or "")
        )


def parse_bic(code: object) -> BicCode:
    """Split an 8- or 11-character BIC into its fields.

    Raises ``BicError`` for non-strings, wrong lengths, disallowed characters
    and unknown country codes.
    """
    if not isinstance(code, str):
        raise BicError(f"BIC must be a string, not {type(code).__name__}")
    if len(code) not in (8, 11):
        raise BicError(f"BIC must be 8 or 11 characters long, got {len(code)}")
    match = _BIC_RE.fullmatch(code)
    if match is None:
        raise BicError(f"BIC contains characters not allowed in their position: {code!r}")
    bank, country, location, branch = match.group("bank", "country", "location", "branch")
    if country not in _COUNTRY_CODES:
        raise BicError(f"unknown BIC country code: {country!r}")
    return BicCode(bank, country, location, branch)


def is_valid_bic(code: object) -> bool:
    """Return ``True`` if ``parse_bic`` accepts ``code``."""
    try:
        parse_bic(code)
    except BicError:
        return False
    return True
