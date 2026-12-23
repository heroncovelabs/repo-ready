"""Parse and validate ISO 9362 Business Identifier Codes (BIC / SWIFT codes).

Pure standard library. A BIC is either 8 or 11 characters long::

    BBBB CC LL [bbb]

- ``BBBB``: bank (business party) code, letters or digits.
- ``CC``: ISO 3166-1 alpha-2 country code (``XK`` is also accepted, as SWIFT
  uses it for Kosovo).
- ``LL``: location code, letters or digits.
- ``bbb``: optional branch code, letters or digits. ``XXX`` denotes the
  primary office, as does omitting the branch.

Validation is strict: only uppercase ASCII letters and digits are accepted,
and input is never trimmed or case-folded. Only the structure and country code
are checked; a valid result does not mean the BIC is registered with SWIFT.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

__all__ = ["BIC", "BICError", "is_valid_bic", "parse_bic"]

_BIC_RE = re.compile(
    r"(?P<bank>[A-Z0-9]{4})"
    r"(?P<country>[A-Z]{2})"
    r"(?P<location>[A-Z0-9]{2})"
    r"(?P<branch>[A-Z0-9]{3})?"
)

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


class BICError(ValueError):
    """Raised when a value is not a valid BIC."""


@dataclass(frozen=True)
class BIC:
    """The fields of a parsed BIC.

    ``branch_code`` is ``None`` for an 8-character code.
    """

    bank_code: str
    country_code: str
    location_code: str
    branch_code: str | None = None

    @property
    def bic8(self) -> str:
        """The 8-character form, without any branch code."""
        return f"{self.bank_code}{self.country_code}{self.location_code}"

    @property
    def bic11(self) -> str:
        """The 11-character form, using ``XXX`` if no branch code was given."""
        return f"{self.bic8}{self.branch_code or 'XXX'}"

    @property
    def is_primary_office(self) -> bool:
        """True if the branch code is omitted or ``XXX``."""
        return self.branch_code in (None, "XXX")

    def __str__(self) -> str:
        return f"{self.bic8}{self.branch_code or ''}"


def parse_bic(code: object) -> BIC:
    """Parse an 8- or 11-character BIC, raising :class:`BICError` if invalid."""
    if not isinstance(code, str):
        raise BICError("BIC must be a string")
    if len(code) not in (8, 11):
        raise BICError("BIC must be 8 or 11 characters long")
    match = _BIC_RE.fullmatch(code)
    if match is None:
        raise BICError(
            "BIC must contain only uppercase ASCII letters and digits, "
            "with letters in the country code"
        )
    if match["country"] not in _COUNTRY_CODES:
        raise BICError(f"unknown BIC country code: {match['country']}")
    return BIC(
        bank_code=match["bank"],
        country_code=match["country"],
        location_code=match["location"],
        branch_code=match["branch"],
    )


def is_valid_bic(code: object) -> bool:
    """Return True if ``code`` is accepted by :func:`parse_bic`."""
    try:
        parse_bic(code)
    except BICError:
        return False
    return True
