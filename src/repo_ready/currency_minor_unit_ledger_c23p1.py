"""Exact money amounts held as integer ISO-4217 minor units.

A :class:`Money` value stores an ``int`` count of minor units (cents, yen,
fils, ...) together with its ISO-4217 currency code.  The number of minor
units per major unit comes from :data:`MINOR_UNIT_EXPONENTS`, so ``USD 1.23``
is stored as ``123`` and ``JPY 1000`` as ``1000``.

Arithmetic is exact: there is no floating point and no implicit rounding.
Amounts that cannot be represented in the currency's minor unit are rejected.
Operations between different currencies raise :class:`CurrencyMismatchError`.

Only the Python standard library is used.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from decimal import Decimal
from functools import total_ordering
from typing import Iterable, Union

__all__ = [
    "CurrencyError",
    "CurrencyMismatchError",
    "MINOR_UNIT_EXPONENTS",
    "Money",
    "MoneyInput",
    "minor_unit_exponent",
    "total_in_currency",
]


class CurrencyError(ValueError):
    """Raised for a malformed or unknown ISO-4217 currency code."""


class CurrencyMismatchError(TypeError):
    """Raised when money in different currencies is combined or compared."""


_EXPONENT_0 = (
    "BIF CLP DJF GNF ISK JPY KMF KRW PYG RWF UGX UYI VND VUV XAF XOF XPF"
)
_EXPONENT_2 = (
    "AED AFN ALL AMD ANG AOA ARS AUD AWG AZN BAM BBD BDT BGN BMD BND BOB BRL "
    "BSD BTN BWP BYN BZD CAD CDF CHE CHF CHW CNY COP CRC CUP CZK DKK DOP DZD "
    "EGP ERN ETB EUR FJD FKP GBP GEL GHS GIP GMD GTQ GYD HKD HNL HTG HUF IDR "
    "ILS INR IRR JMD KES KGS KHR KYD KZT LAK LBP LKR LRD LSL MAD MDL MGA MKD "
    "MMK MNT MOP MRU MUR MVR MWK MXN MYR MZN NAD NGN NIO NOK NPR NZD PAB PEN "
    "PGK PHP PKR PLN QAR RON RSD RUB SAR SBD SCR SDG SEK SGD SHP SLE SLL SOS "
    "SRD SSP STN SVC SYP SZL THB TJS TMT TRY TTD TWD TZS UAH USD UYU UZS VES "
    "WST XCD YER ZAR ZMW"
)
_EXPONENT_3 = "BHD IQD JOD KWD LYD OMR TND"
_EXPONENT_4 = "CLF UYW"

MINOR_UNIT_EXPONENTS: dict[str, int] = {
    **{code: 0 for code in _EXPONENT_0.split()},
    **{code: 2 for code in _EXPONENT_2.split()},
    **{code: 3 for code in _EXPONENT_3.split()},
    **{code: 4 for code in _EXPONENT_4.split()},
}

_CODE_RE = re.compile(r"[A-Z]{3}")
_DECIMAL_RE = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)")

MoneyInput = Union[str, int, Decimal]


def minor_unit_exponent(currency: str) -> int:
    """Return the number of minor-unit decimal places for ``currency``.

    Raises :class:`CurrencyError` if the code is not a string, is not three
    upper-case ASCII letters, or is not a known ISO-4217 currency.
    """
    if not isinstance(currency, str):
        raise CurrencyError(
            f"currency code must be str, not {type(currency).__name__}"
        )
    if not _CODE_RE.fullmatch(currency):
        raise CurrencyError(f"malformed currency code: {currency!r}")
    try:
        return MINOR_UNIT_EXPONENTS[currency]
    except KeyError:
        raise CurrencyError(f"unknown ISO-4217 currency: {currency!r}") from None


def _to_minor_units(amount: MoneyInput, currency: str, exponent: int) -> int:
    """Convert a major-unit amount to minor units without rounding."""
    if isinstance(amount, bool) or isinstance(amount, float):
        raise TypeError("amount must be str, int or Decimal, not float or bool")
    if isinstance(amount, int):
        return amount * 10**exponent
    if isinstance(amount, str):
        if not _DECIMAL_RE.fullmatch(amount):
            raise ValueError(f"invalid decimal amount: {amount!r}")
        value = Decimal(amount)
    elif isinstance(amount, Decimal):
        value = amount
    else:
        raise TypeError(
            f"amount must be str, int or Decimal, not {type(amount).__name__}"
        )
    if not value.is_finite():
        raise ValueError(f"amount must be finite: {amount!r}")

    sign, digits, texp = value.as_tuple()
    coefficient = int("".join(map(str, digits)))
    if texp >= 0:
        minor = coefficient * 10 ** (texp + exponent)
    else:
        fraction = -texp
        while fraction > 0 and coefficient % 10 == 0:
            coefficient //= 10
            fraction -= 1
        if fraction > exponent:
            raise ValueError(
                f"amount {amount!s} has more precision than {currency} allows "
                f"({exponent} minor-unit decimal places)"
            )
        minor = coefficient * 10 ** (exponent - fraction)
    return -minor if sign else minor


def _require_same_currency(left: Money, right: Money) -> None:
    if left.currency != right.currency:
        raise CurrencyMismatchError(
            f"cannot combine {left.currency} with {right.currency}"
        )


@total_ordering
@dataclass(frozen=True)
class Money:
    """An exact amount in integer minor units of one ISO-4217 currency."""

    minor_units: int
    currency: str

    def __post_init__(self) -> None:
        if isinstance(self.minor_units, bool) or not isinstance(self.minor_units, int):
            raise TypeError(
                f"minor_units must be int, not {type(self.minor_units).__name__}"
            )
        minor_unit_exponent(self.currency)

    @classmethod
    def from_major(cls, amount: MoneyInput, currency: str) -> Money:
        """Build an amount from a major-unit value such as ``"12.34"``.

        ``str``, ``int`` and ``Decimal`` are accepted; ``float`` is rejected.
        Strings must be plain decimal notation.  An amount with more decimal
        places than the currency's minor unit raises :class:`ValueError`.
        """
        exponent = minor_unit_exponent(currency)
        return cls(_to_minor_units(amount, currency, exponent), currency)

    def to_major(self) -> Decimal:
        """Return the exact major-unit amount as a :class:`Decimal`."""
        exponent = minor_unit_exponent(self.currency)
        return Decimal(f"{self.minor_units}e-{exponent}")

    def __str__(self) -> str:
        exponent = minor_unit_exponent(self.currency)
        sign = "-" if self.minor_units < 0 else ""
        digits = str(abs(self.minor_units)).rjust(exponent + 1, "0")
        if exponent:
            text = f"{digits[:-exponent]}.{digits[-exponent:]}"
        else:
            text = digits
        return f"{sign}{text} {self.currency}"

    def __add__(self, other: object) -> Money:
        if not isinstance(other, Money):
            return NotImplemented
        _require_same_currency(self, other)
        return Money(self.minor_units + other.minor_units, self.currency)

    def __sub__(self, other: object) -> Money:
        if not isinstance(other, Money):
            return NotImplemented
        _require_same_currency(self, other)
        return Money(self.minor_units - other.minor_units, self.currency)

    def __neg__(self) -> Money:
        return Money(-self.minor_units, self.currency)

    def __mul__(self, factor: object) -> Money:
        if isinstance(factor, bool) or not isinstance(factor, int):
            return NotImplemented
        return Money(self.minor_units * factor, self.currency)

    __rmul__ = __mul__

    def __lt__(self, other: object) -> bool:
        if not isinstance(other, Money):
            return NotImplemented
        _require_same_currency(self, other)
        return self.minor_units < other.minor_units


def total_in_currency(amounts: Iterable[Money], currency: str) -> Money:
    """Sum ``amounts`` into ``currency``; an empty iterable gives zero.

    Every element must be a :class:`Money` in ``currency``; otherwise
    :class:`TypeError` or :class:`CurrencyMismatchError` is raised.
    """
    minor_unit_exponent(currency)
    result = Money(0, currency)
    for amount in amounts:
        if not isinstance(amount, Money):
            raise TypeError(
                f"expected Money, not {type(amount).__name__}"
            )
        result = result + amount
    return result
