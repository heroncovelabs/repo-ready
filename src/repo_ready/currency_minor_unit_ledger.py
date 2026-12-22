"""Exact monetary amounts held as integer ISO-4217 minor units.

A :class:`Money` value is a non-negative or negative integer count of the
currency's smallest unit (for example cents for ``USD``, yen for ``JPY`` and
fils for ``BHD``) together with its ISO-4217 code.  Because the amount is an
integer and the currency is part of the value, arithmetic is exact and mixing
currencies raises :class:`CurrencyMismatchError` instead of silently adding
numbers that do not share a unit.

Conversions from text or :class:`decimal.Decimal` never round: a major amount
with more fractional digits than its currency allows raises
:class:`InvalidAmountError`.  Floats are rejected outright.

Only the Python standard library is used.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation

__all__ = [
    "CURRENCY_MINOR_UNITS",
    "CurrencyMismatchError",
    "InvalidAmountError",
    "MinorUnitLedger",
    "Money",
    "MoneyError",
    "UnknownCurrencyError",
    "minor_unit_exponent",
]


class MoneyError(ValueError):
    """Base class for all monetary errors raised by this module."""


class UnknownCurrencyError(MoneyError):
    """The currency code is not a supported ISO-4217 code."""


class CurrencyMismatchError(MoneyError):
    """An operation mixed two different currencies."""


class InvalidAmountError(MoneyError):
    """An amount is not representable exactly in minor units."""


# ISO-4217 minor-unit exponents (number of decimal places) for supported codes.
CURRENCY_MINOR_UNITS: dict[str, int] = {
    # 0 decimal places
    "BIF": 0,
    "CLP": 0,
    "DJF": 0,
    "GNF": 0,
    "ISK": 0,
    "JPY": 0,
    "KMF": 0,
    "KRW": 0,
    "PYG": 0,
    "RWF": 0,
    "UGX": 0,
    "UYI": 0,
    "VND": 0,
    "VUV": 0,
    "XAF": 0,
    "XOF": 0,
    "XPF": 0,
    # 2 decimal places
    "AED": 2,
    "ARS": 2,
    "AUD": 2,
    "BRL": 2,
    "CAD": 2,
    "CHF": 2,
    "CNY": 2,
    "COP": 2,
    "CZK": 2,
    "DKK": 2,
    "EGP": 2,
    "EUR": 2,
    "GBP": 2,
    "HKD": 2,
    "HUF": 2,
    "IDR": 2,
    "ILS": 2,
    "INR": 2,
    "MXN": 2,
    "MYR": 2,
    "NOK": 2,
    "NZD": 2,
    "PHP": 2,
    "PLN": 2,
    "RON": 2,
    "RUB": 2,
    "SAR": 2,
    "SEK": 2,
    "SGD": 2,
    "THB": 2,
    "TRY": 2,
    "TWD": 2,
    "USD": 2,
    "ZAR": 2,
    # 3 decimal places
    "BHD": 3,
    "IQD": 3,
    "JOD": 3,
    "KWD": 3,
    "LYD": 3,
    "OMR": 3,
    "TND": 3,
    # 4 decimal places
    "CLF": 4,
    "UYW": 4,
}

_CODE_RE = re.compile(r"[A-Z]{3}")
_DECIMAL_TEXT_RE = re.compile(r"[+-]?[0-9]+(\.[0-9]+)?")


def minor_unit_exponent(currency: str) -> int:
    """Return the number of minor-unit decimal places for ``currency``."""
    if not isinstance(currency, str):
        raise TypeError(f"currency must be a str, got {type(currency).__name__}")
    if not _CODE_RE.fullmatch(currency):
        raise UnknownCurrencyError(f"currency must be three uppercase letters: {currency!r}")
    try:
        return CURRENCY_MINOR_UNITS[currency]
    except KeyError:
        raise UnknownCurrencyError(f"unsupported ISO-4217 currency: {currency!r}") from None


def _check_units(units: object) -> int:
    if isinstance(units, bool) or not isinstance(units, int):
        raise TypeError(f"minor units must be an int, got {type(units).__name__}")
    return units


def _decimal_to_units(value: Decimal, exponent: int) -> int:
    """Convert a finite Decimal to minor units exactly, without rounding."""
    if not value.is_finite():
        raise InvalidAmountError(f"amount must be finite: {value!r}")
    sign, digits, power = value.as_tuple()
    coefficient = int("".join(str(d) for d in digits)) if digits else 0
    shift = int(power) + exponent
    if shift >= 0:
        units = coefficient * 10**shift
    else:
        divisor = 10 ** (-shift)
        if coefficient % divisor:
            raise InvalidAmountError(
                f"amount has more than {exponent} decimal places: {value!s}"
            )
        units = coefficient // divisor
    return -units if sign else units


@dataclass(frozen=True)
class Money:
    """An exact amount of one currency expressed in integer minor units."""

    minor_units: int
    currency: str

    def __post_init__(self) -> None:
        _check_units(self.minor_units)
        minor_unit_exponent(self.currency)

    @classmethod
    def from_minor(cls, minor_units: int, currency: str) -> Money:
        """Build an amount directly from integer minor units."""
        return cls(minor_units, currency)

    @classmethod
    def from_major(cls, amount: str | int | Decimal, currency: str) -> Money:
        """Build an amount from a major-unit value such as ``"12.34"`` for USD.

        Accepts ``str``, ``int`` or ``Decimal``.  Floats, booleans and values
        with more fractional digits than the currency allows are rejected.
        """
        exponent = minor_unit_exponent(currency)
        if isinstance(amount, bool) or not isinstance(amount, (str, int, Decimal)):
            raise TypeError(
                f"amount must be a str, int or Decimal, got {type(amount).__name__}"
            )
        if isinstance(amount, str):
            if not _DECIMAL_TEXT_RE.fullmatch(amount):
                raise InvalidAmountError(f"not a plain decimal amount: {amount!r}")
            value = Decimal(amount)
        elif isinstance(amount, int):
            value = Decimal(amount)
        else:
            value = amount
        return cls(_decimal_to_units(value, exponent), currency)

    def to_major_string(self) -> str:
        """Render the amount with exactly the currency's minor-unit decimals."""
        exponent = minor_unit_exponent(self.currency)
        sign = "-" if self.minor_units < 0 else ""
        digits = str(abs(self.minor_units))
        if exponent == 0:
            return f"{sign}{digits}"
        digits = digits.rjust(exponent + 1, "0")
        return f"{sign}{digits[:-exponent]}.{digits[-exponent:]}"

    def _require_same_currency(self, other: object) -> Money:
        if not isinstance(other, Money):
            raise TypeError(f"expected Money, got {type(other).__name__}")
        if other.currency != self.currency:
            raise CurrencyMismatchError(
                f"cannot combine {self.currency} with {other.currency}"
            )
        return other

    def __add__(self, other: object) -> Money:
        rhs = self._require_same_currency(other)
        return Money(self.minor_units + rhs.minor_units, self.currency)

    def __sub__(self, other: object) -> Money:
        rhs = self._require_same_currency(other)
        return Money(self.minor_units - rhs.minor_units, self.currency)

    def __mul__(self, factor: object) -> Money:
        if isinstance(factor, bool) or not isinstance(factor, int):
            raise TypeError(f"factor must be an int, got {type(factor).__name__}")
        return Money(self.minor_units * factor, self.currency)

    __rmul__ = __mul__

    def __neg__(self) -> Money:
        return Money(-self.minor_units, self.currency)

    def __lt__(self, other: object) -> bool:
        return self.minor_units < self._require_same_currency(other).minor_units

    def __le__(self, other: object) -> bool:
        return self.minor_units <= self._require_same_currency(other).minor_units

    def __gt__(self, other: object) -> bool:
        return self.minor_units > self._require_same_currency(other).minor_units

    def __ge__(self, other: object) -> bool:
        return self.minor_units >= self._require_same_currency(other).minor_units


class MinorUnitLedger:
    """Running balances per currency, kept as integer minor units.

    Each currency has its own balance; posting or reading one currency never
    touches another.
    """

    def __init__(self) -> None:
        self._balances: dict[str, int] = {}

    def post(self, amount: Money) -> Money:
        """Add ``amount`` to its currency's balance and return the new balance."""
        if not isinstance(amount, Money):
            raise TypeError(f"expected Money, got {type(amount).__name__}")
        total = self._balances.get(amount.currency, 0) + amount.minor_units
        self._balances[amount.currency] = total
        return Money(total, amount.currency)

    def balance(self, currency: str) -> Money:
        """Return the balance for ``currency`` (zero when nothing was posted)."""
        minor_unit_exponent(currency)
        return Money(self._balances.get(currency, 0), currency)

    def currencies(self) -> tuple[str, ...]:
        """Return the currencies that have been posted, sorted by code."""
        return tuple(sorted(self._balances))
