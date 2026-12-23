"""Exact monetary amounts held as integer ISO-4217 minor units.

A :class:`Money` value stores an integer count of minor units (cents, pence,
fils, ...) together with its ISO-4217 alphabetic currency code.  The number of
minor-unit digits comes from :data:`MINOR_UNITS` (for example 2 for ``USD``,
0 for ``JPY`` and 3 for ``KWD``), so amounts never pass through floats.

Arithmetic is only defined between values of the same currency: adding,
subtracting or ordering two different currencies raises
:class:`CurrencyMismatchError`.  Parsing a major-unit amount never rounds; an
amount with more fractional digits than the currency allows is rejected.

Pure standard library.
"""

from __future__ import annotations

import operator
import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from decimal import Decimal

__all__ = [
    "MINOR_UNITS",
    "CurrencyMismatchError",
    "Money",
    "MoneyError",
    "minor_unit_exponent",
    "total",
]

#: ISO-4217 alphabetic code -> number of minor-unit digits.
MINOR_UNITS: dict[str, int] = {
    "AED": 2,
    "AUD": 2,
    "BHD": 3,
    "BIF": 0,
    "BRL": 2,
    "CAD": 2,
    "CHF": 2,
    "CLP": 0,
    "CNY": 2,
    "CZK": 2,
    "DKK": 2,
    "EUR": 2,
    "GBP": 2,
    "HKD": 2,
    "HUF": 2,
    "IDR": 2,
    "ILS": 2,
    "INR": 2,
    "ISK": 0,
    "JOD": 3,
    "JPY": 0,
    "KMF": 0,
    "KRW": 0,
    "KWD": 3,
    "MXN": 2,
    "MYR": 2,
    "NOK": 2,
    "NZD": 2,
    "OMR": 3,
    "PLN": 2,
    "RON": 2,
    "SEK": 2,
    "SGD": 2,
    "THB": 2,
    "TND": 3,
    "TRY": 2,
    "TWD": 2,
    "USD": 2,
    "VND": 0,
    "XAF": 0,
    "XOF": 0,
    "XPF": 0,
    "ZAR": 2,
}

_PLAIN_DECIMAL = re.compile(r"[+-]?(\d+\.?\d*|\.\d+)")


class MoneyError(ValueError):
    """Raised for malformed currency codes, amounts or unsupported precision."""


class CurrencyMismatchError(MoneyError):
    """Raised when arithmetic or ordering mixes two different currencies."""


def minor_unit_exponent(currency: str) -> int:
    """Return the number of minor-unit digits of ``currency``.

    ``currency`` must be an upper-case three-letter ISO-4217 code listed in
    :data:`MINOR_UNITS`; anything else raises :class:`MoneyError`.
    """
    if not (
        isinstance(currency, str)
        and len(currency) == 3
        and all("A" <= char <= "Z" for char in currency)
    ):
        raise MoneyError(f"currency must be a 3-letter upper-case ISO-4217 code, got {currency!r}")
    try:
        return MINOR_UNITS[currency]
    except KeyError:
        raise MoneyError(f"unknown ISO-4217 currency: {currency!r}") from None


def _parse_decimal(text: str) -> Decimal:
    if not _PLAIN_DECIMAL.fullmatch(text):
        raise MoneyError(f"amount must be a plain decimal number, got {text!r}")
    return Decimal(text)


def _decimal_to_minor(value: Decimal, exponent: int) -> int:
    """Convert a major-unit Decimal to minor units exactly, without rounding."""
    if not value.is_finite():
        raise MoneyError(f"amount must be finite, got {value}")
    sign, digits, power = value.as_tuple()
    coefficient = int("".join(str(digit) for digit in digits))
    shift = power + exponent
    if shift >= 0:
        minor = coefficient * 10**shift
    else:
        divisor = 10 ** (-shift)
        if coefficient % divisor:
            raise MoneyError(
                f"{value} has more precision than the {exponent} minor-unit digits allowed"
            )
        minor = coefficient // divisor
    return -minor if sign else minor


@dataclass(frozen=True)
class Money:
    """An amount of ``minor`` integer minor units in ``currency``."""

    minor: int
    currency: str

    def __post_init__(self) -> None:
        if isinstance(self.minor, bool) or not isinstance(self.minor, int):
            raise MoneyError(f"minor units must be an int, got {self.minor!r}")
        minor_unit_exponent(self.currency)

    @classmethod
    def zero(cls, currency: str) -> Money:
        """Return the zero amount in ``currency``."""
        return cls(0, currency)

    @classmethod
    def from_major(cls, amount: Decimal | int | str, currency: str) -> Money:
        """Build an amount from major units (e.g. dollars) without rounding.

        ``amount`` may be an ``int``, a :class:`~decimal.Decimal` or a plain
        decimal string such as ``"-12.5"``.  Floats, booleans, exponent
        notation and amounts with more fractional digits than the currency
        allows raise :class:`MoneyError`.
        """
        exponent = minor_unit_exponent(currency)
        if isinstance(amount, bool):
            raise MoneyError("amount must be an int, Decimal or str, got bool")
        if isinstance(amount, int):
            return cls(amount * 10**exponent, currency)
        if isinstance(amount, str):
            amount = _parse_decimal(amount.strip())
        if isinstance(amount, Decimal):
            return cls(_decimal_to_minor(amount, exponent), currency)
        raise MoneyError(f"amount must be an int, Decimal or str, got {type(amount).__name__}")

    @property
    def exponent(self) -> int:
        """Number of minor-unit digits of this amount's currency."""
        return minor_unit_exponent(self.currency)

    def to_major_string(self) -> str:
        """Return the exact major-unit text, e.g. ``"-0.05"`` or ``"1000"`` for JPY."""
        exponent = self.exponent
        if exponent == 0:
            return str(self.minor)
        sign = "-" if self.minor < 0 else ""
        whole, fraction = divmod(abs(self.minor), 10**exponent)
        return f"{sign}{whole}.{fraction:0{exponent}d}"

    def _require_same_currency(self, other: Money) -> None:
        if self.currency != other.currency:
            raise CurrencyMismatchError(
                f"cannot combine {self.currency} with {other.currency}"
            )

    def __add__(self, other: object) -> Money:
        if not isinstance(other, Money):
            return NotImplemented
        self._require_same_currency(other)
        return Money(self.minor + other.minor, self.currency)

    def __sub__(self, other: object) -> Money:
        if not isinstance(other, Money):
            return NotImplemented
        self._require_same_currency(other)
        return Money(self.minor - other.minor, self.currency)

    def __neg__(self) -> Money:
        return Money(-self.minor, self.currency)

    def __mul__(self, factor: object) -> Money:
        if isinstance(factor, bool) or not isinstance(factor, int):
            return NotImplemented
        return Money(self.minor * factor, self.currency)

    __rmul__ = __mul__

    def _compare(self, other: object, op: Callable[[int, int], bool]) -> bool:
        if not isinstance(other, Money):
            return NotImplemented
        self._require_same_currency(other)
        return op(self.minor, other.minor)

    def __lt__(self, other: object) -> bool:
        return self._compare(other, operator.lt)

    def __le__(self, other: object) -> bool:
        return self._compare(other, operator.le)

    def __gt__(self, other: object) -> bool:
        return self._compare(other, operator.gt)

    def __ge__(self, other: object) -> bool:
        return self._compare(other, operator.ge)


def total(amounts: Iterable[Money], currency: str) -> Money:
    """Sum ``amounts``, all of which must be in ``currency``.

    An empty iterable gives the zero amount in ``currency``.  Items that are
    not :class:`Money` raise :class:`MoneyError`; items in another currency
    raise :class:`CurrencyMismatchError`.
    """
    result = Money.zero(currency)
    for amount in amounts:
        if not isinstance(amount, Money):
            raise MoneyError(f"total() items must be Money, got {type(amount).__name__}")
        result = result + amount
    return result
