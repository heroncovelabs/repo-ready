"""Exact monetary amounts held as integer ISO-4217 minor units.

A :class:`Money` value is an integer count of the currency's smallest unit
(for example cents for USD, yen for JPY, fils for KWD) together with its
ISO-4217 alpha code.  Because the amount is an ``int`` there is no binary
floating-point rounding, and because every value carries its currency the
ledger refuses arithmetic or ordering across currencies.

Rules
-----
* Floats, bools and non-finite decimals are rejected.
* Decimal input with more fractional digits than the currency's minor-unit
  exponent is rejected rather than silently rounded.
* ``+``, ``-``, comparisons and :func:`sum_money` require matching currencies
  and raise :class:`CurrencyMismatchError` otherwise.
* Only the Python standard library is used; output is deterministic.

The currency table covers the common ISO-4217 codes with their minor-unit
exponents.  Codes outside the table are rejected with :class:`ValueError`.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation

__all__ = [
    "CurrencyMismatchError",
    "Money",
    "minor_unit_exponent",
    "sum_money",
    "supported_currencies",
]


# ISO-4217 alpha code -> minor-unit exponent (number of decimal places).
_MINOR_UNIT_EXPONENTS: dict[str, int] = {
    # Exponent 0: no minor unit in circulation.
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
    "VND": 0,
    "VUV": 0,
    "XAF": 0,
    "XOF": 0,
    "XPF": 0,
    # Exponent 3: thousandths.
    "BHD": 3,
    "IQD": 3,
    "JOD": 3,
    "KWD": 3,
    "LYD": 3,
    "OMR": 3,
    "TND": 3,
    # Exponent 2: the default for most currencies.
    "AED": 2,
    "AUD": 2,
    "BRL": 2,
    "CAD": 2,
    "CHF": 2,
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
    "MXN": 2,
    "MYR": 2,
    "NOK": 2,
    "NZD": 2,
    "PHP": 2,
    "PLN": 2,
    "SAR": 2,
    "SEK": 2,
    "SGD": 2,
    "THB": 2,
    "TRY": 2,
    "USD": 2,
    "ZAR": 2,
}


class CurrencyMismatchError(ValueError):
    """Raised when two amounts in different currencies are combined or compared."""


def supported_currencies() -> tuple[str, ...]:
    """Return the supported ISO-4217 alpha codes in sorted order."""
    return tuple(sorted(_MINOR_UNIT_EXPONENTS))


def minor_unit_exponent(currency: str) -> int:
    """Return the minor-unit exponent for an ISO-4217 alpha code.

    Raises :class:`TypeError` for non-string input and :class:`ValueError`
    for malformed or unsupported codes.
    """
    if not isinstance(currency, str):
        raise TypeError(f"currency must be a str, got {type(currency).__name__}")
    if len(currency) != 3 or not currency.isascii() or not currency.isalpha() or not currency.isupper():
        raise ValueError(f"currency must be a three-letter uppercase ISO-4217 code: {currency!r}")
    try:
        return _MINOR_UNIT_EXPONENTS[currency]
    except KeyError:
        raise ValueError(f"unsupported currency code: {currency!r}") from None


def _check_minor(amount_minor: object) -> int:
    if isinstance(amount_minor, bool) or not isinstance(amount_minor, int):
        raise TypeError(f"amount_minor must be an int, got {type(amount_minor).__name__}")
    return amount_minor


def _to_decimal(amount: object) -> Decimal:
    if isinstance(amount, bool) or not isinstance(amount, (Decimal, int, str)):
        raise TypeError(f"amount must be a Decimal, int or str, got {type(amount).__name__}")
    try:
        number = Decimal(amount)
    except InvalidOperation:
        raise ValueError(f"amount is not a valid decimal: {amount!r}") from None
    if not number.is_finite():
        raise ValueError("amount must be finite")
    return number


@dataclass(frozen=True, order=False)
class Money:
    """An exact amount of one currency, stored as integer minor units."""

    amount_minor: int
    currency: str

    def __post_init__(self) -> None:
        _check_minor(self.amount_minor)
        minor_unit_exponent(self.currency)

    @classmethod
    def from_minor(cls, amount_minor: int, currency: str) -> Money:
        """Build a value directly from its integer minor-unit count."""
        return cls(amount_minor, currency)

    @classmethod
    def from_decimal(cls, amount: Decimal | int | str, currency: str) -> Money:
        """Build a value from a major-unit amount such as ``"12.34"`` for USD.

        Integers are whole major units.  Strings and Decimals must not carry
        more fractional digits than the currency allows.
        """
        exponent = minor_unit_exponent(currency)
        number = _to_decimal(amount)
        scaled = number.scaleb(exponent)
        if scaled != scaled.to_integral_value():
            raise ValueError(
                f"amount {amount!r} has more than {exponent} decimal places for {currency}"
            )
        return cls(int(scaled), currency)

    @property
    def exponent(self) -> int:
        """Minor-unit exponent of this value's currency."""
        return minor_unit_exponent(self.currency)

    def to_decimal(self) -> Decimal:
        """Return the major-unit amount as an exact, correctly scaled Decimal."""
        return Decimal(self.amount_minor).scaleb(-self.exponent)

    def format(self) -> str:
        """Render as a fixed-point string with the currency code, e.g. ``"12.30 USD"``."""
        exponent = self.exponent
        sign = "-" if self.amount_minor < 0 else ""
        digits = str(abs(self.amount_minor)).rjust(exponent + 1, "0")
        if exponent:
            body = f"{digits[:-exponent]}.{digits[-exponent:]}"
        else:
            body = digits
        return f"{sign}{body} {self.currency}"

    def _require_same_currency(self, other: Money) -> None:
        if not isinstance(other, Money):
            raise TypeError(f"expected Money, got {type(other).__name__}")
        if other.currency != self.currency:
            raise CurrencyMismatchError(
                f"cannot combine {self.currency} with {other.currency}"
            )

    def __add__(self, other: Money) -> Money:
        self._require_same_currency(other)
        return Money(self.amount_minor + other.amount_minor, self.currency)

    def __sub__(self, other: Money) -> Money:
        self._require_same_currency(other)
        return Money(self.amount_minor - other.amount_minor, self.currency)

    def __neg__(self) -> Money:
        return Money(-self.amount_minor, self.currency)

    def __mul__(self, factor: int) -> Money:
        if isinstance(factor, bool) or not isinstance(factor, int):
            raise TypeError(f"Money can only be multiplied by an int, got {type(factor).__name__}")
        return Money(self.amount_minor * factor, self.currency)

    __rmul__ = __mul__

    def _compare_key(self, other: Money) -> int:
        self._require_same_currency(other)
        return other.amount_minor

    def __lt__(self, other: Money) -> bool:
        return self.amount_minor < self._compare_key(other)

    def __le__(self, other: Money) -> bool:
        return self.amount_minor <= self._compare_key(other)

    def __gt__(self, other: Money) -> bool:
        return self.amount_minor > self._compare_key(other)

    def __ge__(self, other: Money) -> bool:
        return self.amount_minor >= self._compare_key(other)


def sum_money(values: Iterable[Money], currency: str) -> Money:
    """Sum values that must all be in ``currency``; an empty input yields zero."""
    minor_unit_exponent(currency)
    total = Money(0, currency)
    for value in values:
        total = total + value
    return total
