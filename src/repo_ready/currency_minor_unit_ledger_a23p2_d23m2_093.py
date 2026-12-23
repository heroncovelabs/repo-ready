"""Exact integer minor-unit money amounts per ISO-4217 currency."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Iterable, List, Sequence

# ISO-4217 minor-unit exponents for a supported subset.
CURRENCY_EXPONENTS = {
    "AUD": 2, "BHD": 3, "BRL": 2, "CAD": 2, "CHF": 2, "CLP": 0, "CNY": 2,
    "CZK": 2, "DKK": 2, "EUR": 2, "GBP": 2, "HKD": 2, "INR": 2, "ISK": 0,
    "JOD": 3, "JPY": 0, "KRW": 0, "KWD": 3, "MXN": 2, "NOK": 2, "NZD": 2,
    "OMR": 3, "PLN": 2, "SEK": 2, "SGD": 2, "TND": 3, "USD": 2, "VND": 0,
    "ZAR": 2,
}


class MoneyError(ValueError):
    """Raised for invalid money input or cross-currency operations."""


class CurrencyMismatchError(MoneyError):
    """Raised when arithmetic mixes different currencies."""


def currency_exponent(currency: str) -> int:
    """Return the minor-unit exponent for an ISO-4217 code."""
    if not isinstance(currency, str) or currency not in CURRENCY_EXPONENTS:
        raise MoneyError(f"unsupported currency: {currency!r}")
    return CURRENCY_EXPONENTS[currency]


def _check_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise MoneyError(f"{name} must be an int, got {type(value).__name__}")
    return value


@dataclass(frozen=True)
class Money:
    """An amount in integer minor units of one currency."""

    currency: str
    minor: int

    def __post_init__(self) -> None:
        currency_exponent(self.currency)
        _check_int(self.minor, "minor")

    @classmethod
    def from_major(cls, currency: str, amount: "str | int | Decimal") -> "Money":
        """Build from a major-unit amount; fractions finer than the minor unit are rejected.

        Floats are rejected because they are inexact.
        """
        exp = currency_exponent(currency)
        if isinstance(amount, bool) or not isinstance(amount, (str, int, Decimal)):
            raise MoneyError(f"amount must be str, int or Decimal, got {type(amount).__name__}")
        try:
            dec = Decimal(amount)
        except InvalidOperation:
            raise MoneyError(f"invalid amount: {amount!r}") from None
        if not dec.is_finite():
            raise MoneyError(f"amount must be finite: {amount!r}")
        scaled = dec.scaleb(exp)
        if scaled != scaled.to_integral_value():
            raise MoneyError(f"amount {amount!r} has more precision than {currency} allows")
        return cls(currency, int(scaled))

    def to_major(self) -> Decimal:
        exp = CURRENCY_EXPONENTS[self.currency]
        return Decimal(self.minor).scaleb(-exp)

    def _same(self, other: object) -> "Money":
        if not isinstance(other, Money):
            raise MoneyError(f"expected Money, got {type(other).__name__}")
        if other.currency != self.currency:
            raise CurrencyMismatchError(f"cannot combine {self.currency} with {other.currency}")
        return other

    def __add__(self, other: "Money") -> "Money":
        return Money(self.currency, self.minor + self._same(other).minor)

    def __sub__(self, other: "Money") -> "Money":
        return Money(self.currency, self.minor - self._same(other).minor)

    def __neg__(self) -> "Money":
        return Money(self.currency, -self.minor)

    def __mul__(self, factor: int) -> "Money":
        return Money(self.currency, self.minor * _check_int(factor, "factor"))

    __rmul__ = __mul__

    def __lt__(self, other: "Money") -> bool:
        return self.minor < self._same(other).minor

    def __le__(self, other: "Money") -> bool:
        return self.minor <= self._same(other).minor

    def __gt__(self, other: "Money") -> bool:
        return self.minor > self._same(other).minor

    def __ge__(self, other: "Money") -> bool:
        return self.minor >= self._same(other).minor

    def allocate(self, weights: Sequence[int]) -> List["Money"]:
        """Split proportionally to non-negative int weights; remainder goes to earliest parts."""
        ws = [_check_int(w, "weight") for w in weights]
        if not ws:
            raise MoneyError("weights must not be empty")
        if any(w < 0 for w in ws):
            raise MoneyError("weights must be non-negative")
        total = sum(ws)
        if total == 0:
            raise MoneyError("weights must sum to a positive value")
        sign = -1 if self.minor < 0 else 1
        amount = abs(self.minor)
        shares = [amount * w // total for w in ws]
        rem = amount - sum(shares)
        for i, w in enumerate(ws):
            if rem == 0:
                break
            if w > 0:
                shares[i] += 1
                rem -= 1
        return [Money(self.currency, sign * s) for s in shares]

    def format(self) -> str:
        """Deterministic text such as ``USD 12.34``."""
        exp = CURRENCY_EXPONENTS[self.currency]
        sign = "-" if self.minor < 0 else ""
        digits = abs(self.minor)
        if exp == 0:
            return f"{self.currency} {sign}{digits}"
        whole, frac = divmod(digits, 10**exp)
        return f"{self.currency} {sign}{whole}.{frac:0{exp}d}"


def total(currency: str, items: Iterable[Money]) -> Money:
    """Sum items of a single currency; empty input yields zero."""
    result = Money(currency, 0)
    for item in items:
        result = result + item
    return result
