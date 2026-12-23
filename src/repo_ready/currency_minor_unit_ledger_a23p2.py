"""Exact monetary amounts in integer minor units per ISO-4217 currency.

Amounts are stored as integers of the currency's minor unit (e.g. cents for
USD, no subdivision for JPY, thousandths for KWD). Arithmetic and comparison
between different currencies is rejected with :class:`CurrencyMismatchError`.
No floating point is used anywhere, so every result is exact and deterministic.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

__all__ = [
    "CURRENCY_EXPONENTS",
    "CurrencyMismatchError",
    "Ledger",
    "LedgerEntry",
    "Money",
    "allocate",
    "minor_unit_exponent",
    "parse_money",
]

# ISO-4217 minor unit exponents for commonly used currencies.
CURRENCY_EXPONENTS: Dict[str, int] = {
    "AUD": 2,
    "BHD": 3,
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
    "INR": 2,
    "ISK": 0,
    "JOD": 3,
    "JPY": 0,
    "KRW": 0,
    "KWD": 3,
    "MXN": 2,
    "NOK": 2,
    "NZD": 2,
    "OMR": 3,
    "PLN": 2,
    "SEK": 2,
    "SGD": 2,
    "TND": 3,
    "TRY": 2,
    "USD": 2,
    "VND": 0,
    "ZAR": 2,
}

_CODE_RE = re.compile(r"[A-Z]{3}")
_AMOUNT_RE = re.compile(r"([+-]?)([0-9]+)(?:\.([0-9]+))?")


class CurrencyMismatchError(ValueError):
    """Raised when an operation mixes amounts of different currencies."""


def minor_unit_exponent(currency: str) -> int:
    """Return the ISO-4217 minor unit exponent for ``currency``.

    Raises ``TypeError`` for non-string input and ``ValueError`` for a
    malformed or unsupported currency code.
    """
    if not isinstance(currency, str):
        raise TypeError(f"currency must be a str, got {type(currency).__name__}")
    if not _CODE_RE.fullmatch(currency):
        raise ValueError(f"currency must be three uppercase letters, got {currency!r}")
    try:
        return CURRENCY_EXPONENTS[currency]
    except KeyError:
        raise ValueError(f"unsupported currency: {currency!r}") from None


def _require_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    return value


@dataclass(frozen=True)
class Money:
    """An exact amount of ``minor`` units in ``currency``."""

    minor: int
    currency: str

    def __post_init__(self) -> None:
        _require_int(self.minor, "minor")
        minor_unit_exponent(self.currency)

    @classmethod
    def zero(cls, currency: str) -> Money:
        return cls(0, currency)

    @property
    def exponent(self) -> int:
        return CURRENCY_EXPONENTS[self.currency]

    def _check_same_currency(self, other: object) -> Money:
        if not isinstance(other, Money):
            raise TypeError(f"expected Money, got {type(other).__name__}")
        if other.currency != self.currency:
            raise CurrencyMismatchError(
                f"cannot combine {self.currency} with {other.currency}"
            )
        return other

    def __add__(self, other: Money) -> Money:
        other = self._check_same_currency(other)
        return Money(self.minor + other.minor, self.currency)

    def __sub__(self, other: Money) -> Money:
        other = self._check_same_currency(other)
        return Money(self.minor - other.minor, self.currency)

    def __neg__(self) -> Money:
        return Money(-self.minor, self.currency)

    def __mul__(self, factor: int) -> Money:
        return Money(self.minor * _require_int(factor, "factor"), self.currency)

    __rmul__ = __mul__

    def __lt__(self, other: Money) -> bool:
        return self.minor < self._check_same_currency(other).minor

    def __le__(self, other: Money) -> bool:
        return self.minor <= self._check_same_currency(other).minor

    def __gt__(self, other: Money) -> bool:
        return self.minor > self._check_same_currency(other).minor

    def __ge__(self, other: Money) -> bool:
        return self.minor >= self._check_same_currency(other).minor

    def is_zero(self) -> bool:
        return self.minor == 0

    def to_decimal_string(self) -> str:
        """Render as a plain decimal string, e.g. ``"-12.05"`` for USD."""
        sign = "-" if self.minor < 0 else ""
        digits = str(abs(self.minor))
        if self.exponent == 0:
            return sign + digits
        digits = digits.rjust(self.exponent + 1, "0")
        return f"{sign}{digits[:-self.exponent]}.{digits[-self.exponent:]}"

    def __str__(self) -> str:
        return f"{self.to_decimal_string()} {self.currency}"


def parse_money(text: str, currency: str) -> Money:
    """Parse a decimal string such as ``"12.3"`` into exact minor units.

    Fractional digits beyond the currency's exponent are rejected rather than
    rounded, so no value is ever silently lost.
    """
    if not isinstance(text, str):
        raise TypeError(f"text must be a str, got {type(text).__name__}")
    exponent = minor_unit_exponent(currency)
    match = _AMOUNT_RE.fullmatch(text.strip())
    if match is None:
        raise ValueError(f"invalid amount: {text!r}")
    sign, whole, fraction = match.groups()
    fraction = fraction or ""
    if len(fraction) > exponent:
        raise ValueError(
            f"{text!r} has more than {exponent} fractional digit(s) for {currency}"
        )
    minor = int(whole + fraction.ljust(exponent, "0"))
    return Money(-minor if sign == "-" else minor, currency)


def allocate(amount: Money, ratios: Sequence[int]) -> Tuple[Money, ...]:
    """Split ``amount`` by integer ``ratios`` without losing any minor unit.

    Leftover units from integer division go one each to the earliest shares,
    so the parts always sum exactly to ``amount``.
    """
    if not isinstance(amount, Money):
        raise TypeError(f"amount must be Money, got {type(amount).__name__}")
    if not ratios:
        raise ValueError("ratios must not be empty")
    for ratio in ratios:
        if _require_int(ratio, "ratio") < 0:
            raise ValueError(f"ratios must be non-negative, got {ratio}")
    total = sum(ratios)
    if total == 0:
        raise ValueError("ratios must not all be zero")

    sign = -1 if amount.minor < 0 else 1
    magnitude = abs(amount.minor)
    shares = [magnitude * ratio // total for ratio in ratios]
    remainder = magnitude - sum(shares)
    for index in range(len(shares)):
        if remainder == 0:
            break
        if ratios[index] > 0:
            shares[index] += 1
            remainder -= 1
    return tuple(Money(sign * share, amount.currency) for share in shares)


@dataclass(frozen=True)
class LedgerEntry:
    """A single recorded movement of money with an optional memo."""

    amount: Money
    memo: str = ""


class Ledger:
    """Append-only record of amounts, balanced separately per currency."""

    def __init__(self) -> None:
        self._entries: List[LedgerEntry] = []

    def record(self, amount: Money, memo: str = "") -> LedgerEntry:
        if not isinstance(amount, Money):
            raise TypeError(f"amount must be Money, got {type(amount).__name__}")
        if not isinstance(memo, str):
            raise TypeError(f"memo must be a str, got {type(memo).__name__}")
        entry = LedgerEntry(amount, memo)
        self._entries.append(entry)
        return entry

    @property
    def entries(self) -> Tuple[LedgerEntry, ...]:
        return tuple(self._entries)

    def balance(self, currency: str) -> Money:
        """Return the sum of all entries in ``currency`` (zero if none)."""
        total = Money.zero(currency)
        for entry in self._entries:
            if entry.amount.currency == currency:
                total += entry.amount
        return total

    def balances(self) -> Dict[str, Money]:
        """Return balances for every recorded currency, ordered by code."""
        currencies = sorted({entry.amount.currency for entry in self._entries})
        return {currency: self.balance(currency) for currency in currencies}
