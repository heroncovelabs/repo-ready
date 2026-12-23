"""Exact monetary amounts in integer minor units per ISO-4217 currency.

Amounts are stored as integers of the currency's minor unit (cents for USD,
yen for JPY, fils for KWD), so no floating-point rounding ever occurs.
Arithmetic and comparisons between different currencies are rejected.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterable, Sequence

# ISO-4217 minor unit exponents for a representative set of currencies.
MINOR_UNIT_EXPONENTS: dict[str, int] = {
    "AUD": 2,
    "BHD": 3,
    "BRL": 2,
    "CAD": 2,
    "CHF": 2,
    "CLF": 4,
    "CLP": 0,
    "CNY": 2,
    "EUR": 2,
    "GBP": 2,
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
    "SEK": 2,
    "TND": 3,
    "USD": 2,
    "UYW": 4,
    "VND": 0,
}

_CODE_RE = re.compile(r"[A-Z]{3}")
_AMOUNT_RE = re.compile(r"(?P<sign>[+-]?)(?P<whole>\d+)(?:\.(?P<frac>\d+))?")


class CurrencyMismatchError(ValueError):
    """Raised when an operation mixes amounts of different currencies."""


def minor_unit_exponent(currency: str) -> int:
    """Return the number of decimal minor-unit digits for ``currency``."""
    if not isinstance(currency, str):
        raise TypeError(f"currency must be a str, got {type(currency).__name__}")
    if not _CODE_RE.fullmatch(currency):
        raise ValueError(f"currency must be a three-letter uppercase code: {currency!r}")
    try:
        return MINOR_UNIT_EXPONENTS[currency]
    except KeyError:
        raise ValueError(f"unknown ISO-4217 currency: {currency!r}") from None


def _require_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    return value


@dataclass(frozen=True)
class Money:
    """An exact amount expressed in integer minor units of one currency."""

    currency: str
    minor: int

    def __post_init__(self) -> None:
        minor_unit_exponent(self.currency)
        _require_int(self.minor, "minor")

    def _check_same(self, other: object) -> Money:
        if not isinstance(other, Money):
            raise TypeError(f"expected Money, got {type(other).__name__}")
        if other.currency != self.currency:
            raise CurrencyMismatchError(
                f"cannot combine {self.currency} with {other.currency}"
            )
        return other

    def __add__(self, other: Money) -> Money:
        return Money(self.currency, self.minor + self._check_same(other).minor)

    def __sub__(self, other: Money) -> Money:
        return Money(self.currency, self.minor - self._check_same(other).minor)

    def __neg__(self) -> Money:
        return Money(self.currency, -self.minor)

    def __mul__(self, factor: int) -> Money:
        return Money(self.currency, self.minor * _require_int(factor, "factor"))

    __rmul__ = __mul__

    def __lt__(self, other: Money) -> bool:
        return self.minor < self._check_same(other).minor

    def __le__(self, other: Money) -> bool:
        return self.minor <= self._check_same(other).minor

    def __gt__(self, other: Money) -> bool:
        return self.minor > self._check_same(other).minor

    def __ge__(self, other: Money) -> bool:
        return self.minor >= self._check_same(other).minor

    def __str__(self) -> str:
        return format_money(self)


def zero(currency: str) -> Money:
    """Return a zero amount in ``currency``."""
    return Money(currency, 0)


def parse_money(amount: str, currency: str) -> Money:
    """Parse a decimal string such as ``"-12.50"`` into exact minor units.

    Fractional digits beyond the currency's exponent are rejected unless they
    are trailing zeros; no rounding is ever performed.
    """
    if not isinstance(amount, str):
        raise TypeError(f"amount must be a str, got {type(amount).__name__}")
    exponent = minor_unit_exponent(currency)
    match = _AMOUNT_RE.fullmatch(amount.strip())
    if match is None:
        raise ValueError(f"invalid decimal amount: {amount!r}")
    frac = (match.group("frac") or "").rstrip("0")
    if len(frac) > exponent:
        raise ValueError(
            f"{amount!r} has more than {exponent} fractional digits for {currency}"
        )
    minor = int(match.group("whole") + frac.ljust(exponent, "0"))
    if match.group("sign") == "-":
        minor = -minor
    return Money(currency, minor)


def format_money(money: Money) -> str:
    """Render ``money`` as ``"<CODE> <decimal>"``, e.g. ``"USD -12.50"``."""
    if not isinstance(money, Money):
        raise TypeError(f"expected Money, got {type(money).__name__}")
    exponent = minor_unit_exponent(money.currency)
    sign = "-" if money.minor < 0 else ""
    digits = str(abs(money.minor))
    if exponent == 0:
        return f"{money.currency} {sign}{digits}"
    digits = digits.rjust(exponent + 1, "0")
    return f"{money.currency} {sign}{digits[:-exponent]}.{digits[-exponent:]}"


def sum_money(amounts: Iterable[Money], currency: str) -> Money:
    """Sum ``amounts``, all of which must be in ``currency``."""
    total = zero(currency)
    for amount in amounts:
        total = total + amount
    return total


def allocate(money: Money, ratios: Sequence[int]) -> list[Money]:
    """Split ``money`` by integer ``ratios`` without losing a single minor unit.

    Remainders are distributed one unit at a time to the shares with the
    largest fractional remainder, ties going to the earliest share, so the
    result is deterministic and always sums back to ``money``.
    """
    if not isinstance(money, Money):
        raise TypeError(f"expected Money, got {type(money).__name__}")
    if not ratios:
        raise ValueError("ratios must not be empty")
    for ratio in ratios:
        if _require_int(ratio, "ratio") < 0:
            raise ValueError("ratios must be non-negative")
    total_ratio = sum(ratios)
    if total_ratio == 0:
        raise ValueError("ratios must not all be zero")

    sign = -1 if money.minor < 0 else 1
    magnitude = abs(money.minor)
    shares = [magnitude * ratio // total_ratio for ratio in ratios]
    remainders = [magnitude * ratio % total_ratio for ratio in ratios]
    leftover = magnitude - sum(shares)
    order = sorted(range(len(ratios)), key=lambda i: (-remainders[i], i))
    for index in order[:leftover]:
        shares[index] += 1
    return [Money(money.currency, sign * share) for share in shares]


def _require_account(account: object) -> None:
    if not isinstance(account, str) or not account.strip():
        raise ValueError("account must be a non-empty string")


@dataclass(frozen=True)
class LedgerEntry:
    """A single posting to an account."""

    account: str
    amount: Money
    memo: str = ""


@dataclass
class Ledger:
    """An append-only ledger keeping per-account, per-currency balances."""

    entries: list[LedgerEntry] = field(default_factory=list)

    def post(self, account: str, amount: Money, memo: str = "") -> LedgerEntry:
        """Append a posting and return the recorded entry."""
        _require_account(account)
        if not isinstance(amount, Money):
            raise TypeError(f"amount must be Money, got {type(amount).__name__}")
        if not isinstance(memo, str):
            raise TypeError(f"memo must be a str, got {type(memo).__name__}")
        entry = LedgerEntry(account, amount, memo)
        self.entries.append(entry)
        return entry

    def balance(self, account: str, currency: str) -> Money:
        """Return the balance of ``account`` in ``currency`` (zero if unused)."""
        _require_account(account)
        return sum_money(
            (
                entry.amount
                for entry in self.entries
                if entry.account == account and entry.amount.currency == currency
            ),
            currency,
        )

    def balances(self) -> dict[str, dict[str, Money]]:
        """Return all balances keyed by account then currency, sorted."""
        totals: dict[tuple[str, str], int] = {}
        for entry in self.entries:
            key = (entry.account, entry.amount.currency)
            totals[key] = totals.get(key, 0) + entry.amount.minor
        result: dict[str, dict[str, Money]] = {}
        for account, currency in sorted(totals):
            result.setdefault(account, {})[currency] = Money(
                currency, totals[(account, currency)]
            )
        return result

    def transfer(
        self, source: str, destination: str, amount: Money, memo: str = ""
    ) -> tuple[LedgerEntry, LedgerEntry]:
        """Post a balanced debit/credit pair moving ``amount`` between accounts."""
        _require_account(source)
        _require_account(destination)
        if not isinstance(amount, Money):
            raise TypeError(f"amount must be Money, got {type(amount).__name__}")
        if amount.minor <= 0:
            raise ValueError("transfer amount must be positive")
        if source == destination:
            raise ValueError("source and destination must differ")
        debit = self.post(source, -amount, memo)
        credit = self.post(destination, amount, memo)
        return debit, credit
