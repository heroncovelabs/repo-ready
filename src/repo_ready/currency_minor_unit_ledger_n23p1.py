"""Exact monetary amounts in integer ISO-4217 minor units.

A :class:`Money` value stores an amount as an integer count of the
currency's minor unit (cents for ``USD``, yen for ``JPY``, fils for ``KWD``)
so arithmetic never suffers binary floating-point rounding.  Operations that
combine two amounts (addition, subtraction, comparison) require both to share
a currency and raise :class:`CurrencyMismatchError` otherwise; there is no
implicit conversion.

:class:`Ledger` records postings against named accounts and reports
per-account, per-currency balances in a deterministic (sorted) order.

Invalid input raises ``TypeError`` for wrong types and ``ValueError`` for
well-typed but unacceptable values (unknown currency codes, excess decimal
places, malformed amount strings).
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from types import MappingProxyType

CURRENCY_EXPONENTS: Mapping[str, int] = MappingProxyType(
    {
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
        "HKD": 2,
        "INR": 2,
        "IQD": 3,
        "ISK": 0,
        "JOD": 3,
        "JPY": 0,
        "KRW": 0,
        "KWD": 3,
        "LYD": 3,
        "MXN": 2,
        "NOK": 2,
        "NZD": 2,
        "OMR": 3,
        "PLN": 2,
        "SEK": 2,
        "SGD": 2,
        "TND": 3,
        "USD": 2,
        "UYW": 4,
        "VND": 0,
        "ZAR": 2,
    }
)
"""Minor-unit exponent (decimal places) for each supported ISO-4217 code."""

_AMOUNT_RE = re.compile(r"^([+-]?)(\d+)(?:\.(\d+))?$")


class CurrencyMismatchError(ValueError):
    """Raised when an operation combines amounts in different currencies."""


def minor_unit_exponent(currency: str) -> int:
    """Return the number of minor-unit decimal places for ``currency``.

    Raises ``TypeError`` if ``currency`` is not a string and ``ValueError`` if
    it is not a supported upper-case ISO-4217 code.
    """
    if not isinstance(currency, str):
        raise TypeError("currency must be a str")
    try:
        return CURRENCY_EXPONENTS[currency]
    except KeyError:
        raise ValueError(f"unsupported currency code: {currency!r}") from None


@dataclass(frozen=True)
class Money:
    """An exact amount of ``minor`` minor units of ``currency``."""

    minor: int
    currency: str

    def __post_init__(self) -> None:
        if isinstance(self.minor, bool) or not isinstance(self.minor, int):
            raise TypeError("minor must be an int")
        minor_unit_exponent(self.currency)

    @property
    def exponent(self) -> int:
        """Number of decimal places in this amount's currency."""
        return CURRENCY_EXPONENTS[self.currency]

    def _require_same_currency(self, other: object) -> Money:
        if not isinstance(other, Money):
            raise TypeError("operand must be Money")
        if other.currency != self.currency:
            raise CurrencyMismatchError(
                f"cannot combine {self.currency} with {other.currency}"
            )
        return other

    def __add__(self, other: object) -> Money:
        if not isinstance(other, Money):
            return NotImplemented
        other = self._require_same_currency(other)
        return Money(self.minor + other.minor, self.currency)

    def __sub__(self, other: object) -> Money:
        if not isinstance(other, Money):
            return NotImplemented
        other = self._require_same_currency(other)
        return Money(self.minor - other.minor, self.currency)

    def __neg__(self) -> Money:
        return Money(-self.minor, self.currency)

    def __mul__(self, factor: object) -> Money:
        if isinstance(factor, bool) or not isinstance(factor, int):
            return NotImplemented
        return Money(self.minor * factor, self.currency)

    __rmul__ = __mul__

    def __lt__(self, other: object) -> bool:
        return self.minor < self._require_same_currency(other).minor

    def __le__(self, other: object) -> bool:
        return self.minor <= self._require_same_currency(other).minor

    def __gt__(self, other: object) -> bool:
        return self.minor > self._require_same_currency(other).minor

    def __ge__(self, other: object) -> bool:
        return self.minor >= self._require_same_currency(other).minor

    def __str__(self) -> str:
        return format_money(self)


def zero(currency: str) -> Money:
    """Return a zero amount in ``currency``."""
    return Money(0, currency)


def parse_money(text: str, currency: str) -> Money:
    """Parse a plain decimal string such as ``"-12.34"`` into :class:`Money`.

    The string may carry an optional sign and at most as many fractional
    digits as the currency allows; no rounding is ever performed.  Raises
    ``TypeError`` for non-string input and ``ValueError`` for malformed text
    or excess precision.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a str")
    exponent = minor_unit_exponent(currency)
    match = _AMOUNT_RE.match(text)
    if match is None:
        raise ValueError(f"malformed amount: {text!r}")
    sign, whole, fraction = match.group(1), match.group(2), match.group(3) or ""
    if len(fraction) > exponent:
        raise ValueError(
            f"{currency} allows at most {exponent} decimal places, got {len(fraction)}"
        )
    minor = int(whole + fraction.ljust(exponent, "0"))
    return Money(-minor if sign == "-" else minor, currency)


def format_money(money: Money) -> str:
    """Render ``money`` as ``"<amount> <CODE>"``, e.g. ``"-0.05 USD"``."""
    if not isinstance(money, Money):
        raise TypeError("money must be Money")
    exponent = money.exponent
    sign = "-" if money.minor < 0 else ""
    digits = str(abs(money.minor)).rjust(exponent + 1, "0")
    if exponent:
        amount = f"{digits[:-exponent]}.{digits[-exponent:]}"
    else:
        amount = digits
    return f"{sign}{amount} {money.currency}"


def sum_money(amounts: Iterable[Money], currency: str) -> Money:
    """Sum ``amounts``, all of which must be in ``currency``.

    An empty iterable sums to zero.  Raises :class:`CurrencyMismatchError` if
    any amount is in a different currency.
    """
    total = zero(currency)
    for amount in amounts:
        total = total + total._require_same_currency(amount)
    return total


def _check_account(account: object) -> None:
    if not isinstance(account, str):
        raise TypeError("account must be a str")
    if not account.strip():
        raise ValueError("account must be a non-empty name")


class Ledger:
    """Append-only postings of :class:`Money` against named accounts."""

    def __init__(self) -> None:
        self._entries: list[tuple[str, Money]] = []
        self._balances: dict[tuple[str, str], int] = {}

    def post(self, account: str, amount: Money) -> None:
        """Record ``amount`` (positive or negative) against ``account``."""
        _check_account(account)
        if not isinstance(amount, Money):
            raise TypeError("amount must be Money")
        self._entries.append((account, amount))
        key = (account, amount.currency)
        self._balances[key] = self._balances.get(key, 0) + amount.minor

    def transfer(self, source: str, destination: str, amount: Money) -> None:
        """Move a positive ``amount`` from ``source`` to ``destination``.

        Both postings are validated before either is recorded, so a rejected
        transfer leaves the ledger unchanged.
        """
        _check_account(source)
        _check_account(destination)
        if source == destination:
            raise ValueError("source and destination must differ")
        if not isinstance(amount, Money):
            raise TypeError("amount must be Money")
        if amount.minor <= 0:
            raise ValueError("transfer amount must be positive")
        self.post(source, -amount)
        self.post(destination, amount)

    def balance(self, account: str, currency: str) -> Money:
        """Return the balance of ``account`` in ``currency`` (zero if unused)."""
        _check_account(account)
        minor_unit_exponent(currency)
        return Money(self._balances.get((account, currency), 0), currency)

    def balances(self) -> list[tuple[str, Money]]:
        """Return all ``(account, balance)`` pairs sorted by account then code."""
        return [
            (account, Money(minor, currency))
            for (account, currency), minor in sorted(self._balances.items())
        ]

    def entries(self) -> list[tuple[str, Money]]:
        """Return a copy of all postings in insertion order."""
        return list(self._entries)
