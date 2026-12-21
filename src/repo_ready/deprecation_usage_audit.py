"""Audit deprecated API call sites against a deprecation catalog.

Pure standard library.  :func:`audit_deprecation_usage` takes two lists of
mappings.  Each *usage* record describes one call site:

- ``symbol``: the called API, required;
- ``path``: the file containing the call, optional;
- ``line``: the line number of the call, optional;
- ``count``: how many calls the record stands for, a positive integer,
  default ``1``.

Each *catalog* entry describes one deprecated API:

- ``symbol``: the deprecated API, required and unique within the catalog;
- ``replacement``: the API to migrate to, optional;
- ``removal_date`` (or ``removal``): ISO date on which the API is removed,
  optional.

Usages of symbols missing from the catalog are not deprecated and are
ignored.  Usages of catalogued symbols are grouped per symbol into
:class:`DeprecatedSymbolUsage` offenders, ranked by:

1. call count, highest first;
2. days remaining until removal against ``as_of``, fewest first, with
   offenders lacking a removal date last;
3. replacement availability, offenders with a replacement first since they
   can be migrated right away;
4. symbol name, so the output is deterministic.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import date

__all__ = [
    "DeprecatedSymbolUsage",
    "DeprecationUsageAudit",
    "audit_deprecation_usage",
]


@dataclass(frozen=True)
class DeprecatedSymbolUsage:
    """All call sites of one deprecated symbol; dates are ISO strings."""

    symbol: str
    replacement: str | None
    removal_date: str | None
    days_remaining: int | None
    call_count: int
    locations: tuple[str, ...]

    @property
    def has_replacement(self) -> bool:
        return self.replacement is not None

    @property
    def overdue(self) -> bool:
        """Whether the removal date is today or already passed."""
        return self.days_remaining is not None and self.days_remaining <= 0


@dataclass(frozen=True)
class DeprecationUsageAudit:
    """Ranked offenders plus catalogued symbols that are no longer called."""

    as_of: str
    offenders: tuple[DeprecatedSymbolUsage, ...]
    unused_symbols: tuple[str, ...]

    @property
    def total_calls(self) -> int:
        return sum(offender.call_count for offender in self.offenders)

    @property
    def clean(self) -> bool:
        return not self.offenders


@dataclass(frozen=True)
class _CatalogEntry:
    replacement: str | None
    removal: date | None


def _parse_date(value: object, field: str) -> date | None:
    if value is None or value == "":
        return None
    if isinstance(value, date):
        return value
    if not isinstance(value, str):
        raise ValueError(f"{field} must be an ISO date string, got {value!r}")
    try:
        return date.fromisoformat(value)
    except ValueError:
        raise ValueError(f"{field} is not a valid ISO date: {value!r}") from None


def _symbol(record: Mapping[str, object], kind: str) -> str:
    symbol = record.get("symbol")
    if not isinstance(symbol, str) or not symbol.strip():
        raise ValueError(f"{kind} has no symbol: {dict(record)!r}")
    return symbol.strip()


def _load_catalog(catalog: Iterable[Mapping[str, object]]) -> dict[str, _CatalogEntry]:
    entries: dict[str, _CatalogEntry] = {}
    for item in catalog:
        symbol = _symbol(item, "catalog entry")
        if symbol in entries:
            raise ValueError(f"duplicate catalog symbol: {symbol!r}")
        replacement = item.get("replacement")
        if replacement is not None and not isinstance(replacement, str):
            raise ValueError(f"{symbol} replacement must be a string, got {replacement!r}")
        removal = item.get("removal_date") or item.get("removal")
        entries[symbol] = _CatalogEntry(
            replacement=(replacement or "").strip() or None,
            removal=_parse_date(removal, f"{symbol} removal date"),
        )
    return entries


def _count(record: Mapping[str, object], symbol: str) -> int:
    count = record.get("count", 1)
    if isinstance(count, bool) or not isinstance(count, int) or count < 1:
        raise ValueError(f"{symbol} usage count must be a positive integer, got {count!r}")
    return count


def _location(record: Mapping[str, object]) -> str | None:
    path = str(record.get("path") or "").strip()
    if not path:
        return None
    line = record.get("line")
    return f"{path}:{line}" if line is not None else path


def audit_deprecation_usage(
    usages: Iterable[Mapping[str, object]],
    catalog: Iterable[Mapping[str, object]],
    *,
    as_of: str | date,
) -> DeprecationUsageAudit:
    """Group ``usages`` of catalogued symbols into ranked offenders.

    Raises :class:`ValueError` when ``as_of`` or a removal date is not a
    valid ISO date, a record has no symbol, a catalog symbol is repeated or a
    usage count is not a positive integer.
    """
    today = _parse_date(as_of, "as_of")
    if today is None:
        raise ValueError("as_of is required")
    entries = _load_catalog(catalog)

    counts: dict[str, int] = {}
    locations: dict[str, set[str]] = {}
    for record in usages:
        symbol = _symbol(record, "usage")
        if symbol not in entries:
            continue
        counts[symbol] = counts.get(symbol, 0) + _count(record, symbol)
        location = _location(record)
        locations.setdefault(symbol, set())
        if location is not None:
            locations[symbol].add(location)

    offenders = []
    for symbol, call_count in counts.items():
        entry = entries[symbol]
        offenders.append(
            DeprecatedSymbolUsage(
                symbol=symbol,
                replacement=entry.replacement,
                removal_date=entry.removal.isoformat() if entry.removal else None,
                days_remaining=(entry.removal - today).days if entry.removal else None,
                call_count=call_count,
                locations=tuple(sorted(locations[symbol])),
            )
        )
    offenders.sort(
        key=lambda o: (
            -o.call_count,
            o.days_remaining is None,
            o.days_remaining or 0,
            not o.has_replacement,
            o.symbol,
        )
    )
    return DeprecationUsageAudit(
        as_of=today.isoformat(),
        offenders=tuple(offenders),
        unused_symbols=tuple(sorted(set(entries) - set(counts))),
    )
