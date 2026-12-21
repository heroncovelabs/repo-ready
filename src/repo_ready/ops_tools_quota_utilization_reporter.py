"""Summarize per-tenant daily and monthly quota usage.

Pure standard library, deterministic and offline: nothing here reads a clock,
the file system, the network or the environment.  It applies equally to a
tenant backed by a public repo or a private repo.

:func:`report_quota_utilization` takes two inputs:

``quotas``
    A mapping of tenant id to ``{"daily": <limit>, "monthly": <limit>}``.
    Both limits are required positive integers.
``usage``
    An iterable of records ``{"tenant": <id>, "date": <day>, "units": <n>}``.
    ``date`` is a ``"YYYY-MM-DD"`` string or a :class:`datetime.date`
    (not a ``datetime``), so the caller decides which time zone defines a day.
    ``units`` is a non-negative integer.  Records for the same tenant and day
    are added together.

Each tenant gets one row per day with usage and one per calendar month with
usage.  A row is breached when usage is strictly greater than the limit, so
using exactly 100% is not a breach.  ``percent_used`` is rounded half up to two
decimals; the breach flag is decided on the exact integers, never on the
rounded percentage.

Invalid input raises :class:`TypeError` (wrong type) or :class:`ValueError`
(wrong value, unknown or missing key, or usage for a tenant with no quota).
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import date, datetime

__all__ = [
    "MAX_VALUE",
    "PERIODS",
    "QuotaRow",
    "QuotaUtilizationReport",
    "render_markdown",
    "report_quota_utilization",
]

#: Quota periods, in the order rows are reported for each tenant.
PERIODS = ("daily", "monthly")

#: Largest accepted limit or per-record unit count.
MAX_VALUE = 10**15

_RECORD_KEYS = frozenset({"tenant", "date", "units"})
_DATE_RE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")


@dataclass(frozen=True)
class QuotaRow:
    """Usage of one tenant in one day (``YYYY-MM-DD``) or month (``YYYY-MM``)."""

    tenant: str
    period: str
    window: str
    used: int
    limit: int

    @property
    def percent_used(self) -> float:
        """Percentage of the limit used, rounded half up to two decimals."""
        hundredths = (self.used * 20_000 + self.limit) // (2 * self.limit)
        return hundredths / 100

    @property
    def breached(self) -> bool:
        """``True`` when usage is strictly greater than the limit."""
        return self.used > self.limit

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serializable representation."""
        return {
            "tenant": self.tenant,
            "period": self.period,
            "window": self.window,
            "used": self.used,
            "limit": self.limit,
            "percent_used": self.percent_used,
            "breached": self.breached,
        }


@dataclass(frozen=True)
class QuotaUtilizationReport:
    """Outcome of :func:`report_quota_utilization`.

    ``rows`` are sorted by tenant, period (:data:`PERIODS` order) and window.
    ``idle_tenants`` lists, in order, tenants that have a quota but no usage
    records.
    """

    rows: tuple[QuotaRow, ...]
    idle_tenants: tuple[str, ...]

    @property
    def breaches(self) -> tuple[QuotaRow, ...]:
        """Rows over their limit, in report order."""
        return tuple(row for row in self.rows if row.breached)

    @property
    def ok(self) -> bool:
        """``True`` when no row is breached."""
        return not self.breaches

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serializable representation."""
        return {
            "ok": self.ok,
            "breach_count": len(self.breaches),
            "idle_tenants": list(self.idle_tenants),
            "rows": [row.to_dict() for row in self.rows],
        }


def _check_tenant(tenant: object) -> str:
    if not isinstance(tenant, str):
        raise TypeError(f"tenant id must be a string, got {type(tenant).__name__}")
    if not tenant or tenant != tenant.strip() or not tenant.isprintable():
        raise ValueError(f"tenant id must be non-empty and printable with no surrounding spaces: {tenant!r}")
    return tenant


def _check_int(value: object, label: str, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{label} must be an integer, got {type(value).__name__}")
    if not minimum <= value <= MAX_VALUE:
        raise ValueError(f"{label} must be between {minimum} and {MAX_VALUE}")
    return value


def _check_keys(mapping: object, expected: frozenset[str], label: str) -> Mapping[str, object]:
    if not isinstance(mapping, Mapping):
        raise TypeError(f"{label} must be a mapping, got {type(mapping).__name__}")
    if set(mapping) != expected:
        raise ValueError(f"{label} must have exactly the keys {', '.join(sorted(expected))}")
    return mapping


def _check_date(value: object, label: str) -> str:
    """Return ``value`` as a ``YYYY-MM-DD`` string."""
    if isinstance(value, datetime):
        raise TypeError(f"{label} must be a date, not a datetime")
    if isinstance(value, date):
        return value.isoformat()
    if not isinstance(value, str):
        raise TypeError(f"{label} must be a string or date, got {type(value).__name__}")
    if not _DATE_RE.fullmatch(value):
        raise ValueError(f"{label} must be formatted YYYY-MM-DD: {value!r}")
    try:
        date.fromisoformat(value)
    except ValueError as exc:
        raise ValueError(f"{label} is not a real calendar date: {value!r}") from exc
    return value


def _check_quotas(quotas: object) -> dict[str, dict[str, int]]:
    if not isinstance(quotas, Mapping):
        raise TypeError(f"quotas must be a mapping, got {type(quotas).__name__}")
    checked: dict[str, dict[str, int]] = {}
    for tenant, limits in quotas.items():
        name = _check_tenant(tenant)
        entry = _check_keys(limits, frozenset(PERIODS), f"quota for {name!r}")
        checked[name] = {
            period: _check_int(entry[period], f"{period} limit for {name!r}", 1) for period in PERIODS
        }
    return checked


def report_quota_utilization(
    usage: Iterable[Mapping[str, object]],
    quotas: Mapping[str, Mapping[str, int]],
) -> QuotaUtilizationReport:
    """Total ``usage`` per tenant and compare it with ``quotas``.

    See the module docstring for the accepted shapes.  The result does not
    depend on the order of records or quota entries.

    Raises:
        TypeError: When an input or field has the wrong type.
        ValueError: When a field has an invalid value, keys are missing or
            unknown, or a record names a tenant with no quota.
    """
    limits = _check_quotas(quotas)
    if isinstance(usage, (str, bytes, Mapping)) or not isinstance(usage, Iterable):
        raise TypeError("usage must be an iterable of record mappings")

    totals: dict[tuple[str, str, str], int] = {}
    for index, item in enumerate(usage):
        record = _check_keys(item, _RECORD_KEYS, f"usage record {index}")
        tenant = _check_tenant(record["tenant"])
        if tenant not in limits:
            raise ValueError(f"usage record {index} names a tenant with no quota: {tenant!r}")
        day = _check_date(record["date"], f"date in usage record {index}")
        units = _check_int(record["units"], f"units in usage record {index}", 0)
        for period, window in zip(PERIODS, (day, day[:7])):
            key = (tenant, period, window)
            totals[key] = totals.get(key, 0) + units

    # "daily" sorts before "monthly", so plain key order matches PERIODS order.
    rows = tuple(
        QuotaRow(tenant, period, window, used, limits[tenant][period])
        for (tenant, period, window), used in sorted(totals.items())
    )
    active = {row.tenant for row in rows}
    return QuotaUtilizationReport(rows=rows, idle_tenants=tuple(sorted(set(limits) - active)))


def _cell(text: str) -> str:
    return text.replace("\\", "\\\\").replace("|", "\\|")


def render_markdown(report: QuotaUtilizationReport) -> str:
    """Render ``report`` as a Markdown document signed by The Ormas team."""
    lines = ["# Quota utilization", "", f"Breaches: {len(report.breaches)}", ""]
    if report.rows:
        lines += [
            "| Tenant | Period | Window | Used | Limit | Percent used | Breached |",
            "| --- | --- | --- | ---: | ---: | ---: | --- |",
        ]
        lines += [
            f"| {_cell(row.tenant)} | {row.period} | {row.window} | {row.used} | {row.limit} "
            f"| {row.percent_used:.2f}% | {'yes' if row.breached else 'no'} |"
            for row in report.rows
        ]
    else:
        lines.append("No usage recorded.")
    if report.idle_tenants:
        lines += ["", "Tenants with no usage: " + ", ".join(map(_cell, report.idle_tenants))]
    lines += ["", "The Ormas team", ""]
    return "\n".join(lines)
