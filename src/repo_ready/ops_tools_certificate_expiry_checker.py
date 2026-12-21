"""Parse certificate validity dates and flag upcoming renewals.

Pure standard library and fully deterministic: the reference time ``now`` is
always passed in, never read from the clock.  The checker works the same for
certificates tracked in a public repo or a private repo inventory.

:func:`parse_validity_date` accepts the date shapes that certificate tooling
commonly prints, always returning a timezone-aware UTC :class:`datetime`:

- OpenSSL text, optionally prefixed: ``notAfter=Jan  5 12:00:00 2027 GMT``;
- ISO 8601: ``2027-01-05``, ``2027-01-05T12:00:00Z``, ``2027-01-05 12:00+02:00``
  (a missing offset or a date without a time means UTC midnight / UTC);
- ASN.1 ``UTCTime`` (``270105120000Z``, years ``50``-``99`` map to the 1900s
  per RFC 5280) and ``GeneralizedTime`` (``20270105120000Z``).

:func:`check_certificate` classifies one certificate against renewal horizons
(default :data:`DEFAULT_HORIZONS`, 30, 14 and 7 days).  ``horizon`` is the
tightest horizon the remaining validity falls within (``None`` once expired
or beyond every horizon), and ``status`` is:

- ``expired``: ``not_after`` is at or before ``now``;
- ``not_yet_valid``: ``not_before`` is after ``now``;
- ``renew``: expiry falls within one of the horizons;
- ``ok``: expiry is beyond the widest horizon.

:func:`check_certificates` checks a batch and returns a JSON-serializable dict
ordered by expiry, and :func:`render_markdown` formats it for external text.
Invalid input (bad types, unparseable dates, ``not_before`` after
``not_after``, duplicate names, bad horizons, naive ``now``) raises
:class:`ValueError` or :class:`TypeError`.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone

__all__ = [
    "DEFAULT_HORIZONS",
    "CertificateStatus",
    "check_certificate",
    "check_certificates",
    "parse_validity_date",
    "render_markdown",
]

#: Renewal horizons in days, widest first.
DEFAULT_HORIZONS: tuple[int, ...] = (30, 14, 7)

SIGNATURE = "The Ormas team"

_MONTHS = {
    name: index
    for index, name in enumerate(
        ("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"),
        start=1,
    )
}
_OPENSSL_RE = re.compile(
    r"^(?P<mon>[A-Za-z]{3})\s+(?P<day>\d{1,2})\s+"
    r"(?P<hh>\d{2}):(?P<mm>\d{2}):(?P<ss>\d{2})(?:\.\d+)?\s+(?P<year>\d{4})"
    r"(?:\s+(?:GMT|UTC|Z))?$",
    re.IGNORECASE,
)
_ASN1_RE = re.compile(r"^(?P<year>\d{2}|\d{4})(?P<rest>\d{10})Z$", re.IGNORECASE)
_PREFIX_RE = re.compile(r"^(?:notBefore|notAfter)\s*=\s*", re.IGNORECASE)


@dataclass(frozen=True)
class CertificateStatus:
    """Renewal classification of a single certificate."""

    name: str
    not_before: datetime | None
    not_after: datetime
    days_remaining: int
    horizon: int | None
    status: str

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "not_before": _iso(self.not_before) if self.not_before else None,
            "not_after": _iso(self.not_after),
            "days_remaining": self.days_remaining,
            "horizon": self.horizon,
            "status": self.status,
        }


def _iso(value: datetime) -> str:
    return value.strftime("%Y-%m-%dT%H:%M:%SZ")


def _build(year: int, month: int, day: int, hh: int, mm: int, ss: int, raw: str) -> datetime:
    try:
        return datetime(year, month, day, hh, mm, ss, tzinfo=timezone.utc)
    except ValueError as exc:
        raise ValueError(f"invalid validity date {raw!r}: {exc}") from None


def parse_validity_date(value: str | datetime | date) -> datetime:
    """Parse a certificate validity date into an aware UTC datetime."""
    if isinstance(value, datetime):
        if value.tzinfo is None:
            return value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc)
    if isinstance(value, date):
        return datetime(value.year, value.month, value.day, tzinfo=timezone.utc)
    if not isinstance(value, str):
        raise TypeError(f"validity date must be a string or datetime, got {type(value).__name__}")

    text = _PREFIX_RE.sub("", value.strip()).strip()
    if not text:
        raise ValueError("validity date is empty")

    match = _OPENSSL_RE.match(text)
    if match:
        month = _MONTHS.get(match["mon"].lower())
        if month is None:
            raise ValueError(f"invalid validity date {value!r}: unknown month {match['mon']!r}")
        return _build(
            int(match["year"]), month, int(match["day"]),
            int(match["hh"]), int(match["mm"]), int(match["ss"]), value,
        )

    match = _ASN1_RE.match(text)
    if match:
        year = int(match["year"])
        if len(match["year"]) == 2:
            year += 1900 if year >= 50 else 2000
        rest = match["rest"]
        return _build(
            year, int(rest[0:2]), int(rest[2:4]),
            int(rest[4:6]), int(rest[6:8]), int(rest[8:10]), value,
        )

    if re.match(r"^\d{4}-\d{2}-\d{2}", text):
        try:
            parsed = datetime.fromisoformat(text)
        except ValueError as exc:
            raise ValueError(f"invalid validity date {value!r}: {exc}") from None
        return parse_validity_date(parsed)

    raise ValueError(f"unrecognized validity date format: {value!r}")


def _validate_horizons(horizons: Iterable[int]) -> tuple[int, ...]:
    values = tuple(horizons)
    if not values:
        raise ValueError("at least one renewal horizon is required")
    for horizon in values:
        if isinstance(horizon, bool) or not isinstance(horizon, int):
            raise TypeError(f"renewal horizon must be an int, got {horizon!r}")
        if horizon <= 0:
            raise ValueError(f"renewal horizon must be positive, got {horizon}")
    if len(set(values)) != len(values):
        raise ValueError(f"renewal horizons must be unique, got {values}")
    return tuple(sorted(values, reverse=True))


def _validate_now(now: datetime) -> datetime:
    if not isinstance(now, datetime):
        raise TypeError(f"now must be a datetime, got {type(now).__name__}")
    if now.tzinfo is None:
        raise ValueError("now must be timezone-aware")
    return now.astimezone(timezone.utc)


def check_certificate(
    name: str,
    not_after: str | datetime | date,
    *,
    now: datetime,
    not_before: str | datetime | date | None = None,
    horizons: Iterable[int] = DEFAULT_HORIZONS,
) -> CertificateStatus:
    """Classify one certificate's renewal urgency as of ``now``."""
    if not isinstance(name, str) or not name.strip():
        raise ValueError("certificate name must be a non-empty string")
    current = _validate_now(now)
    ordered = _validate_horizons(horizons)
    expires = parse_validity_date(not_after)
    starts = parse_validity_date(not_before) if not_before is not None else None
    if starts is not None and starts > expires:
        raise ValueError(f"certificate {name!r}: not_before is after not_after")

    remaining = expires - current
    days_remaining = remaining // timedelta(days=1)
    expired = remaining <= timedelta(0)
    horizon: int | None = None
    for candidate in ordered:
        if not expired and remaining <= timedelta(days=candidate):
            horizon = candidate

    if expired:
        status = "expired"
    elif starts is not None and starts > current:
        status = "not_yet_valid"
    elif horizon is not None:
        status = "renew"
    else:
        status = "ok"
    return CertificateStatus(name.strip(), starts, expires, days_remaining, horizon, status)


def check_certificates(
    certificates: Iterable[Mapping[str, object]],
    *,
    now: datetime,
    horizons: Iterable[int] = DEFAULT_HORIZONS,
) -> dict[str, object]:
    """Check a batch of ``{"name", "not_after", "not_before"?}`` mappings.

    Results are ordered by expiry, then name.  The summary counts each status
    and, per horizon, how many unexpired certificates fall within it.
    """
    current = _validate_now(now)
    ordered = _validate_horizons(horizons)
    results: list[CertificateStatus] = []
    seen: set[str] = set()
    for index, entry in enumerate(certificates):
        if not isinstance(entry, Mapping):
            raise TypeError(f"certificate #{index} must be a mapping")
        if "name" not in entry or "not_after" not in entry:
            raise ValueError(f"certificate #{index} needs 'name' and 'not_after'")
        result = check_certificate(
            entry["name"],  # type: ignore[arg-type]
            entry["not_after"],  # type: ignore[arg-type]
            now=current,
            not_before=entry.get("not_before"),  # type: ignore[arg-type]
            horizons=ordered,
        )
        if result.name in seen:
            raise ValueError(f"duplicate certificate name {result.name!r}")
        seen.add(result.name)
        results.append(result)

    results.sort(key=lambda item: (item.not_after, item.name))
    statuses = ("expired", "not_yet_valid", "renew", "ok")
    summary: dict[str, object] = {
        "total": len(results),
        **{status: sum(r.status == status for r in results) for status in statuses},
        "within_horizon": {
            str(h): sum(r.horizon is not None and r.horizon <= h for r in results) for h in ordered
        },
    }
    return {
        "now": _iso(current),
        "horizons": list(ordered),
        "certificates": [r.to_dict() for r in results],
        "summary": summary,
    }


def render_markdown(report: Mapping[str, object]) -> str:
    """Render a :func:`check_certificates` report as a signed Markdown table."""
    lines = [
        "## Certificate expiry report",
        "",
        f"Checked at {report['now']} against horizons "
        + ", ".join(f"{h}d" for h in report["horizons"])  # type: ignore[attr-defined]
        + ".",
        "",
    ]
    certificates = report["certificates"]
    if certificates:
        lines += ["| Certificate | Expires | Days left | Horizon | Status |", "| --- | --- | --- | --- | --- |"]
        for cert in certificates:  # type: ignore[attr-defined]
            horizon = f"{cert['horizon']}d" if cert["horizon"] is not None else "-"
            lines.append(
                f"| {cert['name']} | {cert['not_after']} | {cert['days_remaining']} | {horizon} | {cert['status']} |"
            )
    else:
        lines.append("No certificates to check.")
    lines += ["", f"— {SIGNATURE}", ""]
    return "\n".join(lines)
