"""Report feature flags that are past their expiry or no longer referenced.

``scanStaleFeatureFlags(flagRecords, sourceFiles, asOf)`` is a pure, offline,
standard-library scan.  ``flagRecords`` is the flag manifest: an iterable of
mappings, each with a required ``name`` and optional ``expires`` (an ISO
``YYYY-MM-DD`` string, a :class:`datetime.date`, or ``None`` for "never") and
``owner`` (a string or ``None``).  ``sourceFiles`` maps repository-relative
paths to source text (``str``, or ``bytes`` decoded as UTF-8 with
replacement).  ``asOf`` is the reference date, as a :class:`datetime.date` or
ISO string; nothing reads the clock.

A flag is *expired* when its expiry date is strictly before ``asOf`` and
*unreferenced* when its name never appears in any source file.  A name
appears when it occurs as a whole token: the characters immediately before
and after it must not be letters, digits, ``_`` or ``-``, so ``new_ui`` does
not match inside ``new_ui_v2`` while ``"new_ui"``, ``FLAGS.new_ui`` and
``flag('new_ui')`` all count.  Matching is case-sensitive.

Every flag that is expired, unreferenced or both becomes one
:class:`StaleFlagFinding`; findings are sorted by flag name, so the output
depends only on the arguments.  The :class:`StaleFlagSummary` counts the flags
scanned, stale, expired and unreferenced.

Errors
------
``TypeError`` for a non-mapping record or ``sourceFiles``, a non-string name,
owner or path, an ``expires``/``asOf`` of the wrong type, a bare string passed
as ``flagRecords`` and content that is neither ``str`` nor ``bytes``.
``ValueError`` for a blank or duplicate flag name, a blank path and a date
string that is not ISO ``YYYY-MM-DD``.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import date, datetime

__all__ = [
    "REASON_EXPIRED",
    "REASON_UNREFERENCED",
    "StaleFlagFinding",
    "StaleFlagScan",
    "StaleFlagSummary",
    "scanStaleFeatureFlags",
]

REASON_EXPIRED = "expired"
REASON_UNREFERENCED = "unreferenced"

_TOKEN_CHARS = r"[A-Za-z0-9_\-]"
_ISO_DATE = re.compile(r"\d{4}-\d{2}-\d{2}", re.ASCII)


@dataclass(frozen=True)
class StaleFlagFinding:
    """One stale-flag candidate and why it was flagged.

    ``reasons`` holds ``"expired"`` and/or ``"unreferenced"`` in that order.
    ``days_overdue`` is the number of days past expiry (``None`` when the flag
    has not expired), and ``paths`` lists the sorted files that still
    reference the flag (empty when it is unreferenced).
    """

    flag: str
    reasons: tuple[str, ...]
    expires: str | None
    days_overdue: int | None
    owner: str | None
    reference_count: int
    paths: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "flag": self.flag,
            "reasons": list(self.reasons),
            "expires": self.expires,
            "days_overdue": self.days_overdue,
            "owner": self.owner,
            "reference_count": self.reference_count,
            "paths": list(self.paths),
        }


@dataclass(frozen=True)
class StaleFlagSummary:
    """Counts over every flag record scanned."""

    as_of: str
    total_flags: int
    stale_flags: int
    expired_flags: int
    unreferenced_flags: int

    def to_dict(self) -> dict[str, object]:
        return {
            "as_of": self.as_of,
            "total_flags": self.total_flags,
            "stale_flags": self.stale_flags,
            "expired_flags": self.expired_flags,
            "unreferenced_flags": self.unreferenced_flags,
        }


@dataclass(frozen=True)
class StaleFlagScan:
    """Result of :func:`scanStaleFeatureFlags`."""

    findings: tuple[StaleFlagFinding, ...]
    summary: StaleFlagSummary

    def to_dict(self) -> dict[str, object]:
        return {
            "findings": [finding.to_dict() for finding in self.findings],
            "summary": self.summary.to_dict(),
        }


@dataclass(frozen=True)
class _FlagRecord:
    name: str
    expires: date | None
    owner: str | None


def scanStaleFeatureFlags(
    flagRecords: Iterable[Mapping[str, object]],
    sourceFiles: Mapping[str, str | bytes],
    asOf: date | str,
) -> StaleFlagScan:
    """Return the stale-flag findings and summary for ``flagRecords``.

    See the module docstring for the record format and staleness rules.

    Raises:
        TypeError: an argument, record field, path or content has the wrong type.
        ValueError: a flag name is blank or duplicated, a path is blank, or a
            date string is not ISO ``YYYY-MM-DD``.
    """
    as_of = _parse_date(asOf, "asOf")
    records = _parse_records(flagRecords)
    sources = _parse_sources(sourceFiles)

    findings: list[StaleFlagFinding] = []
    expired_count = 0
    unreferenced_count = 0
    for record in sorted(records, key=lambda item: item.name):
        pattern = re.compile(
            rf"(?<!{_TOKEN_CHARS}){re.escape(record.name)}(?!{_TOKEN_CHARS})"
        )
        counts = {path: len(pattern.findall(text)) for path, text in sources}
        paths = tuple(path for path, count in counts.items() if count)
        reasons: list[str] = []
        days_overdue: int | None = None
        if record.expires is not None and record.expires < as_of:
            days_overdue = (as_of - record.expires).days
            reasons.append(REASON_EXPIRED)
            expired_count += 1
        if not paths:
            reasons.append(REASON_UNREFERENCED)
            unreferenced_count += 1
        if reasons:
            findings.append(
                StaleFlagFinding(
                    flag=record.name,
                    reasons=tuple(reasons),
                    expires=record.expires.isoformat() if record.expires else None,
                    days_overdue=days_overdue,
                    owner=record.owner,
                    reference_count=sum(counts.values()),
                    paths=paths,
                )
            )

    summary = StaleFlagSummary(
        as_of=as_of.isoformat(),
        total_flags=len(records),
        stale_flags=len(findings),
        expired_flags=expired_count,
        unreferenced_flags=unreferenced_count,
    )
    return StaleFlagScan(findings=tuple(findings), summary=summary)


def _parse_date(value: object, label: str) -> date:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if isinstance(value, str):
        if _ISO_DATE.fullmatch(value):
            try:
                return date.fromisoformat(value)
            except ValueError:
                pass
        raise ValueError(f"{label} must be an ISO YYYY-MM-DD date, got {value!r}")
    raise TypeError(f"{label} must be a date or ISO string, got {type(value).__name__}")


def _parse_records(flagRecords: Iterable[Mapping[str, object]]) -> list[_FlagRecord]:
    if isinstance(flagRecords, (str, bytes, Mapping)) or not isinstance(
        flagRecords, Iterable
    ):
        raise TypeError(
            "flagRecords must be an iterable of mappings, "
            f"got {type(flagRecords).__name__}"
        )
    records: list[_FlagRecord] = []
    seen: set[str] = set()
    for raw in flagRecords:
        if not isinstance(raw, Mapping):
            raise TypeError(f"flag records must be mappings, got {type(raw).__name__}")
        name = raw.get("name")
        if not isinstance(name, str):
            raise TypeError(f"flag names must be strings, got {type(name).__name__}")
        name = name.strip()
        if not name:
            raise ValueError("flag names must not be blank")
        if name in seen:
            raise ValueError(f"duplicate flag name {name!r}")
        seen.add(name)
        expires = raw.get("expires")
        if expires is not None:
            expires = _parse_date(expires, f"expires for {name!r}")
        owner = raw.get("owner")
        if owner is not None and not isinstance(owner, str):
            raise TypeError(
                f"owner for flag {name!r} must be a string, got {type(owner).__name__}"
            )
        records.append(_FlagRecord(name=name, expires=expires, owner=owner))
    return records


def _parse_sources(sourceFiles: Mapping[str, str | bytes]) -> list[tuple[str, str]]:
    """Validate ``sourceFiles`` and return ``(path, text)`` pairs sorted by path."""
    if not isinstance(sourceFiles, Mapping):
        raise TypeError(f"sourceFiles must be a mapping, got {type(sourceFiles).__name__}")
    sources: list[tuple[str, str]] = []
    for path, content in sourceFiles.items():
        if not isinstance(path, str):
            raise TypeError(f"file paths must be strings, got {type(path).__name__}")
        if not path.strip():
            raise ValueError("file paths must not be blank")
        if isinstance(content, bytes):
            text = content.decode("utf-8", "replace")
        elif isinstance(content, str):
            text = content
        else:
            raise TypeError(
                f"content for {path!r} must be str or bytes, got {type(content).__name__}"
            )
        sources.append((path, text))
    return sorted(sources)
