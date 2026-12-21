"""Check the latest database backups against RPO thresholds.

``check_backup_freshness`` looks at the newest backup of every database and
grades it against that database's recovery point objective (RPO):

- ``fresh``: the latest backup is within the RPO and has a non-zero size;
- ``stale``: the latest backup is older than the RPO;
- ``empty``: the latest backup has a size of zero bytes;
- ``missing``: a database with an RPO has no backup at all;
- ``future``: the latest backup is timestamped after ``now``.

Backups of databases without an RPO threshold are ignored. Only the Python
standard library is used, ``now`` is always passed in, and results are sorted
by database name, so identical inputs always yield identical reports.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime, timezone

__all__ = [
    "EMPTY",
    "FRESH",
    "FUTURE",
    "MISSING",
    "STALE",
    "BackupRecord",
    "DatabaseFreshness",
    "FreshnessReport",
    "check_backup_freshness",
]

FRESH = "fresh"
STALE = "stale"
EMPTY = "empty"
MISSING = "missing"
FUTURE = "future"


@dataclass(frozen=True)
class BackupRecord:
    """One backup of a database: when it was taken and how big it is."""

    database: str
    taken_at: datetime
    size_bytes: int


@dataclass(frozen=True)
class DatabaseFreshness:
    """Freshness verdict for one database."""

    database: str
    status: str
    rpo_seconds: int
    age_seconds: int | None
    size_bytes: int | None
    reason: str


@dataclass(frozen=True)
class FreshnessReport:
    """All per-database verdicts; ``ok`` only when every one is fresh."""

    results: tuple[DatabaseFreshness, ...]

    @property
    def ok(self) -> bool:
        return all(r.status == FRESH for r in self.results)

    @property
    def failing(self) -> tuple[str, ...]:
        return tuple(r.database for r in self.results if r.status != FRESH)


def _utc(value: datetime, label: str) -> datetime:
    if not isinstance(value, datetime):
        raise ValueError(f"{label} must be a datetime")
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{label} must be timezone-aware")
    return value.astimezone(timezone.utc)


def _check_rpo(database: object, rpo: object) -> int:
    if not isinstance(database, str) or not database.strip():
        raise ValueError("database names must be non-empty strings")
    if isinstance(rpo, bool) or not isinstance(rpo, (int, float)):
        raise ValueError(f"rpo for {database!r} must be a number")
    if not math.isfinite(rpo) or rpo <= 0:
        raise ValueError(f"rpo for {database!r} must be a positive finite number")
    return int(rpo)


def _check_record(record: BackupRecord) -> datetime:
    if not isinstance(record, BackupRecord):
        raise ValueError("backups must be BackupRecord instances")
    if not isinstance(record.database, str) or not record.database.strip():
        raise ValueError("backup database must be a non-empty string")
    if isinstance(record.size_bytes, bool) or not isinstance(record.size_bytes, int):
        raise ValueError(f"size_bytes for {record.database!r} must be an integer")
    if record.size_bytes < 0:
        raise ValueError(f"size_bytes for {record.database!r} must not be negative")
    return _utc(record.taken_at, f"taken_at for {record.database!r}")


def check_backup_freshness(
    backups: Iterable[BackupRecord],
    rpo_seconds: Mapping[str, int | float],
    now: datetime,
) -> FreshnessReport:
    """Grade the latest backup of each database in ``rpo_seconds``.

    Raises ``ValueError`` for naive datetimes, negative sizes, non-positive
    RPO values or empty database names.
    """
    now_utc = _utc(now, "now")
    thresholds = {db: _check_rpo(db, rpo) for db, rpo in rpo_seconds.items()}

    latest: dict[str, tuple[datetime, int]] = {}
    for record in backups:
        taken = _check_record(record)
        current = latest.get(record.database)
        # Newest wins; on a timestamp tie the larger size wins (deterministic).
        if current is None or (taken, record.size_bytes) > current:
            latest[record.database] = (taken, record.size_bytes)

    results: list[DatabaseFreshness] = []
    for db in sorted(thresholds):
        rpo = thresholds[db]
        if db not in latest:
            results.append(
                DatabaseFreshness(db, MISSING, rpo, None, None, "no backup found")
            )
            continue
        taken, size = latest[db]
        age = int((now_utc - taken).total_seconds())
        if age < 0:
            status, reason = FUTURE, f"backup is dated {-age}s in the future"
        elif size == 0:
            status, reason = EMPTY, "latest backup has zero size"
        elif age > rpo:
            status, reason = STALE, f"backup is {age}s old, RPO is {rpo}s"
        else:
            status, reason = FRESH, f"backup is {age}s old, within RPO of {rpo}s"
        results.append(DatabaseFreshness(db, status, rpo, age, size, reason))
    return FreshnessReport(tuple(results))
