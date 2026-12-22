"""Flag PostgreSQL write-lock convoys in lock wait samples before saturation.

A convoy forms when a DDL statement holds or queues for a lock that blocks
ordinary writes (for example ``ALTER TABLE`` asking for an
``AccessExclusiveLock``): every later query on the relation queues behind it
until the connection pool is exhausted. :func:`detectLockConvoys` spots the
queue while it is still growing so it can be cancelled in time.

Each sample is a mapping with:

- ``ts``: a non-negative, finite number of seconds at which it was taken;
- ``relation``: a non-blank string naming the locked relation;
- ``mode``: one of the PostgreSQL table lock modes in :data:`LOCK_MODES`;
- ``waiters``: a non-negative integer count of sessions waiting on it;
- ``wait_ms`` (optional): the non-negative, finite age of the oldest waiter.

Samples are grouped per relation and ordered by ``ts``. A streak is a run of
consecutive samples whose mode is in :data:`WRITE_BLOCKING_MODES` and whose
``waiters`` is at least ``min_waiters``. A streak of at least ``min_samples``
samples is reported as a convoy when its queue grew or its peak already
reached ``critical_ratio`` of ``capacity``. Each convoy has one severity:

- ``saturated``: the peak queue reached ``capacity``;
- ``critical``: the peak reached ``critical_ratio * capacity``, or the
  projected time to saturation is at most ``horizon_s``;
- ``warning``: the queue is growing but saturation is further away.

Malformed samples or parameters raise :class:`ValueError` naming the problem.
Only the Python standard library is used and convoys are sorted by severity,
relation and start time, so results are fully deterministic and can be
attached to a Graded job's evidence in a public repo or private repo.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass

__all__ = [
    "LOCK_MODES",
    "SEVERITIES",
    "WRITE_BLOCKING_MODES",
    "LockConvoy",
    "LockWaitSample",
    "detectLockConvoys",
    "parseLockWaitSamples",
    "renderConvoyReport",
]

# PostgreSQL table lock modes from weakest to strongest.
LOCK_MODES = (
    "AccessShareLock",
    "RowShareLock",
    "RowExclusiveLock",
    "ShareUpdateExclusiveLock",
    "ShareLock",
    "ShareRowExclusiveLock",
    "ExclusiveLock",
    "AccessExclusiveLock",
)

# Modes that conflict with RowExclusiveLock, i.e. block INSERT/UPDATE/DELETE.
WRITE_BLOCKING_MODES = frozenset(
    ("ShareLock", "ShareRowExclusiveLock", "ExclusiveLock", "AccessExclusiveLock")
)

SATURATED = "saturated"
CRITICAL = "critical"
WARNING = "warning"

# Severities from most to least severe; convoys are reported in this order.
SEVERITIES = (SATURATED, CRITICAL, WARNING)

_SEVERITY_ORDER = {severity: index for index, severity in enumerate(SEVERITIES)}
_MODE_STRENGTH = {mode: index for index, mode in enumerate(LOCK_MODES)}


@dataclass(frozen=True)
class LockWaitSample:
    """One validated lock wait sample; ``index`` is its 0-based input position."""

    index: int
    ts: float
    relation: str
    mode: str
    waiters: int
    wait_ms: float


@dataclass(frozen=True)
class LockConvoy:
    """A write-lock convoy on one relation.

    ``growth_per_s`` is the average change in waiters per second over the
    streak. ``eta_s`` is the projected number of seconds from ``end_ts``
    until the queue reaches capacity: ``0.0`` once saturated and ``None``
    when the queue is not growing.
    """

    relation: str
    mode: str
    severity: str
    start_ts: float
    end_ts: float
    samples: int
    first_waiters: int
    peak_waiters: int
    last_waiters: int
    growth_per_s: float
    eta_s: float | None
    max_wait_ms: float
    message: str

    def to_dict(self) -> dict:
        return asdict(self)


def _is_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _is_count(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _parse_sample(index: int, raw: object) -> LockWaitSample:
    where = f"sample {index}"
    if not isinstance(raw, Mapping):
        raise ValueError(f"{where}: expected a mapping, got {type(raw).__name__}")
    ts = raw.get("ts")
    if not _is_number(ts) or ts < 0:
        raise ValueError(f"{where}: 'ts' must be a non-negative finite number")
    relation = raw.get("relation")
    if not isinstance(relation, str) or not relation.strip():
        raise ValueError(f"{where}: 'relation' must be a non-blank string")
    mode = raw.get("mode")
    if mode not in _MODE_STRENGTH:
        raise ValueError(f"{where}: 'mode' must be one of {', '.join(LOCK_MODES)}")
    waiters = raw.get("waiters")
    if not _is_count(waiters):
        raise ValueError(f"{where}: 'waiters' must be a non-negative integer")
    wait_ms = raw.get("wait_ms", 0.0)
    if not _is_number(wait_ms) or wait_ms < 0:
        raise ValueError(f"{where}: 'wait_ms' must be a non-negative finite number")
    return LockWaitSample(index, float(ts), relation.strip(), mode, waiters, float(wait_ms))


def parseLockWaitSamples(samples: Sequence[object]) -> list[LockWaitSample]:
    """Validate raw samples; raise :class:`ValueError` on the first problem.

    Two samples for the same relation at the same ``ts`` are rejected because
    their order would be ambiguous.
    """
    if isinstance(samples, (str, bytes)) or not isinstance(samples, Sequence):
        raise ValueError("samples must be a sequence of mappings")
    parsed = [_parse_sample(index, raw) for index, raw in enumerate(samples)]
    seen: dict[tuple[str, float], int] = {}
    for sample in parsed:
        key = (sample.relation, sample.ts)
        if key in seen:
            raise ValueError(
                f"sample {sample.index}: duplicate ts {sample.ts:g} for relation "
                f"{sample.relation!r} (first seen in sample {seen[key]})"
            )
        seen[key] = sample.index
    return parsed


def _check_params(
    capacity: object, min_waiters: object, min_samples: object, critical_ratio: object, horizon_s: object
) -> None:
    if not _is_count(capacity) or capacity < 1:
        raise ValueError("capacity must be a positive integer")
    if not _is_count(min_waiters) or min_waiters < 1:
        raise ValueError("min_waiters must be a positive integer")
    if not _is_count(min_samples) or min_samples < 2:
        raise ValueError("min_samples must be an integer of at least 2")
    if not _is_number(critical_ratio) or not 0 < critical_ratio <= 1:
        raise ValueError("critical_ratio must be a number in (0, 1]")
    if not _is_number(horizon_s) or horizon_s <= 0:
        raise ValueError("horizon_s must be a positive finite number")


def _streaks(samples: list[LockWaitSample], min_waiters: int) -> list[list[LockWaitSample]]:
    streaks: list[list[LockWaitSample]] = []
    current: list[LockWaitSample] = []
    for sample in samples:
        if sample.mode in WRITE_BLOCKING_MODES and sample.waiters >= min_waiters:
            current.append(sample)
        elif current:
            streaks.append(current)
            current = []
    if current:
        streaks.append(current)
    return streaks


def _build_convoy(
    streak: list[LockWaitSample], capacity: int, critical_ratio: float, horizon_s: float
) -> LockConvoy | None:
    first, last = streak[0], streak[-1]
    peak = max(sample.waiters for sample in streak)
    critical_level = critical_ratio * capacity
    growth = last.waiters - first.waiters
    if growth <= 0 and peak < critical_level:
        return None
    growth_per_s = growth / (last.ts - first.ts)
    if peak >= capacity:
        eta: float | None = 0.0
        severity = SATURATED
    else:
        eta = (capacity - last.waiters) / growth_per_s if growth_per_s > 0 else None
        if peak >= critical_level or (eta is not None and eta <= horizon_s):
            severity = CRITICAL
        else:
            severity = WARNING
    mode = max((sample.mode for sample in streak), key=_MODE_STRENGTH.__getitem__)
    eta_text = "already saturated" if eta == 0.0 else "not growing" if eta is None else f"~{eta:.1f}s to saturation"
    message = (
        f"{mode} convoy on {first.relation}: waiters {first.waiters} -> {last.waiters} "
        f"(peak {peak}/{capacity}) over {last.ts - first.ts:g}s, {eta_text}"
    )
    return LockConvoy(
        relation=first.relation,
        mode=mode,
        severity=severity,
        start_ts=first.ts,
        end_ts=last.ts,
        samples=len(streak),
        first_waiters=first.waiters,
        peak_waiters=peak,
        last_waiters=last.waiters,
        growth_per_s=growth_per_s,
        eta_s=eta,
        max_wait_ms=max(sample.wait_ms for sample in streak),
        message=message,
    )


def detectLockConvoys(
    samples: Sequence[object],
    *,
    capacity: int,
    min_waiters: int = 2,
    min_samples: int = 3,
    critical_ratio: float = 0.8,
    horizon_s: float = 60.0,
) -> list[LockConvoy]:
    """Return the write-lock convoys found in ``samples``.

    ``capacity`` is the number of waiting sessions at which the pool is
    saturated (typically the connection limit available to the application).
    """
    _check_params(capacity, min_waiters, min_samples, critical_ratio, horizon_s)
    by_relation: dict[str, list[LockWaitSample]] = {}
    for sample in parseLockWaitSamples(samples):
        by_relation.setdefault(sample.relation, []).append(sample)
    convoys: list[LockConvoy] = []
    for relation_samples in by_relation.values():
        relation_samples.sort(key=lambda sample: sample.ts)
        for streak in _streaks(relation_samples, min_waiters):
            if len(streak) < min_samples:
                continue
            convoy = _build_convoy(streak, capacity, float(critical_ratio), float(horizon_s))
            if convoy is not None:
                convoys.append(convoy)
    convoys.sort(key=lambda convoy: (_SEVERITY_ORDER[convoy.severity], convoy.relation, convoy.start_ts))
    return convoys


def renderConvoyReport(convoys: Sequence[LockConvoy]) -> str:
    """Render convoys as a Markdown report signed by The Ormas team."""
    lines = ["# DDL lock wait watchdog", ""]
    if not convoys:
        lines.append("No write-lock convoys detected.")
    else:
        lines += ["| Severity | Relation | Mode | Waiters | ETA (s) |", "| --- | --- | --- | --- | --- |"]
        for convoy in convoys:
            eta = "-" if convoy.eta_s is None else f"{convoy.eta_s:.1f}"
            lines.append(
                f"| {convoy.severity} | {convoy.relation} | {convoy.mode} | "
                f"{convoy.first_waiters} -> {convoy.last_waiters} (peak {convoy.peak_waiters}) | {eta} |"
            )
    lines += ["", "-- The Ormas team", ""]
    return "\n".join(lines)
