"""Audit validator heartbeat intervals and observation epochs.

Pure standard library, with no network, clock or filesystem access.
:func:`audit_validator_heartbeats` takes heartbeat records and an explicit
``now``, so identical inputs always yield identical reports.  It behaves the
same for records kept in a public repo or a private repo.

Each record is a mapping with:

- ``validator``: a non-empty validator identifier (surrounding whitespace is
  ignored);
- ``epoch``: the observation epoch, a non-negative integer;
- ``observed_at``: when the heartbeat was observed, as a finite non-negative
  number of seconds on the same time base as ``now``.

Records may arrive in any order.  Each validator's heartbeats are ordered by
``(observed_at, epoch)``, and exact repeats (retried deliveries) are counted
once.  Every limit is exclusive: a value equal to its limit is not flagged.
Durations are rounded to microseconds before they are compared.

The reference epoch is ``current_epoch`` when given, otherwise the highest
latest epoch of any audited validator.  Pass ``current_epoch`` when one
validator running ahead must not make all the others look stale.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass
from typing import Any

__all__ = [
    "CUMULATIVE_DRIFT",
    "EPOCH_AHEAD",
    "EPOCH_REGRESSION",
    "FUTURE_HEARTBEAT",
    "INTERVAL_DRIFT",
    "MISSING_HEARTBEAT",
    "RULES",
    "STALE_EPOCH",
    "STALE_HEARTBEAT",
    "HeartbeatFinding",
    "HeartbeatPolicy",
    "HeartbeatReport",
    "ValidatorSummary",
    "audit_validator_heartbeats",
    "render_markdown",
]

#: Rules, in report order.
MISSING_HEARTBEAT = "missing_heartbeat"
STALE_HEARTBEAT = "stale_heartbeat"
STALE_EPOCH = "stale_epoch"
EPOCH_AHEAD = "epoch_ahead"
EPOCH_REGRESSION = "epoch_regression"
FUTURE_HEARTBEAT = "future_heartbeat"
INTERVAL_DRIFT = "interval_drift"
CUMULATIVE_DRIFT = "cumulative_drift"
RULES: tuple[str, ...] = (
    MISSING_HEARTBEAT,
    STALE_HEARTBEAT,
    STALE_EPOCH,
    EPOCH_AHEAD,
    EPOCH_REGRESSION,
    FUTURE_HEARTBEAT,
    INTERVAL_DRIFT,
    CUMULATIVE_DRIFT,
)
_RULE_ORDER = {rule: index for index, rule in enumerate(RULES)}

#: Drift and clock skew degrade an observation; the other rules invalidate it.
_WARNING_RULES = frozenset({EPOCH_AHEAD, FUTURE_HEARTBEAT, INTERVAL_DRIFT, CUMULATIVE_DRIFT})


@dataclass(frozen=True)
class HeartbeatPolicy:
    """Limits applied by the audit.

    Attributes:
        expected_interval_seconds: Intended time between two heartbeats.
        stale_after_seconds: Largest acceptable age of the latest heartbeat.
            Defaults to three expected intervals.
        drift_tolerance_seconds: Largest acceptable deviation of one interval
            from the expected one, and of a timestamp ahead of ``now``.
            Defaults to a tenth of the expected interval.
        max_cumulative_drift_seconds: Largest acceptable deviation of the
            whole observed span from its schedule, which catches slow drift
            that stays within tolerance on every single interval.  Defaults to
            one expected interval.
        max_epoch_lag: How many epochs a validator may trail (or lead) the
            reference epoch.
    """

    expected_interval_seconds: float
    stale_after_seconds: float | None = None
    drift_tolerance_seconds: float | None = None
    max_cumulative_drift_seconds: float | None = None
    max_epoch_lag: int = 1

    def __post_init__(self) -> None:
        interval = _seconds(self.expected_interval_seconds, "expected_interval_seconds")
        if interval <= 0:
            raise ValueError("expected_interval_seconds must be greater than zero")
        defaults = {
            "stale_after_seconds": interval * 3,
            "drift_tolerance_seconds": interval / 10,
            "max_cumulative_drift_seconds": interval,
        }
        object.__setattr__(self, "expected_interval_seconds", interval)
        for name, default in defaults.items():
            value = getattr(self, name)
            object.__setattr__(self, name, _seconds(default if value is None else value, name))
        _epoch(self.max_epoch_lag, "max_epoch_lag")


@dataclass(frozen=True)
class HeartbeatFinding:
    """One broken ``rule`` for ``validator``.

    ``epoch`` and ``observed_at`` identify the offending heartbeat and are
    ``None`` for a validator that never reported.
    """

    validator: str
    rule: str
    severity: str
    epoch: int | None
    observed_at: float | None
    message: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ValidatorSummary:
    """What was observed for one validator.

    ``mean_interval_seconds`` is ``None`` with fewer than two heartbeats, and
    the other optional values are ``None`` when there are none at all.
    """

    validator: str
    heartbeats: int
    duplicates: int
    latest_epoch: int | None
    latest_observed_at: float | None
    age_seconds: float | None
    mean_interval_seconds: float | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class HeartbeatReport:
    """Audit result; validators and findings are deterministically ordered."""

    reference_epoch: int | None
    validators: tuple[ValidatorSummary, ...]
    findings: tuple[HeartbeatFinding, ...]

    @property
    def status(self) -> str:
        """``FAIL`` on any error, else ``WARN`` on any finding, else ``PASS``.

        A report that covers no validator at all is ``SKIP``.
        """
        if any(finding.severity == "error" for finding in self.findings):
            return "FAIL"
        if self.findings:
            return "WARN"
        return "PASS" if self.validators else "SKIP"

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "reference_epoch": self.reference_epoch,
            "validators": [summary.to_dict() for summary in self.validators],
            "findings": [finding.to_dict() for finding in self.findings],
        }


def _seconds(value: object, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{field} must be a number, got {type(value).__name__}")
    try:
        number = float(value)
    except OverflowError:
        raise ValueError(f"{field} is too large") from None
    if not math.isfinite(number) or number < 0:
        raise ValueError(f"{field} must be a finite non-negative number")
    return number


def _epoch(value: object, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{field} must be an integer, got {type(value).__name__}")
    if value < 0:
        raise ValueError(f"{field} must not be negative")
    return value


def _identifier(value: object, field: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{field} must be a string, got {type(value).__name__}")
    name = value.strip()
    if not name:
        raise ValueError(f"{field} must not be blank")
    return name


def _parse_record(record: object, index: int) -> tuple[str, float, int]:
    field = f"records[{index}]"
    if not isinstance(record, Mapping):
        raise TypeError(f"{field} must be a mapping, got {type(record).__name__}")
    missing = [key for key in ("validator", "epoch", "observed_at") if key not in record]
    if missing:
        raise ValueError(f"{field} is missing field(s): {', '.join(missing)}")
    return (
        _identifier(record["validator"], f"{field}.validator"),
        _seconds(record["observed_at"], f"{field}.observed_at"),
        _epoch(record["epoch"], f"{field}.epoch"),
    )


def _finding(
    validator: str,
    rule: str,
    message: str,
    beat: tuple[float, int] | None = None,
) -> HeartbeatFinding:
    severity = "warning" if rule in _WARNING_RULES else "error"
    observed_at, epoch = beat if beat is not None else (None, None)
    return HeartbeatFinding(validator, rule, severity, epoch, observed_at, message)


def _audit_validator(
    name: str,
    beats: list[tuple[float, int]],
    now: float,
    reference_epoch: int | None,
    policy: HeartbeatPolicy,
) -> list[HeartbeatFinding]:
    """Check one validator's ordered ``(observed_at, epoch)`` heartbeats."""
    if not beats:
        return [_finding(name, MISSING_HEARTBEAT, "no heartbeat was observed")]
    findings: list[HeartbeatFinding] = []
    latest = beats[-1]
    age = round(now - latest[0], 6)
    if age > policy.stale_after_seconds:
        message = f"latest heartbeat is {age}s old; limit is {policy.stale_after_seconds}s"
        findings.append(_finding(name, STALE_HEARTBEAT, message, latest))
    if reference_epoch is not None:
        lag = reference_epoch - latest[1]
        if abs(lag) > policy.max_epoch_lag:
            rule, direction = (STALE_EPOCH, "behind") if lag > 0 else (EPOCH_AHEAD, "ahead of")
            message = (
                f"latest epoch {latest[1]} is {abs(lag)} {direction} reference epoch "
                f"{reference_epoch}; limit is {policy.max_epoch_lag}"
            )
            findings.append(_finding(name, rule, message, latest))
    for beat in beats:
        lead = round(beat[0] - now, 6)
        if lead > policy.drift_tolerance_seconds:
            message = f"heartbeat is timestamped {lead}s after the audit time"
            findings.append(_finding(name, FUTURE_HEARTBEAT, message, beat))
    for previous, beat in zip(beats, beats[1:]):
        if beat[1] < previous[1]:
            message = f"epoch went back from {previous[1]} to {beat[1]}"
            findings.append(_finding(name, EPOCH_REGRESSION, message, beat))
        interval = round(beat[0] - previous[0], 6)
        deviation = round(interval - policy.expected_interval_seconds, 6)
        if abs(deviation) > policy.drift_tolerance_seconds:
            message = (
                f"interval of {interval}s is {'late' if deviation > 0 else 'early'}; "
                f"expected {policy.expected_interval_seconds}s "
                f"within {policy.drift_tolerance_seconds}s"
            )
            findings.append(_finding(name, INTERVAL_DRIFT, message, beat))
    if len(beats) > 2:
        # A single interval is already covered by the per-interval check.
        scheduled = policy.expected_interval_seconds * (len(beats) - 1)
        drift = round(latest[0] - beats[0][0] - scheduled, 6)
        if abs(drift) > policy.max_cumulative_drift_seconds:
            message = (
                f"{len(beats)} heartbeats drifted {drift}s from schedule; "
                f"limit is {policy.max_cumulative_drift_seconds}s"
            )
            findings.append(_finding(name, CUMULATIVE_DRIFT, message, latest))
    return findings


def _summarize(
    name: str, beats: list[tuple[float, int]], duplicates: int, now: float
) -> ValidatorSummary:
    if not beats:
        return ValidatorSummary(name, 0, 0, None, None, None, None)
    observed_at, epoch = beats[-1]
    mean = None
    if len(beats) > 1:
        mean = round((observed_at - beats[0][0]) / (len(beats) - 1), 6)
    return ValidatorSummary(
        name, len(beats), duplicates, epoch, observed_at, round(now - observed_at, 6), mean
    )


def audit_validator_heartbeats(
    records: Iterable[Mapping[str, Any]],
    *,
    now: float,
    policy: HeartbeatPolicy,
    expected_validators: Iterable[str] = (),
    current_epoch: int | None = None,
) -> HeartbeatReport:
    """Audit ``records`` as of ``now`` against ``policy``.

    Args:
        records: Heartbeat mappings, as described in the module docstring.
        now: The audit time in seconds.
        policy: The limits to apply.
        expected_validators: Validators that must have reported.  Validators
            found only in ``records`` are audited as well.
        current_epoch: The reference epoch, when known from outside.

    Raises:
        TypeError: When an argument or record field has the wrong type.
        ValueError: When a record lacks a field, or a value is blank,
            negative or not finite.
    """
    if not isinstance(policy, HeartbeatPolicy):
        raise TypeError(f"policy must be a HeartbeatPolicy, got {type(policy).__name__}")
    now = _seconds(now, "now")
    if current_epoch is not None:
        _epoch(current_epoch, "current_epoch")
    if isinstance(expected_validators, str):
        raise TypeError("expected_validators must be an iterable of strings, not a string")

    unique: dict[str, set[tuple[float, int]]] = {
        _identifier(name, "expected_validators entry"): set() for name in expected_validators
    }
    duplicates: dict[str, int] = {}
    for index, record in enumerate(records):
        name, observed_at, epoch = _parse_record(record, index)
        beats = unique.setdefault(name, set())
        if (observed_at, epoch) in beats:
            duplicates[name] = duplicates.get(name, 0) + 1
        beats.add((observed_at, epoch))

    ordered = {name: sorted(unique[name]) for name in sorted(unique)}
    reference_epoch = current_epoch
    if reference_epoch is None:
        reference_epoch = max((beats[-1][1] for beats in ordered.values() if beats), default=None)

    findings = [
        finding
        for name, beats in ordered.items()
        for finding in _audit_validator(name, beats, now, reference_epoch, policy)
    ]
    # The sort is stable, so findings of one rule stay in heartbeat order.
    findings.sort(key=lambda finding: (finding.validator, _RULE_ORDER[finding.rule]))
    summaries = tuple(
        _summarize(name, beats, duplicates.get(name, 0), now) for name, beats in ordered.items()
    )
    return HeartbeatReport(reference_epoch, summaries, tuple(findings))


def _cell(text: str) -> str:
    """Keep an untrusted identifier or message inside one Markdown table cell."""
    return " ".join(text.split()).replace("\\", "\\\\").replace("|", "\\|")


def render_markdown(report: HeartbeatReport) -> str:
    """Render ``report`` as Markdown signed by The Ormas team."""
    reference = "none" if report.reference_epoch is None else str(report.reference_epoch)
    lines = [
        "# Validator heartbeat audit",
        "",
        f"Status: {report.status}",
        f"Validators: {len(report.validators)}",
        f"Reference epoch: {reference}",
        "",
    ]
    if report.findings:
        lines += ["| Validator | Rule | Severity | Detail |", "| --- | --- | --- | --- |"]
        lines += [
            f"| {_cell(f.validator)} | {f.rule} | {f.severity} | {_cell(f.message)} |"
            for f in report.findings
        ]
    else:
        lines.append("No findings.")
    lines += ["", "The Ormas team"]
    return "\n".join(lines) + "\n"
