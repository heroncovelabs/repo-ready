"""Check validator commit-reveal stake coverage against the consensus quorum.

A validator is *active* for an epoch when it both committed and revealed its
weights.  ``evaluate_quorum`` measures the share of total validator stake held
by active validators and assigns one status:

- ``ok``: coverage is above the warning threshold;
- ``warning``: coverage is approaching 50 percent, that is, above 50 percent
  but at or below the warning threshold (60 percent by default);
- ``critical``: coverage is 50 percent or less, so there is no quorum.

Quorum needs strictly more than half of the total stake.  Stake is summed and
compared with exact rational arithmetic, so boundary cases do not depend on
floating-point rounding or on the order of the validators.  An empty validator
set, or one with no stake, is ``critical``.

The check only reads the data passed in, so it works the same for a public repo
and a private repo.  Only the Python standard library is used.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from fractions import Fraction

__all__ = [
    "CRITICAL",
    "DEFAULT_WARNING_THRESHOLD",
    "OK",
    "QUORUM_THRESHOLD",
    "WARNING",
    "QuorumReport",
    "Validator",
    "evaluate_quorum",
    "parse_validators",
    "render_quorum_report",
]

OK = "ok"
WARNING = "warning"
CRITICAL = "critical"

QUORUM_THRESHOLD = 0.5
DEFAULT_WARNING_THRESHOLD = 0.6

_FIELDS = ("validator_id", "stake", "committed", "revealed")


@dataclass(frozen=True)
class Validator:
    """One validator's stake and commit-reveal state for a single epoch.

    Construction raises ``TypeError`` for a wrongly typed field and
    ``ValueError`` for an empty id, a negative or non-finite stake, or a
    reveal without a commit.
    """

    validator_id: str
    stake: int | float
    committed: bool
    revealed: bool

    def __post_init__(self) -> None:
        if not isinstance(self.validator_id, str):
            raise TypeError("validator_id must be a str")
        if not self.validator_id.strip():
            raise ValueError("validator_id must not be empty")
        if isinstance(self.stake, bool) or not isinstance(self.stake, (int, float)):
            raise TypeError("stake must be an int or float")
        if isinstance(self.stake, float) and not math.isfinite(self.stake):
            raise ValueError("stake must be finite")
        if self.stake < 0:
            raise ValueError("stake must not be negative")
        if not isinstance(self.committed, bool) or not isinstance(self.revealed, bool):
            raise TypeError("committed and revealed must be bool")
        if self.revealed and not self.committed:
            raise ValueError("a validator cannot reveal without a commit")


@dataclass(frozen=True)
class QuorumReport:
    """Stake coverage for one epoch.

    ``commit_coverage`` and ``active_coverage`` are shares of ``total_stake``
    between ``0.0`` and ``1.0``.  ``headroom_stake`` is how far active stake is
    above half of the total; losing that much active stake or more loses the
    quorum.  It is zero when there is no quorum.  ``unrevealed`` holds the ids
    that committed but did not reveal, and ``uncommitted`` those that did not
    commit, both sorted.
    """

    status: str
    total_stake: int | float
    committed_stake: int | float
    active_stake: int | float
    commit_coverage: float
    active_coverage: float
    headroom_stake: int | float
    warning_threshold: float
    unrevealed: tuple[str, ...]
    uncommitted: tuple[str, ...]

    @property
    def has_quorum(self) -> bool:
        return self.status != CRITICAL

    @property
    def alert(self) -> bool:
        """Whether coverage is approaching, or has reached, 50 percent."""
        return self.status != OK

    def to_dict(self) -> dict[str, object]:
        return {
            "status": self.status,
            "has_quorum": self.has_quorum,
            "alert": self.alert,
            "total_stake": self.total_stake,
            "committed_stake": self.committed_stake,
            "active_stake": self.active_stake,
            "commit_coverage": self.commit_coverage,
            "active_coverage": self.active_coverage,
            "headroom_stake": self.headroom_stake,
            "warning_threshold": self.warning_threshold,
            "unrevealed": list(self.unrevealed),
            "uncommitted": list(self.uncommitted),
        }


def parse_validators(text: str) -> tuple[Validator, ...]:
    """Parse a JSON array of validator objects.

    Each object needs exactly the fields ``validator_id``, ``stake``,
    ``committed`` and ``revealed``.  Invalid content raises ``ValueError``,
    naming the offending index for a bad object; a non-``str`` argument raises
    ``TypeError``.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a str")
    try:
        records = json.loads(text)
    except (json.JSONDecodeError, RecursionError) as exc:
        raise ValueError(f"invalid JSON: {exc}") from exc
    if not isinstance(records, list):
        raise ValueError("input must be a JSON array")

    validators: list[Validator] = []
    for index, record in enumerate(records):
        if not isinstance(record, Mapping) or set(record) != set(_FIELDS):
            raise ValueError(
                f"validator {index}: expected an object with fields {', '.join(_FIELDS)}"
            )
        try:
            validators.append(Validator(**record))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"validator {index}: {exc}") from exc
    return tuple(validators)


def evaluate_quorum(
    validators: Iterable[Validator],
    warning_threshold: float = DEFAULT_WARNING_THRESHOLD,
) -> QuorumReport:
    """Compute commit and active stake coverage and the resulting status.

    ``warning_threshold`` must be between 0.5 and 1.0 inclusive; at 0.5 the
    ``warning`` status is never produced.  Duplicate validator ids raise
    ``ValueError`` because they would count stake twice.
    """
    if isinstance(warning_threshold, bool) or not isinstance(warning_threshold, (int, float)):
        raise TypeError("warning_threshold must be an int or float")
    if not QUORUM_THRESHOLD <= warning_threshold <= 1:
        raise ValueError("warning_threshold must be between 0.5 and 1.0")

    seen: set[str] = set()
    total = committed = active = Fraction(0)
    unrevealed: list[str] = []
    uncommitted: list[str] = []
    for validator in validators:
        if not isinstance(validator, Validator):
            raise TypeError("validators must contain Validator instances")
        if validator.validator_id in seen:
            raise ValueError(f"duplicate validator_id: {validator.validator_id!r}")
        seen.add(validator.validator_id)

        stake = _exact(validator.stake)
        total += stake
        if not validator.committed:
            uncommitted.append(validator.validator_id)
            continue
        committed += stake
        if validator.revealed:
            active += stake
        else:
            unrevealed.append(validator.validator_id)

    commit_share = committed / total if total else Fraction(0)
    active_share = active / total if total else Fraction(0)
    if active_share <= _exact(QUORUM_THRESHOLD):
        status = CRITICAL
    elif active_share <= _exact(warning_threshold):
        status = WARNING
    else:
        status = OK

    return QuorumReport(
        status=status,
        total_stake=_number(total),
        committed_stake=_number(committed),
        active_stake=_number(active),
        commit_coverage=float(commit_share),
        active_coverage=float(active_share),
        headroom_stake=_number(max(active - total / 2, Fraction(0))),
        warning_threshold=float(warning_threshold),
        unrevealed=tuple(sorted(unrevealed)),
        uncommitted=tuple(sorted(uncommitted)),
    )


def render_quorum_report(report: QuorumReport) -> str:
    """Render a report as deterministic plain text for external posting."""
    messages = {
        OK: "active quorum is healthy",
        WARNING: "ALERT: active quorum is approaching 50 percent",
        CRITICAL: "ALERT: no quorum, active coverage is 50 percent or less",
    }
    lines = [
        f"Graded quorum status: {report.status.upper()}",
        messages[report.status],
        f"active coverage: {report.active_coverage:.4%}",
        f"commit coverage: {report.commit_coverage:.4%}",
        f"active stake: {report.active_stake} of {report.total_stake}",
        f"headroom stake: {report.headroom_stake}",
        f"committed, not revealed: {_join(report.unrevealed)}",
        f"not committed: {_join(report.uncommitted)}",
        "-- The Ormas team",
    ]
    return "\n".join(lines) + "\n"


def _exact(value: int | float) -> Fraction:
    """Convert to a fraction, reading a float as its shortest decimal form."""
    return Fraction(repr(float(value))) if isinstance(value, float) else Fraction(value)


def _number(value: Fraction) -> int | float:
    return value.numerator if value.denominator == 1 else float(value)


def _join(ids: tuple[str, ...]) -> str:
    # repr keeps an id containing newlines from forging extra report lines.
    return ", ".join(repr(item) for item in ids) if ids else "none"
