"""Find where extra repair rounds stop paying off, from historical Graded runs.

Round ``0`` is the initial attempt and rounds ``1..N`` are repair rounds, so a
repair round cap of ``N`` allows the initial attempt plus ``N`` repairs.

Input is either a set of task histories or a ready-made cumulative acceptance
curve, where ``curve[cap]`` is the share of tasks with Graded acceptance under
that cap. Histories are read from JSON Lines, one task per line::

    {"task_id": "t1", "visibility": "public repo", "repair_rounds": 2, "accepted": true}

``visibility`` is ``public repo`` or ``private repo``, ``repair_rounds`` is the
last round the task ran and ``accepted`` says whether that round reached Graded
acceptance.

A task that stopped unaccepted says nothing about later rounds, so it must not
be counted as a failure there. Curves are therefore built with the
discrete-time Kaplan-Meier estimate: each round's acceptance rate is measured
only over the tasks that actually ran it. This assumes tasks that stopped early
were no harder than those that carried on; if hopeless tasks were abandoned
first, the later rounds look better than they are.

The recommended cap is the smallest one beyond which no observed larger cap
adds, on average per extra round, at least ``min_marginal_gain`` of acceptance.
Looking at every larger cap keeps a short plateau from hiding a later jump.
Cost is expressed only as expected repair rounds per task.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

PUBLIC_REPO = "public repo"
PRIVATE_REPO = "private repo"
VISIBILITIES: tuple[str, ...] = (PUBLIC_REPO, PRIVATE_REPO)
ALL_REPOS = "all repos"

DIMINISHING_RETURNS = "diminishing_returns"
FULLY_ACCEPTED = "fully_accepted"
STILL_CLIMBING = "still_climbing"
INSUFFICIENT_DATA = "insufficient_data"

DEFAULT_MIN_MARGINAL_GAIN = 0.02
DEFAULT_MIN_AT_RISK = 5
MAX_REPAIR_ROUNDS = 1000

_TOLERANCE = 1e-9


@dataclass(frozen=True)
class TaskHistory:
    """One task's run: the last repair round it ran and how that round ended."""

    task_id: str
    visibility: str
    repair_rounds: int
    accepted: bool

    def __post_init__(self) -> None:
        if not isinstance(self.task_id, str) or not self.task_id.strip():
            raise ValueError("task_id must be a non-empty string")
        if self.visibility not in VISIBILITIES:
            raise ValueError(f"visibility must be one of: {', '.join(VISIBILITIES)}")
        if type(self.repair_rounds) is not int or not 0 <= self.repair_rounds <= MAX_REPAIR_ROUNDS:
            raise ValueError(f"repair_rounds must be an integer from 0 to {MAX_REPAIR_ROUNDS}")
        if type(self.accepted) is not bool:
            raise ValueError("accepted must be true or false")


@dataclass(frozen=True)
class ParseResult:
    """Valid histories plus ``source:line: message`` errors for skipped lines."""

    histories: tuple[TaskHistory, ...]
    errors: tuple[str, ...]


@dataclass(frozen=True)
class CapResult:
    """What a repair round cap buys.

    ``marginal_gain`` is the acceptance added over the previous cap (for cap
    ``0``, the initial attempt's acceptance). ``expected_repair_rounds`` is the
    mean number of repair rounds run per task under this cap. ``at_risk`` and
    ``accepted`` are the observed counts for the round, or ``None`` when the
    curve was supplied directly.
    """

    cap: int
    acceptance_rate: float
    marginal_gain: float
    expected_repair_rounds: float
    at_risk: int | None = None
    accepted: int | None = None


@dataclass(frozen=True)
class CurveEvaluation:
    """Per-cap results and the recommended cap for one segment.

    ``recommended_cap`` is ``None`` only when there is no usable round at all.
    With status ``still_climbing`` or ``insufficient_data`` it is the largest
    observed cap and should be read as a lower bound, not a stopping point.
    """

    segment: str
    tasks: int | None
    caps: tuple[CapResult, ...]
    recommended_cap: int | None
    status: str

    def to_dict(self) -> dict[str, object]:
        return {
            "segment": self.segment,
            "tasks": self.tasks,
            "recommended_cap": self.recommended_cap,
            "status": self.status,
            "caps": [
                {
                    "cap": c.cap,
                    "acceptance_rate": round(c.acceptance_rate, 4),
                    "marginal_gain": round(c.marginal_gain, 4),
                    "expected_repair_rounds": round(c.expected_repair_rounds, 4),
                    "at_risk": c.at_risk,
                    "accepted": c.accepted,
                }
                for c in self.caps
            ],
        }


def parse_jsonl(text: str, source: str = "<string>") -> ParseResult:
    """Parse JSONL task histories, skipping and reporting invalid lines.

    Blank lines are ignored. A repeated ``task_id`` is reported and only its
    first record is kept.
    """
    histories: list[TaskHistory] = []
    errors: list[str] = []
    seen: set[str] = set()
    for line_no, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        where = f"{source}:{line_no}"
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            errors.append(f"{where}: invalid JSON: {exc.msg}")
            continue
        if not isinstance(record, dict):
            errors.append(f"{where}: record must be a JSON object")
            continue
        try:
            history = TaskHistory(
                task_id=record.get("task_id"),
                visibility=record.get("visibility"),
                repair_rounds=record.get("repair_rounds"),
                accepted=record.get("accepted"),
            )
        except ValueError as exc:
            errors.append(f"{where}: {exc}")
            continue
        if history.task_id in seen:
            errors.append(f"{where}: duplicate task_id")
            continue
        seen.add(history.task_id)
        histories.append(history)
    return ParseResult(tuple(histories), tuple(errors))


def evaluate_curve(
    cumulative: Sequence[float],
    min_marginal_gain: float = DEFAULT_MIN_MARGINAL_GAIN,
    segment: str = ALL_REPOS,
) -> CurveEvaluation:
    """Evaluate a cumulative acceptance curve indexed by repair round cap.

    Raises ``ValueError`` if a rate is outside ``[0, 1]`` or the curve falls.
    """
    _check_gain(min_marginal_gain)
    previous = 0.0
    for rate in cumulative:
        if not _is_number(rate) or not 0.0 <= rate <= 1.0:
            raise ValueError("acceptance rates must be numbers from 0 to 1")
        if rate < previous:
            raise ValueError("a cumulative acceptance curve cannot decrease")
        previous = rate
    return _evaluate(segment, None, list(cumulative), None, min_marginal_gain)


def evaluate_histories(
    histories: Iterable[TaskHistory],
    min_marginal_gain: float = DEFAULT_MIN_MARGINAL_GAIN,
    min_at_risk: int = DEFAULT_MIN_AT_RISK,
) -> tuple[CurveEvaluation, ...]:
    """Evaluate all repos, then public repo and private repo tasks separately.

    The curve stops before the first round run by fewer than ``min_at_risk``
    tasks, so thin evidence never drives a recommendation. Raises
    ``ValueError`` on a repeated ``task_id``.
    """
    _check_gain(min_marginal_gain)
    if type(min_at_risk) is not int or min_at_risk < 1:
        raise ValueError("min_at_risk must be a positive integer")
    items = list(histories)
    if len({h.task_id for h in items}) != len(items):
        raise ValueError("task_id values must be unique")

    evaluations = []
    for segment in (ALL_REPOS, *VISIBILITIES):
        members = [h for h in items if segment in (ALL_REPOS, h.visibility)]
        cumulative, counts = _build_curve(members, min_at_risk)
        evaluations.append(
            _evaluate(segment, len(members), cumulative, counts, min_marginal_gain)
        )
    return tuple(evaluations)


def render_markdown(evaluations: Iterable[CurveEvaluation]) -> str:
    """Render evaluations as signed Markdown suitable for sharing."""
    lines = ["# Repair round cap evaluation (Graded acceptance)"]
    for evaluation in evaluations:
        lines += ["", f"## {evaluation.segment}", ""]
        if evaluation.tasks is not None:
            lines.append(f"Tasks: {evaluation.tasks}")
        cap = evaluation.recommended_cap
        lines.append(f"Recommended cap: {'none' if cap is None else cap} ({evaluation.status})")
        if not evaluation.caps:
            continue
        lines += [
            "",
            "| Cap | Acceptance | Marginal gain | Expected repair rounds |",
            "| ---: | ---: | ---: | ---: |",
        ]
        for c in evaluation.caps:
            lines.append(
                f"| {c.cap} | {c.acceptance_rate:.1%} | {c.marginal_gain:.1%} "
                f"| {c.expected_repair_rounds:.2f} |"
            )
    lines += ["", "The Ormas team"]
    return "\n".join(lines) + "\n"


def _build_curve(
    histories: Sequence[TaskHistory], min_at_risk: int
) -> tuple[list[float], list[tuple[int, int]]]:
    """Return the Kaplan-Meier curve and ``(at_risk, accepted)`` per round."""
    cumulative: list[float] = []
    counts: list[tuple[int, int]] = []
    unaccepted = 1.0
    round_no = 0
    while True:
        at_risk = sum(1 for h in histories if h.repair_rounds >= round_no)
        if at_risk < min_at_risk:
            return cumulative, counts
        accepted = sum(1 for h in histories if h.accepted and h.repair_rounds == round_no)
        unaccepted *= (at_risk - accepted) / at_risk
        cumulative.append(1.0 - unaccepted)
        counts.append((at_risk, accepted))
        round_no += 1


def _evaluate(
    segment: str,
    tasks: int | None,
    cumulative: list[float],
    counts: list[tuple[int, int]] | None,
    min_marginal_gain: float,
) -> CurveEvaluation:
    caps: list[CapResult] = []
    expected_rounds = 0.0
    previous = 0.0
    for cap, rate in enumerate(cumulative):
        if cap:
            expected_rounds += 1.0 - previous
        at_risk, accepted = counts[cap] if counts is not None else (None, None)
        caps.append(CapResult(cap, rate, rate - previous, expected_rounds, at_risk, accepted))
        previous = rate

    recommended, status = _recommend(cumulative, min_marginal_gain)
    return CurveEvaluation(segment, tasks, tuple(caps), recommended, status)


def _recommend(cumulative: Sequence[float], min_marginal_gain: float) -> tuple[int | None, str]:
    if not cumulative:
        return None, INSUFFICIENT_DATA
    last = len(cumulative) - 1
    for cap, rate in enumerate(cumulative):
        if rate >= 1.0 - _TOLERANCE:
            # Nothing is left to repair, though an earlier cap may be enough.
            status = FULLY_ACCEPTED
        else:
            status = DIMINISHING_RETURNS
        worthwhile = any(
            (cumulative[later] - rate) / (later - cap) >= min_marginal_gain - _TOLERANCE
            for later in range(cap + 1, last + 1)
        )
        if not worthwhile and (cap < last or status == FULLY_ACCEPTED):
            return cap, status
    # No observed round shows the returns flattening out.
    return last, STILL_CLIMBING if last else INSUFFICIENT_DATA


def _check_gain(min_marginal_gain: float) -> None:
    if not _is_number(min_marginal_gain) or not 0.0 < min_marginal_gain <= 1.0:
        raise ValueError("min_marginal_gain must be greater than 0 and at most 1")


def _is_number(value: object) -> bool:
    return (
        isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
    )
