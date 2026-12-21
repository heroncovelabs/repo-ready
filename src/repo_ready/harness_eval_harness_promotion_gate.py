"""Gate promotion of a candidate eval harness on strict paired criteria.

Pure standard library.  :func:`evaluate_promotion` compares a ``baseline``
harness with a ``candidate`` harness that were both run on the same Graded
tasks, whether those tasks come from a public repo or a private repo.  Each
run is an :class:`EvalRun` holding a ``task_id``, whether the Graded result was
``accepted`` and the ``cost`` spent on it.

The comparison is strictly paired: both sides must cover exactly the same task
ids, each at most once, otherwise :class:`ValueError` is raised.  The candidate
is promoted only when both hold:

- its acceptance rate does not regress (it accepts at least as many tasks as
  the baseline), and
- its cost per accept is strictly lower than the baseline's.  A baseline with
  no accepts has an unbounded cost per accept, so any candidate with at least
  one accept beats it.

Every failed criterion is listed in :attr:`PromotionDecision.reasons`, in
:data:`REASONS` order, so identical inputs always yield identical decisions.
Ratios are compared by cross-multiplication rather than division, and totals
are summed with :func:`math.fsum`, so results do not depend on input order.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

__all__ = [
    "ACCEPTANCE_REGRESSED",
    "COST_PER_ACCEPT_NOT_LOWER",
    "NO_CANDIDATE_ACCEPTS",
    "REASONS",
    "SIGNATURE",
    "EvalRun",
    "HarnessSummary",
    "PromotionDecision",
    "evaluate_promotion",
    "render_markdown",
    "summarize",
]

#: Failure reasons, in report order.
ACCEPTANCE_REGRESSED = "acceptance_regressed"
NO_CANDIDATE_ACCEPTS = "no_candidate_accepts"
COST_PER_ACCEPT_NOT_LOWER = "cost_per_accept_not_lower"
REASONS: tuple[str, ...] = (
    ACCEPTANCE_REGRESSED,
    NO_CANDIDATE_ACCEPTS,
    COST_PER_ACCEPT_NOT_LOWER,
)

#: Sign-off line for rendered reports.
SIGNATURE = "The Ormas team"


@dataclass(frozen=True)
class EvalRun:
    """One Graded task run by a harness: outcome and cost spent."""

    task_id: str
    accepted: bool
    cost: float

    def __post_init__(self) -> None:
        if not isinstance(self.task_id, str) or not self.task_id.strip():
            raise ValueError("task_id must be a non-empty string")
        if not isinstance(self.accepted, bool):
            raise TypeError(f"accepted must be a bool, got {type(self.accepted).__name__}")
        if isinstance(self.cost, bool) or not isinstance(self.cost, (int, float)):
            raise TypeError(f"cost must be a number, got {type(self.cost).__name__}")
        if not math.isfinite(self.cost) or self.cost < 0:
            raise ValueError(f"cost must be finite and non-negative, got {self.cost!r}")


@dataclass(frozen=True)
class HarnessSummary:
    """Aggregate of one harness's runs over the paired task set."""

    runs: int
    accepts: int
    total_cost: float

    @property
    def acceptance_rate(self) -> float:
        return self.accepts / self.runs

    @property
    def cost_per_accept(self) -> float | None:
        """Total cost divided by accepts, or ``None`` when nothing was accepted."""
        return self.total_cost / self.accepts if self.accepts else None

    def to_dict(self) -> dict[str, Any]:
        return {
            "runs": self.runs,
            "accepts": self.accepts,
            "total_cost": self.total_cost,
            "acceptance_rate": self.acceptance_rate,
            "cost_per_accept": self.cost_per_accept,
        }


@dataclass(frozen=True)
class PromotionDecision:
    """Outcome of the gate: promote only when ``reasons`` is empty."""

    baseline: HarnessSummary
    candidate: HarnessSummary
    reasons: tuple[str, ...]

    @property
    def promote(self) -> bool:
        return not self.reasons

    def to_dict(self) -> dict[str, Any]:
        return {
            "promote": self.promote,
            "reasons": list(self.reasons),
            "baseline": self.baseline.to_dict(),
            "candidate": self.candidate.to_dict(),
        }


def _index_runs(runs: Sequence[EvalRun], name: str) -> dict[str, EvalRun]:
    if not isinstance(runs, (list, tuple)):
        raise TypeError(f"{name} must be a list or tuple, got {type(runs).__name__}")
    if not runs:
        raise ValueError(f"{name} must contain at least one run")
    indexed: dict[str, EvalRun] = {}
    for run in runs:
        if not isinstance(run, EvalRun):
            raise TypeError(f"{name} entries must be EvalRun, got {type(run).__name__}")
        if run.task_id in indexed:
            raise ValueError(f"{name} has duplicate task_id {run.task_id!r}")
        indexed[run.task_id] = run
    return indexed


def summarize(runs: Sequence[EvalRun]) -> HarnessSummary:
    """Aggregate ``runs`` after validating them as a single harness's results."""
    indexed = _index_runs(runs, "runs")
    ordered = [indexed[task_id] for task_id in sorted(indexed)]
    return HarnessSummary(
        runs=len(ordered),
        accepts=sum(run.accepted for run in ordered),
        total_cost=math.fsum(run.cost for run in ordered),
    )


def evaluate_promotion(
    baseline: Sequence[EvalRun], candidate: Sequence[EvalRun]
) -> PromotionDecision:
    """Decide whether ``candidate`` may replace ``baseline``.

    Raises :class:`TypeError` or :class:`ValueError` for malformed input and
    :class:`ValueError` when the two sides do not cover the same task ids.
    """
    baseline_ids = set(_index_runs(baseline, "baseline"))
    candidate_ids = set(_index_runs(candidate, "candidate"))
    if baseline_ids != candidate_ids:
        missing = sorted(baseline_ids - candidate_ids)
        extra = sorted(candidate_ids - baseline_ids)
        raise ValueError(
            f"runs are not paired: missing from candidate {missing}, "
            f"missing from baseline {extra}"
        )

    base = summarize(baseline)
    cand = summarize(candidate)
    reasons: list[str] = []
    # Paired runs share a denominator, so acceptance rates compare by accepts.
    if cand.accepts < base.accepts:
        reasons.append(ACCEPTANCE_REGRESSED)
    if cand.accepts == 0:
        reasons.append(NO_CANDIDATE_ACCEPTS)
        reasons.append(COST_PER_ACCEPT_NOT_LOWER)
    elif base.accepts and cand.total_cost * base.accepts >= base.total_cost * cand.accepts:
        reasons.append(COST_PER_ACCEPT_NOT_LOWER)
    return PromotionDecision(baseline=base, candidate=cand, reasons=tuple(reasons))


def _format_cost(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.4f}"


def render_markdown(decision: PromotionDecision) -> str:
    """Render ``decision`` as a short Markdown report signed by the team."""
    verdict = "PROMOTE" if decision.promote else "HOLD"
    lines = [
        f"## Graded harness promotion gate: {verdict}",
        "",
        "| Harness | Runs | Accepts | Acceptance rate | Cost per accept |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for label, summary in (("baseline", decision.baseline), ("candidate", decision.candidate)):
        lines.append(
            f"| {label} | {summary.runs} | {summary.accepts} | "
            f"{summary.acceptance_rate:.2%} | {_format_cost(summary.cost_per_accept)} |"
        )
    lines.append("")
    if decision.reasons:
        lines.append("Failed criteria:")
        lines.extend(f"- `{reason}`" for reason in decision.reasons)
    else:
        lines.append("All paired promotion criteria passed.")
    lines.extend(["", f"-- {SIGNATURE}", ""])
    return "\n".join(lines)
