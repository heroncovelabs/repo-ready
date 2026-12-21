"""Unbiased pass@k estimators and Wilson intervals for binary acceptance outcomes.

Pure standard library and fully deterministic.  Each Graded task is sampled
``n`` times and every sample is either accepted (``True``) or rejected
(``False``).  :func:`pass_at_k` returns the unbiased estimator

    pass@k = 1 - C(n - c, k) / C(n, k)

for ``c`` accepted samples out of ``n``, computed with exact integer
arithmetic.  :func:`wilson_interval` returns the Wilson score confidence
interval for an acceptance rate.  :func:`summarize_outcomes` combines both over
many tasks from a public repo or a private repo, and :func:`render_summary`
formats the result as Markdown signed by "The Ormas team".
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from statistics import NormalDist

__all__ = [
    "VISIBILITY_LABELS",
    "PassAtKSummary",
    "pass_at_k",
    "render_summary",
    "summarize_outcomes",
    "wilson_interval",
]

VISIBILITY_LABELS = {"public": "public repo", "private": "private repo"}
SIGNATURE = "The Ormas team"


def _require_int(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    return value


def _require_confidence(confidence: object) -> float:
    if isinstance(confidence, bool) or not isinstance(confidence, (int, float)):
        raise TypeError("confidence must be a float")
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be strictly between 0 and 1")
    return float(confidence)


def pass_at_k(n: int, c: int, k: int) -> float:
    """Return the unbiased pass@k estimate for ``c`` accepted of ``n`` samples."""
    n = _require_int("n", n)
    c = _require_int("c", c)
    k = _require_int("k", k)
    if n < 1:
        raise ValueError("n must be at least 1")
    if not 0 <= c <= n:
        raise ValueError("c must be between 0 and n")
    if not 1 <= k <= n:
        raise ValueError("k must be between 1 and n")
    if n - c < k:
        return 1.0
    return float(1 - Fraction(math.comb(n - c, k), math.comb(n, k)))


def wilson_interval(
    successes: int, trials: int, confidence: float = 0.95
) -> tuple[float, float]:
    """Return the Wilson score interval ``(low, high)`` for an acceptance rate."""
    successes = _require_int("successes", successes)
    trials = _require_int("trials", trials)
    confidence = _require_confidence(confidence)
    if trials < 1:
        raise ValueError("trials must be at least 1")
    if not 0 <= successes <= trials:
        raise ValueError("successes must be between 0 and trials")
    z = NormalDist().inv_cdf(0.5 + confidence / 2.0)
    z2 = z * z
    p = successes / trials
    denominator = 1.0 + z2 / trials
    centre = (p + z2 / (2.0 * trials)) / denominator
    half_width = z * math.sqrt(p * (1.0 - p) / trials + z2 / (4.0 * trials * trials))
    half_width /= denominator
    low = 0.0 if successes == 0 else max(0.0, centre - half_width)
    high = 1.0 if successes == trials else min(1.0, centre + half_width)
    return (low, high)


@dataclass(frozen=True)
class PassAtKSummary:
    """Aggregate pass@k and acceptance-rate interval over Graded tasks."""

    visibility: str
    tasks: int
    samples: int
    accepted: int
    pass_at_k: dict[int, float]
    confidence: float
    acceptance_interval: tuple[float, float]

    @property
    def acceptance_rate(self) -> float:
        return self.accepted / self.samples


def _validate_outcomes(task_id: object, outcomes: object) -> list[bool]:
    if not isinstance(task_id, str) or not task_id:
        raise ValueError("task ids must be non-empty strings")
    if isinstance(outcomes, (str, bytes)) or not isinstance(outcomes, Sequence):
        raise TypeError(f"outcomes for {task_id!r} must be a sequence of bools")
    if not outcomes:
        raise ValueError(f"outcomes for {task_id!r} must not be empty")
    for outcome in outcomes:
        if not isinstance(outcome, bool):
            raise TypeError(f"outcomes for {task_id!r} must contain only bools")
    return list(outcomes)


def summarize_outcomes(
    outcomes: Mapping[str, Sequence[bool]],
    ks: Iterable[int] = (1,),
    *,
    visibility: str = "public",
    confidence: float = 0.95,
) -> PassAtKSummary:
    """Average per-task pass@k for each ``k`` and bound the pooled acceptance rate.

    ``outcomes`` maps a task id to its binary acceptance outcomes.  Every task
    must have at least ``max(ks)`` samples.  ``visibility`` is ``"public"`` or
    ``"private"``.
    """
    if visibility not in VISIBILITY_LABELS:
        raise ValueError("visibility must be 'public' or 'private'")
    confidence = _require_confidence(confidence)
    if not isinstance(outcomes, Mapping):
        raise TypeError("outcomes must be a mapping of task id to outcomes")
    if not outcomes:
        raise ValueError("outcomes must contain at least one task")
    k_values = sorted({_require_int("k", k) for k in ks})
    if not k_values:
        raise ValueError("ks must contain at least one value")
    if k_values[0] < 1:
        raise ValueError("every k must be at least 1")

    counts: list[tuple[int, int]] = []
    for task_id in sorted(outcomes):
        samples = _validate_outcomes(task_id, outcomes[task_id])
        if len(samples) < k_values[-1]:
            raise ValueError(
                f"task {task_id!r} has {len(samples)} samples, "
                f"fewer than k={k_values[-1]}"
            )
        counts.append((len(samples), sum(samples)))

    estimates = {
        k: math.fsum(pass_at_k(n, c, k) for n, c in counts) / len(counts)
        for k in k_values
    }
    total = sum(n for n, _ in counts)
    accepted = sum(c for _, c in counts)
    return PassAtKSummary(
        visibility=VISIBILITY_LABELS[visibility],
        tasks=len(counts),
        samples=total,
        accepted=accepted,
        pass_at_k=estimates,
        confidence=confidence,
        acceptance_interval=wilson_interval(accepted, total, confidence),
    )


def render_summary(summary: PassAtKSummary) -> str:
    """Render ``summary`` as a Markdown report signed by the Ormas team."""
    low, high = summary.acceptance_interval
    lines = [
        f"# Graded pass@k summary ({summary.visibility})",
        "",
        f"- Tasks: {summary.tasks}",
        f"- Samples: {summary.samples} ({summary.accepted} accepted)",
        f"- Acceptance rate: {summary.acceptance_rate:.4f} "
        f"({summary.confidence:.0%} Wilson interval {low:.4f}-{high:.4f})",
        "",
        "| k | pass@k |",
        "| --- | --- |",
    ]
    lines.extend(f"| {k} | {value:.4f} |" for k, value in summary.pass_at_k.items())
    lines.extend(["", f"-- {SIGNATURE}", ""])
    return "\n".join(lines)
