"""Evaluate job turnaround times against batch and interactive latency targets.

A :class:`JobSample` records one finished job: its identifier, the queue it
belongs to (``"batch"`` or ``"interactive"``), its turnaround time in seconds
and the repository scope it ran against (``"public repo"``, ``"private repo"``
or ``"Graded"``).  :func:`evaluate_sla_windows` compares every sample with the
latency target of its queue and returns an :class:`SlaWindowReport` with

* the per-queue :class:`WindowSummary` (count, breaches, worst turnaround,
  mean turnaround and the share of jobs inside the target),
* the sorted :class:`SlaBreach` entries, worst overrun first, and
* the overall pass/fail verdict: a report passes only when no job breached
  its target.

Targets are plain latency budgets in seconds.  The evaluator is pure and
deterministic: the same samples always produce the same report, independent
of input order, and no clock, randomness or I/O is involved.

Example::

    report = evaluate_sla_windows(
        [
            JobSample("job-1", "interactive", 1.5, "public repo"),
            JobSample("job-2", "batch", 900.0, "private repo"),
        ],
        targets={"interactive": 2.0, "batch": 600.0},
    )
    report.passed  # False: the batch job overran its 600s target
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

BATCH = "batch"
INTERACTIVE = "interactive"
QUEUES: tuple[str, ...] = (BATCH, INTERACTIVE)

PUBLIC_REPO = "public repo"
PRIVATE_REPO = "private repo"
GRADED = "Graded"
SCOPES: tuple[str, ...] = (PUBLIC_REPO, PRIVATE_REPO, GRADED)

DEFAULT_TARGETS: dict[str, float] = {BATCH: 600.0, INTERACTIVE: 2.0}


class SlaWindowError(ValueError):
    """Raised for malformed samples, targets or options."""


@dataclass(frozen=True)
class JobSample:
    """One finished job and the latency it took to turn around.

    ``queue`` must be ``"batch"`` or ``"interactive"`` and ``scope`` must be
    ``"public repo"``, ``"private repo"`` or ``"Graded"``.  ``turnaround_s``
    must be a finite, non-negative number of seconds.  Invalid values raise
    :class:`SlaWindowError`.
    """

    job_id: str
    queue: str
    turnaround_s: float
    scope: str = PUBLIC_REPO

    def __post_init__(self) -> None:
        if not isinstance(self.job_id, str) or not self.job_id.strip():
            raise SlaWindowError("job_id must be a non-empty string")
        if not isinstance(self.queue, str) or self.queue not in QUEUES:
            raise SlaWindowError(
                f"job {self.job_id!r}: queue must be one of {', '.join(QUEUES)}"
            )
        if not isinstance(self.scope, str) or self.scope not in SCOPES:
            raise SlaWindowError(
                f"job {self.job_id!r}: scope must be one of {', '.join(SCOPES)}"
            )
        if isinstance(self.turnaround_s, bool) or not isinstance(
            self.turnaround_s, (int, float)
        ):
            raise SlaWindowError(f"job {self.job_id!r}: turnaround_s must be a number")
        if not math.isfinite(self.turnaround_s) or self.turnaround_s < 0:
            raise SlaWindowError(
                f"job {self.job_id!r}: turnaround_s must be finite and non-negative"
            )
        object.__setattr__(self, "turnaround_s", float(self.turnaround_s))


@dataclass(frozen=True)
class SlaBreach:
    """A job whose turnaround exceeded the target of its queue."""

    job_id: str
    queue: str
    scope: str
    turnaround_s: float
    target_s: float

    @property
    def overrun_s(self) -> float:
        """Seconds by which the job exceeded its target (always positive)."""
        return self.turnaround_s - self.target_s

    def describe(self) -> str:
        return (
            f"{self.job_id} ({self.queue}, {self.scope}) took "
            f"{self.turnaround_s:.3f}s against a {self.target_s:.3f}s target"
            f" (+{self.overrun_s:.3f}s)"
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "job_id": self.job_id,
            "queue": self.queue,
            "scope": self.scope,
            "turnaround_s": self.turnaround_s,
            "target_s": self.target_s,
            "overrun_s": self.overrun_s,
        }


@dataclass(frozen=True)
class WindowSummary:
    """Aggregate latency statistics for one queue."""

    queue: str
    target_s: float
    job_count: int
    breach_count: int
    worst_s: float
    mean_s: float
    within_target_ratio: float

    @property
    def passed(self) -> bool:
        """True when no job in this queue breached its target."""
        return self.breach_count == 0

    def to_dict(self) -> dict[str, object]:
        return {
            "queue": self.queue,
            "target_s": self.target_s,
            "job_count": self.job_count,
            "breach_count": self.breach_count,
            "worst_s": self.worst_s,
            "mean_s": self.mean_s,
            "within_target_ratio": self.within_target_ratio,
            "passed": self.passed,
        }


@dataclass(frozen=True)
class SlaWindowReport:
    """Verdict for a set of jobs evaluated against their latency targets."""

    passed: bool
    job_count: int
    breach_count: int
    targets: tuple[tuple[str, float], ...]
    summaries: tuple[WindowSummary, ...]
    breaches: tuple[SlaBreach, ...]

    def summary_for(self, queue: str) -> WindowSummary | None:
        """Return the summary for ``queue``, or ``None`` when it had no jobs."""
        for summary in self.summaries:
            if summary.queue == queue:
                return summary
        return None

    def to_dict(self) -> dict[str, object]:
        return {
            "passed": self.passed,
            "job_count": self.job_count,
            "breach_count": self.breach_count,
            "targets": dict(self.targets),
            "summaries": [summary.to_dict() for summary in self.summaries],
            "breaches": [breach.to_dict() for breach in self.breaches],
        }

    def render_text(self) -> str:
        """Return a short deterministic plain-text report."""
        lines = [
            "SLA window evaluation",
            f"jobs: {self.job_count}  breaches: {self.breach_count}  "
            f"verdict: {'pass' if self.passed else 'fail'}",
        ]
        for summary in self.summaries:
            lines.append(
                f"  {summary.queue}: {summary.job_count} job(s), "
                f"target {summary.target_s:.3f}s, worst {summary.worst_s:.3f}s, "
                f"mean {summary.mean_s:.3f}s, "
                f"within target {summary.within_target_ratio:.0%}"
            )
        for breach in self.breaches:
            lines.append(f"  breach: {breach.describe()}")
        lines.append("-- The Ormas team")
        return "\n".join(lines)


def evaluate_sla_windows(
    samples: Iterable[JobSample],
    targets: Mapping[str, float] | None = None,
) -> SlaWindowReport:
    """Evaluate ``samples`` against per-queue latency ``targets``.

    ``targets`` maps queue names to latency budgets in seconds; it defaults to
    :data:`DEFAULT_TARGETS` and may omit a queue that has no samples.  A job
    breaches its target when its turnaround is strictly greater than the
    target, so a job finishing exactly on target passes.

    Raises :class:`SlaWindowError` for non-:class:`JobSample` items, duplicate
    job ids, unknown or missing queue targets, and non-finite or negative
    targets.
    """
    resolved = _resolve_targets(targets)
    ordered = _index_samples(samples)
    for sample in ordered:
        if sample.queue not in resolved:
            raise SlaWindowError(f"no latency target configured for queue {sample.queue!r}")

    breaches: list[SlaBreach] = []
    by_queue: dict[str, list[JobSample]] = {}
    for sample in ordered:
        by_queue.setdefault(sample.queue, []).append(sample)
        target = resolved[sample.queue]
        if sample.turnaround_s > target:
            breaches.append(
                SlaBreach(
                    job_id=sample.job_id,
                    queue=sample.queue,
                    scope=sample.scope,
                    turnaround_s=sample.turnaround_s,
                    target_s=target,
                )
            )

    summaries = tuple(
        _summarize(queue, resolved[queue], by_queue[queue]) for queue in QUEUES if queue in by_queue
    )
    # Worst overrun first, then slowest job, then queue and id for stability.
    breaches.sort(key=lambda b: (-b.overrun_s, -b.turnaround_s, b.queue, b.job_id))
    return SlaWindowReport(
        passed=not breaches,
        job_count=len(ordered),
        breach_count=len(breaches),
        targets=tuple((queue, resolved[queue]) for queue in QUEUES if queue in resolved),
        summaries=summaries,
        breaches=tuple(breaches),
    )


def _summarize(queue: str, target: float, samples: list[JobSample]) -> WindowSummary:
    turnarounds = [sample.turnaround_s for sample in samples]
    within = sum(1 for value in turnarounds if value <= target)
    return WindowSummary(
        queue=queue,
        target_s=target,
        job_count=len(turnarounds),
        breach_count=len(turnarounds) - within,
        worst_s=max(turnarounds),
        mean_s=math.fsum(turnarounds) / len(turnarounds),
        within_target_ratio=within / len(turnarounds),
    )


def _resolve_targets(targets: Mapping[str, float] | None) -> dict[str, float]:
    if targets is None:
        return dict(DEFAULT_TARGETS)
    if not isinstance(targets, Mapping):
        raise SlaWindowError("targets must be a mapping of queue name to seconds")
    resolved: dict[str, float] = {}
    for queue, value in targets.items():
        if not isinstance(queue, str) or queue not in QUEUES:
            raise SlaWindowError(f"unknown queue in targets: {queue!r}")
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise SlaWindowError(f"target for queue {queue!r} must be a number")
        if not math.isfinite(value) or value < 0:
            raise SlaWindowError(
                f"target for queue {queue!r} must be finite and non-negative"
            )
        resolved[queue] = float(value)
    return resolved


def _index_samples(samples: Iterable[JobSample]) -> list[JobSample]:
    if isinstance(samples, (str, bytes)) or not isinstance(samples, Iterable):
        raise SlaWindowError("samples must be an iterable of JobSample")
    by_id: dict[str, JobSample] = {}
    for sample in samples:
        if not isinstance(sample, JobSample):
            raise SlaWindowError(f"expected JobSample, got {type(sample).__name__}")
        if sample.job_id in by_id:
            raise SlaWindowError(f"duplicate job id: {sample.job_id!r}")
        by_id[sample.job_id] = sample
    return [by_id[job_id] for job_id in sorted(by_id)]
