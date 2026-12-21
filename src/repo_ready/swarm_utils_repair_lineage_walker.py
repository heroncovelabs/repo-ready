"""Reconstruct repair job lineages and their cumulative cost.

When a Graded job in a public repo or private repo fails its acceptance
check, a repair job is spawned with the failed job as its parent; that repair
job may fail and spawn another, and so on.  A :class:`RepairJob` records one
link: its ``job_id``, the ``parent_id`` it repairs (``None`` for an original
job), the ``wall_time_s`` it consumed and the number of ``attempts`` it made.

:func:`trace_lineage` returns the parent-to-child chain from the original job
down to a given job, and :func:`walk_repair_lineages` returns one chain per
leaf job (a job nothing repairs).  Each :class:`RepairLineage` carries the
cumulative wall time and attempts along its chain.  Unknown parents, duplicate
ids and parent cycles raise :class:`RepairLineageError`.  Results depend only
on the job records, never on input order.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass


class RepairLineageError(ValueError):
    """Raised for malformed repair jobs or inconsistent lineages."""


@dataclass(frozen=True)
class RepairJob:
    """One job in a repair lineage.

    ``parent_id`` is ``None`` for an original job.  ``wall_time_s`` must be a
    finite, non-negative number and ``attempts`` a positive integer.
    """

    job_id: str
    parent_id: str | None
    wall_time_s: float
    attempts: int = 1

    def __post_init__(self) -> None:
        if not isinstance(self.job_id, str) or not self.job_id.strip():
            raise RepairLineageError("job_id must be a non-empty string")
        if self.parent_id is not None:
            if not isinstance(self.parent_id, str) or not self.parent_id.strip():
                raise RepairLineageError(
                    f"job {self.job_id!r}: parent_id must be None or a non-empty string"
                )
            if self.parent_id == self.job_id:
                raise RepairLineageError(f"job {self.job_id!r}: job cannot repair itself")
        if (
            isinstance(self.wall_time_s, bool)
            or not isinstance(self.wall_time_s, (int, float))
            or not math.isfinite(self.wall_time_s)
            or self.wall_time_s < 0
        ):
            raise RepairLineageError(
                f"job {self.job_id!r}: wall_time_s must be a finite non-negative number"
            )
        if (
            isinstance(self.attempts, bool)
            or not isinstance(self.attempts, int)
            or self.attempts < 1
        ):
            raise RepairLineageError(
                f"job {self.job_id!r}: attempts must be a positive integer"
            )
        object.__setattr__(self, "wall_time_s", float(self.wall_time_s))


@dataclass(frozen=True)
class RepairLineage:
    """A parent-to-child chain of repair jobs and its cumulative totals."""

    job_ids: tuple[str, ...]
    wall_time_s: float
    attempts: int

    @property
    def root_id(self) -> str:
        return self.job_ids[0]

    @property
    def leaf_id(self) -> str:
        return self.job_ids[-1]

    @property
    def repair_count(self) -> int:
        """Number of repair jobs after the original job."""
        return len(self.job_ids) - 1

    def to_dict(self) -> dict[str, object]:
        return {
            "attempts": self.attempts,
            "job_ids": list(self.job_ids),
            "leaf_id": self.leaf_id,
            "repair_count": self.repair_count,
            "root_id": self.root_id,
            "wall_time_s": self.wall_time_s,
        }


def index_repair_jobs(jobs: Iterable[RepairJob]) -> dict[str, RepairJob]:
    """Return ``jobs`` keyed by ``job_id`` after validating their lineage.

    Raises :class:`RepairLineageError` for non-:class:`RepairJob` items,
    duplicate ids, parents missing from ``jobs`` and parent cycles.
    """
    index: dict[str, RepairJob] = {}
    for job in jobs:
        if not isinstance(job, RepairJob):
            raise RepairLineageError(f"expected RepairJob, got {type(job).__name__}")
        if job.job_id in index:
            raise RepairLineageError(f"duplicate job id: {job.job_id!r}")
        index[job.job_id] = job

    for job_id in sorted(index):
        parent_id = index[job_id].parent_id
        if parent_id is not None and parent_id not in index:
            raise RepairLineageError(f"job {job_id!r}: unknown parent {parent_id!r}")

    rooted: set[str] = set()
    for job_id in sorted(index):
        path: list[str] = []
        on_path: set[str] = set()
        current: str | None = job_id
        while current is not None and current not in rooted:
            if current in on_path:
                cycle = " -> ".join(path[path.index(current):] + [current])
                raise RepairLineageError(f"repair lineage cycle: {cycle}")
            path.append(current)
            on_path.add(current)
            current = index[current].parent_id
        rooted.update(path)
    return index


def trace_lineage(jobs: Iterable[RepairJob], job_id: str) -> RepairLineage:
    """Return the chain from the original job down to ``job_id``."""
    index = index_repair_jobs(jobs)
    if job_id not in index:
        raise RepairLineageError(f"unknown job id: {job_id!r}")
    return _lineage(index, job_id)


def walk_repair_lineages(jobs: Iterable[RepairJob]) -> tuple[RepairLineage, ...]:
    """Return one lineage per leaf job, sorted by ``job_ids``."""
    index = index_repair_jobs(jobs)
    parents = {job.parent_id for job in index.values()}
    leaves = [job_id for job_id in index if job_id not in parents]
    lineages = (_lineage(index, leaf) for leaf in leaves)
    return tuple(sorted(lineages, key=lambda lineage: lineage.job_ids))


def _lineage(index: dict[str, RepairJob], job_id: str) -> RepairLineage:
    chain: list[RepairJob] = []
    current: str | None = job_id
    while current is not None:
        job = index[current]
        chain.append(job)
        current = job.parent_id
    chain.reverse()
    return RepairLineage(
        job_ids=tuple(job.job_id for job in chain),
        wall_time_s=math.fsum(job.wall_time_s for job in chain),
        attempts=sum(job.attempts for job in chain),
    )
