"""Deterministic stratified sampling of Graded evaluation tasks.

Tasks from a public repo or a private repo are ordered inside each stratum by
a SHA-256 key derived from ``(seed, stratum, task_id)``.  No random number
generator is used, so there is no state to drift: the same seed and the same
tasks always yield the same sample, regardless of input order or of which
other strata are present.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

REPO_KINDS = ("public repo", "private repo")
_SEP = b"\x1f"


class SamplerError(ValueError):
    """Raised for invalid sampler input."""


@dataclass(frozen=True)
class Task:
    """A Graded task belonging to a stratum, from a public or private repo."""

    task_id: str
    stratum: str
    repo_kind: str = "public repo"


def _check_text(value: object, name: str) -> str:
    if not isinstance(value, str) or not value:
        raise SamplerError(f"{name} must be a non-empty string")
    return value


def _check_seed(seed: object) -> str:
    if isinstance(seed, bool) or not isinstance(seed, (str, int)):
        raise SamplerError("seed must be a string or an integer")
    return str(seed)


def _check_count(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise SamplerError(f"{name} must be a non-negative integer")
    return value


def sort_key(seed: str | int, stratum: str, task_id: str) -> str:
    """Return the SHA-256 hex digest that orders a task within its stratum."""
    parts = (_check_seed(seed), _check_text(stratum, "stratum"), _check_text(task_id, "task_id"))
    return hashlib.sha256(_SEP.join(p.encode("utf-8") for p in parts)).hexdigest()


def _validate(tasks: Iterable[Task]) -> dict[str, list[Task]]:
    strata: dict[str, list[Task]] = {}
    seen: set[tuple[str, str]] = set()
    for task in tasks:
        if not isinstance(task, Task):
            raise SamplerError("tasks must be Task instances")
        _check_text(task.task_id, "task_id")
        _check_text(task.stratum, "stratum")
        if task.repo_kind not in REPO_KINDS:
            raise SamplerError(f"repo_kind must be one of {REPO_KINDS}")
        ident = (task.stratum, task.task_id)
        if ident in seen:
            raise SamplerError(f"duplicate task {task.task_id!r} in stratum {task.stratum!r}")
        seen.add(ident)
        strata.setdefault(task.stratum, []).append(task)
    return strata


def _order(seed: str | int, stratum: str, tasks: list[Task]) -> list[Task]:
    return sorted(tasks, key=lambda t: (sort_key(seed, stratum, t.task_id), t.task_id))


def stratified_sample(
    tasks: Iterable[Task],
    per_stratum: int | Mapping[str, int],
    seed: str | int,
) -> tuple[Task, ...]:
    """Take the first ``per_stratum`` tasks of each stratum in keyed order.

    ``per_stratum`` is a single count or a mapping of stratum to count.  A
    mapping must name only known strata; unnamed strata contribute nothing.
    Asking for more than a stratum holds raises :class:`SamplerError`.
    The result is grouped by stratum name, then keyed order.
    """
    _check_seed(seed)
    strata = _validate(tasks)
    if isinstance(per_stratum, Mapping):
        quotas = {k: _check_count(v, f"quota for {k!r}") for k, v in per_stratum.items()}
        unknown = sorted(set(quotas) - set(strata))
        if unknown:
            raise SamplerError(f"unknown strata: {unknown}")
    else:
        count = _check_count(per_stratum, "per_stratum")
        quotas = {name: count for name in strata}
    out: list[Task] = []
    for name in sorted(quotas):
        need = quotas[name]
        if need > len(strata[name]):
            raise SamplerError(
                f"stratum {name!r} has {len(strata[name])} tasks, requested {need}"
            )
        out.extend(_order(seed, name, strata[name])[:need])
    return tuple(out)


def proportional_quotas(sizes: Mapping[str, int], total: int) -> dict[str, int]:
    """Split ``total`` across strata by size using largest remainders.

    Ties on the remainder go to the stratum name that sorts first.
    """
    total = _check_count(total, "total")
    clean = {_check_text(k, "stratum"): _check_count(v, "size") for k, v in sizes.items()}
    population = sum(clean.values())
    if total > population:
        raise SamplerError(f"total {total} exceeds population {population}")
    if population == 0:
        return {k: 0 for k in sorted(clean)}
    quotas = {k: v * total // population for k, v in clean.items()}
    left = total - sum(quotas.values())
    by_remainder = sorted(clean, key=lambda k: (-(clean[k] * total % population), k))
    for name in by_remainder[:left]:
        quotas[name] += 1
    return {k: quotas[k] for k in sorted(quotas)}


def proportional_sample(tasks: Iterable[Task], total: int, seed: str | int) -> tuple[Task, ...]:
    """Draw ``total`` tasks with per-stratum counts proportional to size."""
    task_list = list(tasks)
    strata = _validate(task_list)
    quotas = proportional_quotas({k: len(v) for k, v in strata.items()}, total)
    return stratified_sample(task_list, quotas, seed)
