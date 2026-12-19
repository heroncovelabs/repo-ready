"""Partition a modernization backlog into parallel execution waves.

A backlog is a sequence of items, each a mapping (for example parsed from JSON)
with the keys:

- ``id``: a non-empty, unique string;
- ``allowed_paths``: the repository paths the item may edit (at least one);
- ``depends_on`` (optional): ids of items that must finish first;
- ``priority`` (optional, default ``0``): higher priorities are scheduled first.

:func:`plan_upgrade_waves` returns an :class:`UpgradeWavePlan` whose waves
satisfy these guarantees:

* every item appears in exactly one wave,
* every item runs in a later wave than all of its dependencies,
* the ``allowed_paths`` of items sharing a wave are pairwise disjoint
  (overlap is decided by :func:`repo_ready.worktree_plan.paths_overlap`, so
  ancestor directories and glob patterns are treated conservatively), and
* no wave holds more than ``max_parallel`` items when a limit is given.

Items are placed greedily in dependency order, ties broken by descending
priority and then id, each into the earliest wave that respects the rules
above.  The plan depends only on the backlog contents, never on input order.
"""

from __future__ import annotations

import heapq
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

from .worktree_plan import TaskSpec, paths_overlap


@dataclass(frozen=True)
class BacklogItem:
    """A validated backlog item with normalized, sorted paths and dependencies."""

    id: str
    allowed_paths: tuple[str, ...]
    depends_on: tuple[str, ...] = ()
    priority: int = 0


@dataclass(frozen=True)
class UpgradeWave:
    """One set of items that can run in parallel, plus the paths they claim."""

    index: int
    item_ids: tuple[str, ...]
    allowed_paths: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "index": self.index,
            "item_ids": list(self.item_ids),
            "allowed_paths": list(self.allowed_paths),
        }


@dataclass(frozen=True)
class UpgradeWavePlan:
    """Ordered waves covering the whole backlog."""

    waves: tuple[UpgradeWave, ...]

    @property
    def item_count(self) -> int:
        return sum(len(wave.item_ids) for wave in self.waves)

    def wave_of(self, item_id: str) -> int:
        """Return the index of the wave holding ``item_id``; ``KeyError`` if absent."""
        for wave in self.waves:
            if item_id in wave.item_ids:
                return wave.index
        raise KeyError(item_id)

    def to_dict(self) -> dict[str, object]:
        return {
            "wave_count": len(self.waves),
            "item_count": self.item_count,
            "waves": [wave.to_dict() for wave in self.waves],
        }


def parse_backlog_item(raw: Mapping[str, object]) -> BacklogItem:
    """Validate and normalize one backlog mapping into a :class:`BacklogItem`.

    Raises ``TypeError`` for wrongly typed fields and ``ValueError`` for an
    empty id, missing or malformed ``allowed_paths``, or empty dependency ids.
    """
    if not isinstance(raw, Mapping):
        raise TypeError("backlog items must be mappings")
    item_id = raw.get("id")
    if not isinstance(item_id, str):
        raise TypeError("backlog item id must be a string")
    priority = raw.get("priority", 0)
    if isinstance(priority, bool) or not isinstance(priority, int):
        raise TypeError(f"item {item_id!r}: priority must be an integer")
    spec = TaskSpec(item_id, raw.get("allowed_paths", ()), raw.get("depends_on", ()))
    if not spec.allowed_paths:
        raise ValueError(f"item {item_id!r}: allowed_paths must not be empty")
    if item_id in spec.depends_on:
        raise ValueError(f"item {item_id!r} depends on itself")
    return BacklogItem(spec.id, spec.allowed_paths, spec.depends_on, priority)


def plan_upgrade_waves(
    backlog: Iterable[Mapping[str, object] | BacklogItem],
    *,
    max_parallel: int | None = None,
) -> UpgradeWavePlan:
    """Partition ``backlog`` into waves with pairwise-disjoint ``allowed_paths``.

    Items may be raw mappings or :class:`BacklogItem` instances.  An empty
    backlog yields a plan with no waves.  Raises ``TypeError`` for malformed
    input or a non-integer ``max_parallel`` and ``ValueError`` for
    ``max_parallel < 1``, duplicate ids, unknown dependencies, or cycles.
    """
    if max_parallel is not None:
        if isinstance(max_parallel, bool) or not isinstance(max_parallel, int):
            raise TypeError("max_parallel must be an integer or None")
        if max_parallel < 1:
            raise ValueError("max_parallel must be at least 1")
    if isinstance(backlog, (str, bytes, Mapping)):
        raise TypeError("backlog must be an iterable of items")

    by_id: dict[str, BacklogItem] = {}
    for raw in backlog:
        item = raw if isinstance(raw, BacklogItem) else parse_backlog_item(raw)
        if item.id in by_id:
            raise ValueError(f"duplicate backlog item id: {item.id!r}")
        by_id[item.id] = item
    for item in by_id.values():
        for dep in item.depends_on:
            if dep not in by_id:
                raise ValueError(f"item {item.id!r} depends on unknown item {dep!r}")

    waves: list[list[BacklogItem]] = []
    wave_of: dict[str, int] = {}
    for item in _schedule_order(by_id):
        index = max((wave_of[dep] + 1 for dep in item.depends_on), default=0)
        while index < len(waves) and not _fits(item, waves[index], max_parallel):
            index += 1
        if index == len(waves):
            waves.append([])
        waves[index].append(item)
        wave_of[item.id] = index

    return UpgradeWavePlan(
        tuple(
            UpgradeWave(
                index=index,
                item_ids=tuple(sorted(item.id for item in wave)),
                allowed_paths=tuple(sorted({p for item in wave for p in item.allowed_paths})),
            )
            for index, wave in enumerate(waves)
        )
    )


def _fits(item: BacklogItem, wave: list[BacklogItem], max_parallel: int | None) -> bool:
    if max_parallel is not None and len(wave) >= max_parallel:
        return False
    return not any(
        paths_overlap(mine, theirs)
        for other in wave
        for mine in item.allowed_paths
        for theirs in other.allowed_paths
    )


def _schedule_order(by_id: dict[str, BacklogItem]) -> list[BacklogItem]:
    """Topologically order items, preferring higher priority, then lower id.

    Raises ``ValueError`` naming the blocked items if dependencies form a cycle.
    """
    dependents: dict[str, list[str]] = {item_id: [] for item_id in by_id}
    pending = {item_id: len(item.depends_on) for item_id, item in by_id.items()}
    for item in by_id.values():
        for dep in item.depends_on:
            dependents[dep].append(item.id)

    ready = [(-item.priority, item.id) for item in by_id.values() if not item.depends_on]
    heapq.heapify(ready)
    order: list[BacklogItem] = []
    while ready:
        _, item_id = heapq.heappop(ready)
        order.append(by_id[item_id])
        for dependent in dependents[item_id]:
            pending[dependent] -= 1
            if pending[dependent] == 0:
                heapq.heappush(ready, (-by_id[dependent].priority, dependent))
    if len(order) != len(by_id):
        stuck = sorted(set(by_id) - {item.id for item in order})
        raise ValueError(f"dependency cycle blocks items: {', '.join(stuck)}")
    return order
