"""Verify and assign disjoint-path waves for swarm tasks.

Two tasks collide when they list the same normalized path.  Paths normalize
backslashes to forward slashes and drop leading ``./`` prefixes.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass


class WaveError(ValueError):
    """Raised for malformed tasks or paths."""


@dataclass(frozen=True)
class WaveTask:
    """A task and the paths it edits."""

    task_id: str
    paths: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.task_id, str) or not self.task_id.strip():
            raise WaveError("task_id must be a non-empty string")
        if isinstance(self.paths, str):
            raise WaveError(f"task {self.task_id!r}: paths must be a sequence of strings")
        try:
            paths = tuple(self.paths)
        except TypeError:
            raise WaveError(
                f"task {self.task_id!r}: paths must be a sequence of strings"
            ) from None
        object.__setattr__(self, "paths", paths)


@dataclass(frozen=True)
class WaveReport:
    """Result of :func:`verify_waves`; ``collisions`` holds sorted id pairs."""

    collisionCount: int
    collisions: tuple[tuple[str, str], ...]


def normalize_path(path: str) -> str:
    """Backslashes become ``/`` and leading ``./`` prefixes are dropped."""
    if not isinstance(path, str):
        raise WaveError(f"path must be a string, got {type(path).__name__}")
    text = path.strip().replace("\\", "/")
    while text.startswith("./"):
        text = text[2:]
    if not text:
        raise WaveError("path must be a non-empty string")
    return text


def _path_sets(tasks: Iterable[WaveTask]) -> list[tuple[str, frozenset[str]]]:
    result = []
    seen: set[str] = set()
    for task in tasks:
        if not isinstance(task, WaveTask):
            raise WaveError(f"expected WaveTask, got {type(task).__name__}")
        if task.task_id in seen:
            raise WaveError(f"duplicate task id: {task.task_id!r}")
        seen.add(task.task_id)
        result.append((task.task_id, frozenset(normalize_path(p) for p in task.paths)))
    return result


def verify_waves(tasks: Iterable[WaveTask]) -> WaveReport:
    """Report task pairs sharing at least one normalized path."""
    items = _path_sets(tasks)
    pairs = set()
    for index, (id_a, paths_a) in enumerate(items):
        for id_b, paths_b in items[index + 1 :]:
            if paths_a & paths_b:
                pairs.add(tuple(sorted((id_a, id_b))))
    ordered = tuple(sorted(pairs))
    return WaveReport(collisionCount=len(ordered), collisions=ordered)


def assign_waves(tasks: Iterable[WaveTask]) -> list[list[str]]:
    """Greedily place each task in the lowest wave sharing no path with it."""
    waves: list[list[str]] = []
    used: list[set[str]] = []
    for task_id, paths in _path_sets(tasks):
        for index, taken in enumerate(used):
            if not (taken & paths):
                break
        else:
            index = len(waves)
            waves.append([])
            used.append(set())
        waves[index].append(task_id)
        used[index] |= paths
    return waves
