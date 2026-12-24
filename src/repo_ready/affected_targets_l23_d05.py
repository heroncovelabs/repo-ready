"""Map parsed diff changes to affected build targets and a minimal test plan.

A :class:`Target` owns files through glob patterns and depends on other
targets.  :class:`TargetGraph` validates the graph (unknown dependencies are
rejected, cycles are tolerated) and answers which targets a change touches:

- *direct* targets own one of the changed paths (both sides of a rename and
  the old path of a deletion count);
- *transitive* targets depend, directly or through others, on a direct one;
- a change matching a *root-invalidation* glob (global lockfiles, build
  configs, ...) affects every target.

``plan_test_batches`` packs the affected targets' test commands into batches
whose total weight stays under a budget, using first-fit decreasing on
``(weight desc, name)`` so the plan depends only on its input.

Glob syntax: ``*`` and ``?`` match within one path segment, ``**`` matches
any number of whole segments, ``[...]`` is a character class.  A pattern
without ``/`` matches the basename at any depth.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import lru_cache

from repo_ready.diff_hunk_parser_l23_d05 import (
    FileChange,
    PathTraversalError,
    parse_unified_diff,
    validate_path,
)

__all__ = [
    "AffectedResult",
    "DEFAULT_ROOT_INVALIDATION_GLOBS",
    "PathTraversalError",
    "Target",
    "TargetGraph",
    "TargetGraphError",
    "TestBatch",
    "affected_from_diff",
    "compute_affected",
    "glob_match",
    "plan_test_batches",
]

DEFAULT_ROOT_INVALIDATION_GLOBS: tuple[str, ...] = (
    "requirements.lock",
    "requirements*.txt",
    "poetry.lock",
    "Pipfile.lock",
    "uv.lock",
    "package-lock.json",
    "yarn.lock",
    "pnpm-lock.yaml",
    "Cargo.lock",
    "go.sum",
    "/pyproject.toml",
    "/setup.cfg",
    "/setup.py",
    "/tox.ini",
    "/conftest.py",
    "/Makefile",
    "/WORKSPACE",
    "/MODULE.bazel",
    "/.bazelrc",
    ".github/workflows/**",
)


class TargetGraphError(ValueError):
    """The target definitions are inconsistent."""


@lru_cache(maxsize=1024)
def _compile_glob(pattern: str) -> re.Pattern[str]:
    anchored = pattern.startswith("/")
    if anchored:
        pattern = pattern[1:]
    if not pattern:
        raise ValueError("empty glob pattern")
    out: list[str] = []
    i = 0
    n = len(pattern)
    while i < n:
        c = pattern[i]
        if c == "*":
            if pattern.startswith("**", i):
                at_seg_start = i == 0 or pattern[i - 1] == "/"
                j = i + 2
                if at_seg_start and (j == n or pattern[j] == "/"):
                    if j == n:
                        out.append(".*")
                        i = j
                    else:
                        out.append("(?:[^/]+/)*")
                        i = j + 1
                    continue
                out.append("[^/]*")
                i = j
                continue
            out.append("[^/]*")
        elif c == "?":
            out.append("[^/]")
        elif c == "[":
            j = pattern.find("]", i + 2)
            if j == -1:
                out.append(re.escape(c))
            else:
                body = pattern[i + 1:j]
                if body.startswith("!"):
                    body = "^" + body[1:]
                out.append("[" + body.replace("\\", "\\\\") + "]")
                i = j
        else:
            out.append(re.escape(c))
        i += 1
    regex = "".join(out)
    if not anchored and "/" not in pattern:
        regex = "(?:.*/)?" + regex
    return re.compile(regex + r"\Z")


def glob_match(pattern: str, path: str) -> bool:
    """Return whether repository-relative ``path`` matches ``pattern``."""
    return _compile_glob(pattern).match(path) is not None


@dataclass(frozen=True)
class Target:
    """A build target: owned file globs, dependencies, weight and test command."""

    name: str
    globs: tuple[str, ...]
    deps: tuple[str, ...] = ()
    weight: int = 1
    test_command: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise TargetGraphError("target name must be a non-empty string")
        if isinstance(self.globs, str) or isinstance(self.deps, str):
            raise TypeError("globs and deps must be sequences of strings, not a string")
        object.__setattr__(self, "globs", tuple(self.globs))
        object.__setattr__(self, "deps", tuple(self.deps))
        for g in self.globs:
            if not isinstance(g, str) or not g:
                raise TargetGraphError(f"target {self.name!r} has an empty glob")
            _compile_glob(g)
        if type(self.weight) is not int or self.weight < 1:
            raise TargetGraphError(f"target {self.name!r} weight must be a positive int")

    @property
    def command(self) -> str:
        return self.test_command if self.test_command else f"test {self.name}"

    def owns(self, path: str) -> bool:
        return any(glob_match(g, path) for g in self.globs)


@dataclass(frozen=True)
class AffectedResult:
    """Which targets a change set affects, and why."""

    direct: tuple[str, ...]
    transitive: tuple[str, ...]
    root_invalidated: bool
    root_triggers: tuple[str, ...] = ()
    unowned_paths: tuple[str, ...] = ()
    reasons: Mapping[str, tuple[str, ...]] = field(default_factory=dict)

    @property
    def all(self) -> tuple[str, ...]:
        return tuple(sorted(set(self.direct) | set(self.transitive)))


@dataclass(frozen=True)
class TestBatch:
    """One batch of targets run together."""

    __test__ = False  # not a pytest test class

    targets: tuple[str, ...]
    weight: int
    commands: tuple[str, ...]


class TargetGraph:
    """A validated set of targets with reverse-dependency lookup."""

    def __init__(self, targets: Iterable[Target]) -> None:
        self._targets: dict[str, Target] = {}
        for t in targets:
            if not isinstance(t, Target):
                raise TypeError("targets must be Target instances")
            if t.name in self._targets:
                raise TargetGraphError(f"duplicate target {t.name!r}")
            self._targets[t.name] = t
        self._rdeps: dict[str, set[str]] = {n: set() for n in self._targets}
        for t in self._targets.values():
            for d in t.deps:
                if d not in self._targets:
                    raise TargetGraphError(f"target {t.name!r} depends on unknown {d!r}")
                self._rdeps[d].add(t.name)

    @classmethod
    def from_mapping(cls, spec: Mapping[str, Mapping[str, object]]) -> "TargetGraph":
        """Build from ``{name: {"globs": [...], "deps": [...], "weight": n, "test": cmd}}``."""
        targets = []
        for name in sorted(spec):
            entry = spec[name]
            targets.append(Target(
                name=name,
                globs=tuple(entry.get("globs", ())),  # type: ignore[arg-type]
                deps=tuple(entry.get("deps", ())),  # type: ignore[arg-type]
                weight=entry.get("weight", 1),  # type: ignore[arg-type]
                test_command=entry.get("test"),  # type: ignore[arg-type]
            ))
        return cls(targets)

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(sorted(self._targets))

    def __getitem__(self, name: str) -> Target:
        return self._targets[name]

    def __contains__(self, name: object) -> bool:
        return name in self._targets

    def owners(self, path: str) -> tuple[str, ...]:
        validate_path(path)
        return tuple(n for n in self.names if self._targets[n].owns(path))

    def dependents(self, names: Iterable[str]) -> set[str]:
        """All targets that transitively depend on any of ``names`` (excluding seeds)."""
        seeds = set(names)
        seen: set[str] = set()
        stack = sorted(seeds, reverse=True)
        while stack:
            cur = stack.pop()
            for r in sorted(self._rdeps.get(cur, ()), reverse=True):
                if r not in seen:
                    seen.add(r)
                    stack.append(r)
        return seen - seeds


def _change_paths(changes: Iterable[FileChange | str]) -> list[str]:
    paths: list[str] = []
    for c in changes:
        if isinstance(c, str):
            candidates: Sequence[str] = (c,)
        elif isinstance(c, FileChange):
            candidates = c.paths
        else:
            raise TypeError("changes must be FileChange objects or path strings")
        for p in candidates:
            validate_path(p)
            if p not in paths:
                paths.append(p)
    return paths


def compute_affected(
    changes: Iterable[FileChange | str],
    graph: TargetGraph,
    root_globs: Sequence[str] = DEFAULT_ROOT_INVALIDATION_GLOBS,
) -> AffectedResult:
    """Compute direct and transitive targets affected by ``changes``."""
    if isinstance(root_globs, str):
        raise TypeError("root_globs must be a sequence of strings")
    paths = _change_paths(changes)
    reasons: dict[str, list[str]] = {}
    direct: set[str] = set()
    unowned: list[str] = []
    triggers: list[str] = []
    for p in paths:
        if any(glob_match(g, p) for g in root_globs):
            triggers.append(p)
        owners = graph.owners(p)
        if not owners:
            unowned.append(p)
        for o in owners:
            direct.add(o)
            reasons.setdefault(o, []).append(p)
    if triggers:
        transitive = set(graph.names) - direct
        for n in transitive:
            reasons.setdefault(n, []).extend(f"root:{t}" for t in triggers)
    else:
        transitive = graph.dependents(direct)
        for n in transitive:
            reasons.setdefault(n, []).append("dependency")
    if triggers:
        unowned = [p for p in unowned if p not in triggers]
    return AffectedResult(
        direct=tuple(sorted(direct)),
        transitive=tuple(sorted(transitive)),
        root_invalidated=bool(triggers),
        root_triggers=tuple(triggers),
        unowned_paths=tuple(unowned),
        reasons={k: tuple(v) for k, v in sorted(reasons.items())},
    )


def plan_test_batches(
    targets: Iterable[str] | AffectedResult,
    graph: TargetGraph,
    max_batch_weight: int,
) -> list[TestBatch]:
    """Pack targets into deterministic batches of total weight <= ``max_batch_weight``.

    A target heavier than the budget gets a batch of its own.  Identical test
    commands within a batch are run once.
    """
    if type(max_batch_weight) is not int or max_batch_weight < 1:
        raise ValueError("max_batch_weight must be a positive int")
    if isinstance(targets, str):
        raise TypeError("targets must be a sequence of names, not a string")
    names = targets.all if isinstance(targets, AffectedResult) else tuple(targets)
    unique = sorted(set(names))
    for n in unique:
        if n not in graph:
            raise TargetGraphError(f"unknown target {n!r}")
    order = sorted(unique, key=lambda n: (-graph[n].weight, n))
    bins: list[list[str]] = []
    totals: list[int] = []
    for n in order:
        w = graph[n].weight
        for idx, total in enumerate(totals):
            if total + w <= max_batch_weight:
                bins[idx].append(n)
                totals[idx] = total + w
                break
        else:
            bins.append([n])
            totals.append(w)
    batches: list[TestBatch] = []
    for members, total in zip(bins, totals):
        commands: list[str] = []
        for n in members:
            cmd = graph[n].command
            if cmd not in commands:
                commands.append(cmd)
        batches.append(TestBatch(tuple(members), total, tuple(commands)))
    return batches


def affected_from_diff(
    diff_text: str,
    graph: TargetGraph,
    max_batch_weight: int,
    root_globs: Sequence[str] = DEFAULT_ROOT_INVALIDATION_GLOBS,
) -> tuple[AffectedResult, list[TestBatch]]:
    """Parse ``diff_text`` and return its affected targets and test plan."""
    result = compute_affected(parse_unified_diff(diff_text), graph, root_globs)
    return result, plan_test_batches(result, graph, max_batch_weight)
