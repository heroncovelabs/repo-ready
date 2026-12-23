"""Map parsed diff files to affected build targets and a batched test plan.

:func:`compute_affected_targets` marks a :class:`Target` as directly affected
when one of its glob patterns matches a changed path (both paths of a rename;
only the destination of a copy), and as transitively affected when it depends,
at any depth, on a directly affected target.  A changed path matching a global
pattern (by default, root lockfiles and configs) affects every target.

:func:`plan_tests` runs each distinct test command of the affected targets
once and packs the commands into batches no heavier than a given capacity.

Glob syntax (case-sensitive, anchored at the repository root): ``*`` matches
within one segment, ``?`` one character, ``[abc]``/``[a-z]``/``[!a]`` (or
``[^a]``) one character, and a whole ``**`` segment any number of segments
(at least one when it is last).  Wildcards also match leading dots.

Deliberate limits: brace expansion and backslash escapes are rejected (write
``[{]`` for a literal brace); weights and batch capacity are limited to
``MAX_WEIGHT``; the batch count is proven minimal only for at most
``MAX_EXACT_COMMANDS`` distinct commands within ``MAX_SEARCH_STEPS`` search
steps, and otherwise is the first-fit-decreasing result or better.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

from .diff_hunk_parser_l23_b05 import FileChange, PathTraversalError, validate_path

__all__ = [
    "AffectedTargets",
    "BatchPlan",
    "DEFAULT_GLOBAL_PATTERNS",
    "DependencyCycleError",
    "MAX_EXACT_COMMANDS",
    "MAX_SEARCH_STEPS",
    "MAX_WEIGHT",
    "PathTraversalError",
    "PlanBatch",
    "Target",
    "TargetGraphError",
    "compute_affected_targets",
    "glob_match",
    "plan_tests",
]

MAX_WEIGHT = 1_000_000
MAX_EXACT_COMMANDS = 24
MAX_SEARCH_STEPS = 200_000

DEFAULT_GLOBAL_PATTERNS = (
    ".github/workflows/**",
    "Cargo.lock",
    "Cargo.toml",
    "Gemfile.lock",
    "Makefile",
    "Pipfile",
    "Pipfile.lock",
    "composer.lock",
    "conftest.py",
    "go.mod",
    "go.sum",
    "package-lock.json",
    "package.json",
    "pnpm-lock.yaml",
    "poetry.lock",
    "pyproject.toml",
    "pytest.ini",
    "requirements*.txt",
    "requirements.lock",
    "setup.cfg",
    "setup.py",
    "tox.ini",
    "uv.lock",
    "yarn.lock",
)


class TargetGraphError(ValueError):
    """Raised for a malformed target, pattern, graph or plan request."""


class DependencyCycleError(TargetGraphError):
    """Raised when target dependencies form a cycle."""

    def __init__(self, cycle: tuple[str, ...]) -> None:
        if not isinstance(cycle, tuple) or not all(isinstance(n, str) for n in cycle):
            raise TypeError("cycle must be a tuple of strings")
        if len(cycle) < 2 or cycle[0] != cycle[-1] or not all(cycle):
            raise ValueError("cycle must start and end with the same name")
        self.cycle = cycle
        super().__init__("dependency cycle: " + " -> ".join(cycle))


def _check_text(value: object, what: str) -> None:
    """Require a non-blank, single-line string without surrounding whitespace."""
    if not isinstance(value, str):
        raise TypeError(f"{what} must be a string")
    if not value or value != value.strip() or any(c in value for c in "\0\r\n"):
        raise TargetGraphError(f"malformed {what}: {value!r}")


def _check_names(values: object, what: str) -> None:
    """Require a tuple of unique, well-formed strings (possibly empty)."""
    if not isinstance(values, tuple):
        raise TypeError(f"{what} must be a tuple")
    for value in values:
        _check_text(value, what)
    if len(set(values)) != len(values):
        raise TargetGraphError(f"duplicate entry in {what}")


def _check_weight(value: object, what: str) -> None:
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"{what} must be an int")
    if not 1 <= value <= MAX_WEIGHT:
        raise TargetGraphError(f"{what} must be between 1 and {MAX_WEIGHT}")


def _translate_segment(segment: str, pattern: str) -> str:
    out: list[str] = []
    index = 0
    while index < len(segment):
        char = segment[index]
        index += 1
        if char == "*":
            out.append("[^/]*")
        elif char == "?":
            out.append("[^/]")
        elif char in "{}":
            raise TargetGraphError(f"brace expansion is not supported: {pattern!r}")
        elif char != "[":
            out.append(re.escape(char))
        else:
            negate = segment[index : index + 1] in ("!", "^")
            index += negate
            # A "]" directly after the opening is a literal member.
            end = segment.find("]", index + 1)
            if end < 0:
                raise TargetGraphError(f"unclosed character class: {pattern!r}")
            members = segment[index:end]
            index = end + 1
            parts: list[str] = []
            position = 0
            while position < len(members):
                low = members[position]
                if position + 2 < len(members) and members[position + 1] == "-":
                    high = members[position + 2]
                    if low > high:
                        raise TargetGraphError(f"reversed character range: {pattern!r}")
                    parts.append(f"{re.escape(low)}-{re.escape(high)}")
                    position += 3
                else:
                    parts.append(re.escape(low))
                    position += 1
            out.append(f"(?!/)[{'^' if negate else ''}{''.join(parts)}]")
    return "".join(out)


def _compile(pattern: str) -> re.Pattern[str]:
    if not isinstance(pattern, str):
        raise TypeError("pattern must be a string")
    if not pattern:
        raise TargetGraphError("pattern must be non-empty")
    if pattern.startswith("/"):
        raise PathTraversalError(f"absolute pattern is not allowed: {pattern!r}")
    segments = pattern.split("/")
    if ".." in segments:
        raise PathTraversalError(f"'..' segment is not allowed: {pattern!r}")
    if "\\" in pattern or "\0" in pattern or any(s in ("", ".") for s in segments):
        raise TargetGraphError(f"malformed pattern: {pattern!r}")
    regex: list[str] = []
    for position, segment in enumerate(segments):
        last = position == len(segments) - 1
        if segment == "**":
            regex.append(".+" if last else "(?:[^/]+/)*")
        elif "**" in segment:
            raise TargetGraphError(f"'**' must be a whole segment: {pattern!r}")
        else:
            regex.append(_translate_segment(segment, pattern) + ("" if last else "/"))
    return re.compile("".join(regex), re.DOTALL)


def glob_match(pattern: str, path: str) -> bool:
    """Return whether repository-relative ``path`` matches ``pattern``.

    Raises ``TypeError`` for non-strings, :class:`PathTraversalError` for an
    absolute or ``..`` pattern or path, :class:`TargetGraphError` for a
    malformed pattern and ``DiffParseError`` for a malformed path.
    """
    compiled = _compile(pattern)
    return compiled.fullmatch(validate_path(path)) is not None


@dataclass(frozen=True)
class Target:
    """One build target.

    ``patterns`` must be non-empty; ``dependencies`` (target names) may be
    empty.  ``weight`` is the relative test cost, from 1 to ``MAX_WEIGHT``.
    """

    name: str
    patterns: tuple[str, ...]
    test_command: str
    dependencies: tuple[str, ...] = ()
    weight: int = 1

    def __post_init__(self) -> None:
        _check_text(self.name, "target name")
        _check_names(self.patterns, "patterns")
        if not self.patterns:
            raise TargetGraphError(f"target {self.name!r} has no patterns")
        for pattern in self.patterns:
            _compile(pattern)
        _check_text(self.test_command, "test command")
        _check_names(self.dependencies, "dependencies")
        _check_weight(self.weight, "weight")


@dataclass(frozen=True)
class AffectedTargets:
    """Affected target names and the paths explaining them.

    Every field is a tuple of unique strings and may be empty.  ``direct`` and
    ``transitive`` are disjoint.  ``invalidated_by`` lists changed paths that
    matched a global pattern; ``unmatched`` lists changed paths that matched
    neither a global pattern nor a target.
    """

    direct: tuple[str, ...] = ()
    transitive: tuple[str, ...] = ()
    invalidated_by: tuple[str, ...] = ()
    unmatched: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _check_names(self.direct, "direct")
        _check_names(self.transitive, "transitive")
        if set(self.direct) & set(self.transitive):
            raise TargetGraphError("direct and transitive must be disjoint")
        for paths in (self.invalidated_by, self.unmatched):
            if not isinstance(paths, tuple):
                raise TypeError("paths must be a tuple")
            for path in paths:
                validate_path(path)

    @property
    def affected(self) -> tuple[str, ...]:
        """All affected target names, sorted."""
        return tuple(sorted(self.direct + self.transitive))


@dataclass(frozen=True)
class PlanBatch:
    """Commands to run together, the targets they cover and their total weight."""

    targets: tuple[str, ...]
    commands: tuple[str, ...]
    weight: int

    def __post_init__(self) -> None:
        _check_names(self.targets, "targets")
        _check_names(self.commands, "commands")
        if not self.targets or not self.commands:
            raise TargetGraphError("a batch must not be empty")
        _check_weight(self.weight, "batch weight")


@dataclass(frozen=True)
class BatchPlan:
    """Ordered test batches; empty when nothing is affected."""

    batches: tuple[PlanBatch, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.batches, tuple) or not all(
            isinstance(batch, PlanBatch) for batch in self.batches
        ):
            raise TypeError("batches must be a tuple of PlanBatch")

    @property
    def commands(self) -> tuple[str, ...]:
        """Every command of the plan, in batch order."""
        return tuple(command for batch in self.batches for command in batch.commands)


def _find_cycle(by_name: Mapping[str, Target]) -> tuple[str, ...] | None:
    """Return the first cycle found as ``(a, b, ..., a)``, or ``None``."""
    done: set[str] = set()
    for root in sorted(by_name):
        if root in done:
            continue
        stack = [root]
        on_stack = {root}
        iterators = [iter(sorted(by_name[root].dependencies))]
        while iterators:
            dependency = next(iterators[-1], None)
            if dependency is None:
                iterators.pop()
                finished = stack.pop()
                on_stack.discard(finished)
                done.add(finished)
            elif dependency in on_stack:
                return tuple(stack[stack.index(dependency) :]) + (dependency,)
            elif dependency not in done:
                stack.append(dependency)
                on_stack.add(dependency)
                iterators.append(iter(sorted(by_name[dependency].dependencies)))
    return None


def _check_iterable(values: object, what: str) -> None:
    if isinstance(values, (str, bytes, Mapping)) or not isinstance(values, Iterable):
        raise TypeError(f"{what} must be a non-string iterable")


def _build_graph(targets: Iterable[Target]) -> dict[str, Target]:
    """Index targets by name, checking names, dependencies and cycles."""
    _check_iterable(targets, "targets")
    by_name: dict[str, Target] = {}
    for target in targets:
        if not isinstance(target, Target):
            raise TypeError("targets must contain only Target objects")
        if target.name in by_name:
            raise TargetGraphError(f"duplicate target name {target.name!r}")
        by_name[target.name] = target
    if not by_name:
        raise TargetGraphError("targets must be non-empty")
    for name in sorted(by_name):
        for dependency in sorted(by_name[name].dependencies):
            if dependency not in by_name:
                raise TargetGraphError(f"target {name!r} depends on unknown target {dependency!r}")
    cycle = _find_cycle(by_name)
    if cycle is not None:
        raise DependencyCycleError(cycle)
    return by_name


def compute_affected_targets(
    targets: Iterable[Target],
    changes: Iterable[FileChange],
    global_patterns: Iterable[str] = DEFAULT_GLOBAL_PATTERNS,
) -> AffectedTargets:
    """Return the targets affected by ``changes``; all result fields are sorted.

    ``targets`` must be non-empty.  Empty ``changes`` is accepted (an empty
    diff affects nothing), as is empty ``global_patterns`` (disables global
    invalidation).  Raises ``TypeError`` for wrong types,
    :class:`TargetGraphError` for a bad graph or pattern,
    :class:`DependencyCycleError` for a cycle and :class:`PathTraversalError`
    for an unsafe pattern.
    """
    by_name = _build_graph(targets)
    _check_iterable(changes, "changes")
    _check_iterable(global_patterns, "global_patterns")
    global_compiled = [_compile(pattern) for pattern in global_patterns]
    paths: set[str] = set()
    for change in changes:
        if not isinstance(change, FileChange):
            raise TypeError("changes must contain only FileChange objects")
        paths.add(change.path)
        if change.status == "renamed":
            paths.add(change.old_path)

    compiled = {name: [_compile(p) for p in target.patterns] for name, target in by_name.items()}
    direct: set[str] = set()
    invalidated: list[str] = []
    unmatched: list[str] = []
    for path in sorted(paths):
        owners = {
            name for name, patterns in compiled.items() if any(p.fullmatch(path) for p in patterns)
        }
        direct |= owners
        if any(p.fullmatch(path) for p in global_compiled):
            invalidated.append(path)
        elif not owners:
            unmatched.append(path)

    if invalidated:
        affected = set(by_name)
    else:
        dependents: dict[str, set[str]] = {name: set() for name in by_name}
        for name, target in by_name.items():
            for dependency in target.dependencies:
                dependents[dependency].add(name)
        affected = set()
        pending = list(direct)
        while pending:
            name = pending.pop()
            if name not in affected:
                affected.add(name)
                pending.extend(dependents[name])
    return AffectedTargets(
        tuple(sorted(direct)),
        tuple(sorted(affected - direct)),
        tuple(invalidated),
        tuple(unmatched),
    )


def _pack(weights: list[int], capacity: int) -> list[list[int]]:
    """Pack descending ``weights`` into few bins; return item indexes per bin."""
    best: list[list[int]] = []
    loads: list[int] = []
    for item, weight in enumerate(weights):
        for number, load in enumerate(loads):
            if load + weight <= capacity:
                best[number].append(item)
                loads[number] += weight
                break
        else:
            best.append([item])
            loads.append(weight)
    lower_bound = -(-sum(weights) // capacity)
    if len(weights) > MAX_EXACT_COMMANDS or len(best) <= lower_bound:
        return best

    # Branch and bound for a packing with fewer bins than first-fit-decreasing.
    bins: list[list[int]] = []
    loads = []
    steps = 0

    def search(item: int) -> None:
        nonlocal best, steps
        steps += 1
        if steps > MAX_SEARCH_STEPS or len(best) <= lower_bound or len(bins) >= len(best):
            return
        if item == len(weights):
            best = [list(members) for members in bins]
            return
        weight = weights[item]
        tried: set[int] = set()
        for number in range(len(bins)):
            load = loads[number]
            if load + weight <= capacity and load not in tried:
                tried.add(load)
                bins[number].append(item)
                loads[number] += weight
                search(item + 1)
                bins[number].pop()
                loads[number] -= weight
        bins.append([item])
        loads.append(weight)
        search(item + 1)
        bins.pop()
        loads.pop()

    search(0)
    return best


def plan_tests(
    targets: Iterable[Target], affected: AffectedTargets, max_batch_weight: int
) -> BatchPlan:
    """Batch the test commands of ``affected`` targets by weight.

    Targets sharing a command run it once, at the largest of their weights.
    Batches are ordered heaviest first, ties by target names; commands within a
    batch are ordered heaviest first, ties by command.  An ``affected`` with no
    targets is accepted and yields no batches.  Raises ``TypeError`` for wrong
    types and :class:`TargetGraphError` for a bad graph, an unknown affected
    name, a capacity outside 1..``MAX_WEIGHT`` or a target heavier than it.
    """
    by_name = _build_graph(targets)
    if not isinstance(affected, AffectedTargets):
        raise TypeError("affected must be an AffectedTargets")
    _check_weight(max_batch_weight, "max_batch_weight")
    grouped: dict[str, list[Target]] = {}
    for name in affected.affected:
        if name not in by_name:
            raise TargetGraphError(f"unknown affected target {name!r}")
        target = by_name[name]
        if target.weight > max_batch_weight:
            raise TargetGraphError(f"target {name!r} is heavier than max_batch_weight")
        grouped.setdefault(target.test_command, []).append(target)

    items = sorted(
        ((max(t.weight for t in group), command) for command, group in grouped.items()),
        key=lambda item: (-item[0], item[1]),
    )
    batches = [
        PlanBatch(
            targets=tuple(sorted(t.name for i in members for t in grouped[items[i][1]])),
            commands=tuple(items[i][1] for i in sorted(members)),
            weight=sum(items[i][0] for i in members),
        )
        for members in _pack([weight for weight, _ in items], max_batch_weight)
    ]
    return BatchPlan(tuple(sorted(batches, key=lambda b: (-b.weight, b.targets))))
