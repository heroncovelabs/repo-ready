"""Compute the modules and test targets impacted by a set of modified files.

``analyze_change_impact(modified_files, module_sources, dependencies,
test_targets)`` works purely on injected data -- nothing is read from disk,
imported or executed -- so the same inputs always give the same report, for a
public repo or a private repo alike.

Inputs
------
``modified_files``
    The repository-relative paths of the modified source files.
``module_sources``
    Module name -> the paths it owns.  An owned path is either a file or a
    directory; a directory owns every file below it.  A modified file belongs
    to the module with the longest (most specific) owned path that matches
    it, and two modules owning the same path is an error.
``dependencies``
    Module name -> the module names it directly depends on.  A name that
    only appears as a dependency is a module without dependencies of its own.
``test_targets``
    Test target name -> the module names it exercises.  Every module named
    must appear in ``module_sources`` or ``dependencies``.

Paths are normalized before matching: backslashes become ``/``, a leading
``./`` and trailing ``/`` are dropped and repeated separators collapse.
Absolute paths and paths containing ``..`` are rejected.

Impact
------
A module is *changed* when it owns a modified file.  Impact flows against the
dependency edges: when a module changes, every module that depends on it,
directly or transitively, is *impacted* too.  Changed modules are impacted at
distance ``0`` and every other impacted module at the length of its shortest
dependency path to a changed module, so dependency cycles terminate
naturally.  A test target is impacted when it exercises any impacted module.
Modified files no module owns are reported as ``unmapped_files``.

Errors
------
``TypeError`` for a wrongly typed argument, name or path, including a bare
string where an iterable of names or paths is expected.  ``ValueError`` for a
blank name or path, an absolute or ``..`` path, a path owned by two modules
or a test target exercising an unknown module.  Messages describe the kind of
value at fault, never the value itself.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field

__all__ = ["ChangeImpactReport", "analyze_change_impact"]


@dataclass(frozen=True)
class ChangeImpactReport:
    """The transitive impact of a change set; every tuple is sorted.

    ``distances`` maps each impacted module to its shortest dependency
    distance from a changed module and is excluded from the hash.
    """

    modified_files: tuple[str, ...]
    changed_modules: tuple[str, ...]
    impacted_modules: tuple[str, ...]
    distances: dict[str, int] = field(hash=False)
    impacted_test_targets: tuple[str, ...]
    unmapped_files: tuple[str, ...]

    @property
    def has_impact(self) -> bool:
        """``True`` when at least one module is impacted."""
        return bool(self.impacted_modules)

    @property
    def transitive_modules(self) -> tuple[str, ...]:
        """Impacted modules that were not changed themselves."""
        return tuple(name for name in self.impacted_modules if self.distances[name] > 0)

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-ready, deterministically ordered view of the report."""
        return {
            "modified_files": list(self.modified_files),
            "changed_modules": list(self.changed_modules),
            "impacted_modules": list(self.impacted_modules),
            "distances": {name: self.distances[name] for name in self.impacted_modules},
            "impacted_test_targets": list(self.impacted_test_targets),
            "unmapped_files": list(self.unmapped_files),
        }


def analyze_change_impact(
    modified_files: Iterable[str],
    module_sources: Mapping[str, Iterable[str]],
    dependencies: Mapping[str, Iterable[str]],
    test_targets: Mapping[str, Iterable[str]],
) -> ChangeImpactReport:
    """Return the modules and test targets impacted by ``modified_files``.

    Raises ``TypeError`` for wrongly typed inputs and ``ValueError`` for
    blank names or paths, unsafe paths, ambiguous ownership or a test target
    exercising an unknown module.
    """
    files = sorted({_normalize_path(path) for path in _entries(modified_files, "modified_files")})
    owners = _owned_paths(module_sources)
    dependents = _reverse_edges(dependencies)
    known_modules = set(dependents) | set(owners.values())
    coverage = _test_coverage(test_targets, known_modules)

    changed: set[str] = set()
    unmapped: list[str] = []
    for path in files:
        owner = _owner_of(path, owners)
        if owner is None:
            unmapped.append(path)
        else:
            changed.add(owner)

    distances = _impact_distances(changed, dependents)
    impacted_targets = tuple(
        target for target, modules in coverage.items() if not modules.isdisjoint(distances)
    )
    return ChangeImpactReport(
        modified_files=tuple(files),
        changed_modules=tuple(sorted(changed)),
        impacted_modules=tuple(sorted(distances)),
        distances={name: distances[name] for name in sorted(distances)},
        impacted_test_targets=impacted_targets,
        unmapped_files=tuple(unmapped),
    )


def _entries(values: object, what: str) -> list[object]:
    """Return the items of an iterable argument, rejecting bare strings."""
    if isinstance(values, (str, bytes, bytearray)):
        raise TypeError(f"{what} must be an iterable, not a string")
    if not isinstance(values, Iterable):
        raise TypeError(f"{what} must be an iterable")
    return list(values)


def _mapping(value: object, what: str) -> Mapping[object, object]:
    """Return ``value`` when it is a mapping, otherwise raise ``TypeError``."""
    if not isinstance(value, Mapping):
        raise TypeError(f"{what} must be a mapping")
    return value


def _check_name(name: object, what: str) -> str:
    """Return ``name`` when it is a non-blank string."""
    if not isinstance(name, str):
        raise TypeError(f"{what} must be a string, got {type(name).__name__}")
    if not name.strip():
        raise ValueError(f"{what} must not be blank")
    return name


def _normalize_path(path: object) -> str:
    """Return ``path`` in canonical ``a/b/c`` form, rejecting unsafe paths."""
    text = _check_name(path, "path").strip().replace("\\", "/")
    if text.startswith("/") or (len(text) > 1 and text[1] == ":"):
        raise ValueError("path must be relative to the repository root")
    parts = [part for part in text.split("/") if part not in ("", ".")]
    if ".." in parts:
        raise ValueError("path must not contain '..'")
    if not parts:
        raise ValueError("path must not be blank")
    return "/".join(parts)


def _owned_paths(module_sources: object) -> dict[str, str]:
    """Return normalized owned path -> owning module."""
    owners: dict[str, str] = {}
    for module, paths in _mapping(module_sources, "module_sources").items():
        _check_name(module, "module name")
        for raw in _entries(paths, "module sources"):
            path = _normalize_path(raw)
            if owners.setdefault(path, module) != module:
                raise ValueError("path is owned by more than one module")
    return owners


def _owner_of(path: str, owners: Mapping[str, str]) -> str | None:
    """Return the module owning ``path`` through its most specific owned path."""
    candidate = path
    while True:
        if candidate in owners:
            return owners[candidate]
        if "/" not in candidate:
            return None
        candidate = candidate.rsplit("/", 1)[0]


def _reverse_edges(dependencies: object) -> dict[str, set[str]]:
    """Return module -> the modules that directly depend on it."""
    dependents: dict[str, set[str]] = {}
    for module, targets in _mapping(dependencies, "dependencies").items():
        dependents.setdefault(_check_name(module, "module name"), set())
        for target in _entries(targets, "module dependencies"):
            dependents.setdefault(_check_name(target, "dependency name"), set())
            if target != module:
                dependents[target].add(module)
    return dependents


def _test_coverage(test_targets: object, known_modules: set[str]) -> dict[str, frozenset[str]]:
    """Return test target -> exercised modules, sorted by target name."""
    coverage: dict[str, frozenset[str]] = {}
    for target, modules in _mapping(test_targets, "test_targets").items():
        _check_name(target, "test target name")
        names = frozenset(
            _check_name(name, "module name") for name in _entries(modules, "test target modules")
        )
        if not names <= known_modules:
            raise ValueError("test target exercises an unknown module")
        coverage[target] = names
    return {target: coverage[target] for target in sorted(coverage)}


def _impact_distances(changed: set[str], dependents: Mapping[str, set[str]]) -> dict[str, int]:
    """Breadth-first walk from the changed modules along reverse dependency edges."""
    distances = {module: 0 for module in changed}
    queue = deque(sorted(changed))
    while queue:
        module = queue.popleft()
        for dependent in sorted(dependents.get(module, ())):
            if dependent not in distances:
                distances[dependent] = distances[module] + 1
                queue.append(dependent)
    return distances
