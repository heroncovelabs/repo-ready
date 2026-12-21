"""Select the frozen regression tests affected by a change.

Graded jobs carry frozen regression test files that must keep passing. Running
all of them on every change is slow, so ``select_regression_tests`` picks only
the frozen tests that can observe a change, using an import dependency map:

- ``import_map`` maps a file path to the paths it imports (its dependencies),
  for modules and test files alike, in the public repo or a private repo;
- every changed path is walked backwards through the map to the files that
  depend on it, directly or transitively, and every frozen test reached is
  selected together with the changed paths that triggered it;
- a frozen test that is itself changed is always selected;
- a change to a full-run trigger (``conftest.py``, ``pyproject.toml`` and
  similar files that affect every test) selects all frozen tests;
- changed paths that are neither in the map nor frozen tests are reported as
  unmapped so callers can decide whether to fall back to a full run.

Paths are normalised to POSIX form relative to the repository root. Absolute
paths, parent traversals and empty paths are rejected with ``ValueError``;
wrongly typed arguments raise ``TypeError``. Output order is always sorted, so
the same inputs give the same selection.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

DEFAULT_FULL_RUN_TRIGGERS: frozenset[str] = frozenset(
    {"conftest.py", "pyproject.toml", "requirements.lock", "setup.cfg", "pytest.ini", "tox.ini"}
)

SIGNATURE = "The Ormas team"


@dataclass(frozen=True)
class RegressionSelection:
    """Frozen regression tests selected for a set of changed paths."""

    selected: tuple[str, ...]
    reasons: tuple[tuple[str, tuple[str, ...]], ...]
    unmapped: tuple[str, ...]
    full_run: bool
    total_frozen: int

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serialisable view of the selection."""
        return {
            "selected": list(self.selected),
            "reasons": {test: list(paths) for test, paths in self.reasons},
            "unmapped": list(self.unmapped),
            "full_run": self.full_run,
            "total_frozen": self.total_frozen,
        }


def normalize_path(path: object) -> str:
    """Return ``path`` as a repository-relative POSIX path.

    Raises ``TypeError`` for non-strings and ``ValueError`` for empty,
    absolute or parent-traversing paths.
    """
    if not isinstance(path, str):
        raise TypeError(f"path must be a string, got {type(path).__name__}")
    text = path.strip().replace("\\", "/")
    if not text:
        raise ValueError("path must not be empty")
    if text.startswith("/") or (len(text) > 1 and text[1] == ":"):
        raise ValueError(f"path must be relative to the repository root: {path!r}")
    parts = [part for part in text.split("/") if part not in ("", ".")]
    if not parts:
        raise ValueError(f"path must name a file: {path!r}")
    if ".." in parts:
        raise ValueError(f"path must not traverse to a parent directory: {path!r}")
    return "/".join(parts)


def _normalize_paths(paths: object, label: str) -> list[str]:
    if isinstance(paths, (str, bytes)) or not isinstance(paths, Iterable):
        raise TypeError(f"{label} must be an iterable of path strings")
    return [normalize_path(path) for path in paths]


def build_reverse_map(import_map: Mapping[str, Iterable[str]]) -> dict[str, frozenset[str]]:
    """Invert ``import_map`` into a map from each path to the paths importing it."""
    if not isinstance(import_map, Mapping):
        raise TypeError("import_map must be a mapping of path to imported paths")
    reverse: dict[str, set[str]] = {}
    for importer, imports in import_map.items():
        source = normalize_path(importer)
        for target in _normalize_paths(imports, f"imports of {source!r}"):
            if target != source:
                reverse.setdefault(target, set()).add(source)
    return {target: frozenset(importers) for target, importers in reverse.items()}


def _dependents(start: str, reverse: Mapping[str, frozenset[str]]) -> set[str]:
    """Return ``start`` and every path that depends on it transitively."""
    seen = {start}
    queue = deque([start])
    while queue:
        current = queue.popleft()
        for importer in reverse.get(current, frozenset()):
            if importer not in seen:
                seen.add(importer)
                queue.append(importer)
    return seen


def select_regression_tests(
    changed_paths: Iterable[str],
    import_map: Mapping[str, Iterable[str]],
    frozen_tests: Iterable[str],
    *,
    full_run_triggers: Iterable[str] = DEFAULT_FULL_RUN_TRIGGERS,
) -> RegressionSelection:
    """Select the frozen regression tests affected by ``changed_paths``.

    ``full_run_triggers`` holds file names (matched against the last path
    component) whose change selects every frozen test.
    """
    changed = sorted(set(_normalize_paths(changed_paths, "changed_paths")))
    frozen = sorted(set(_normalize_paths(frozen_tests, "frozen_tests")))
    if isinstance(full_run_triggers, (str, bytes)) or not isinstance(full_run_triggers, Iterable):
        raise TypeError("full_run_triggers must be an iterable of file names")
    triggers = frozenset(full_run_triggers)
    if not all(isinstance(name, str) and name for name in triggers):
        raise ValueError("full_run_triggers must contain non-empty file names")
    reverse = build_reverse_map(import_map)
    known = {normalize_path(path) for path in import_map} | set(reverse)
    frozen_set = set(frozen)

    triggered: dict[str, set[str]] = {}
    unmapped: list[str] = []
    full_run = False
    for path in changed:
        if path.rsplit("/", 1)[-1] in triggers:
            full_run = True
            for test in frozen:
                triggered.setdefault(test, set()).add(path)
            continue
        if path not in known and path not in frozen_set:
            unmapped.append(path)
            continue
        for test in _dependents(path, reverse) & frozen_set:
            triggered.setdefault(test, set()).add(path)

    reasons = tuple((test, tuple(sorted(triggered[test]))) for test in sorted(triggered))
    return RegressionSelection(
        selected=tuple(test for test, _ in reasons),
        reasons=reasons,
        unmapped=tuple(unmapped),
        full_run=full_run,
        total_frozen=len(frozen),
    )


def render_markdown(selection: RegressionSelection) -> str:
    """Render ``selection`` as a short Markdown summary for a Graded job."""
    lines = [
        "## Frozen regression test selection",
        "",
        f"Selected {len(selection.selected)} of {selection.total_frozen} frozen regression tests.",
    ]
    if selection.full_run:
        lines.append("A full-run trigger changed, so every frozen regression test is selected.")
    if selection.reasons:
        lines.append("")
        for test, paths in selection.reasons:
            lines.append(f"- `{test}` (changed: {', '.join(f'`{path}`' for path in paths)})")
    if selection.unmapped:
        lines.append("")
        lines.append("Changed paths missing from the import map:")
        lines.extend(f"- `{path}`" for path in selection.unmapped)
    lines.extend(["", f"-- {SIGNATURE}"])
    return "\n".join(lines) + "\n"
