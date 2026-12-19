"""Map source modules that lack unit/characterization tests and rank them by fan-in.

Before migrating or refactoring a codebase, modules that many others import
should be pinned down by characterization tests first: a behaviour change in a
high-fan-in module ripples through every importer.  ``map_characterization_gaps``
combines the internal import graph from
:func:`repo_ready.dependency_graph.build_internal_import_graph` with a scan of
the test tree to find the modules nobody tests and to order them by risk.

Test discovery
--------------
Regular ``test_*.py`` and ``*_test.py`` files below ``root / tests_dir`` are
test files (``__pycache__``, ``node_modules`` and hidden directories are
skipped, symlinks are never followed).  A source module counts as covered when

- a test file is named after its last dotted component (``test_<leaf>.py`` or
  ``<leaf>_test.py``), or
- a test file imports it with an absolute ``import`` / ``from ... import``
  statement anywhere in the file (relative imports are ignored).

Package ``__init__`` and ``__main__`` modules are glue rather than behaviour
and are never reported as gaps.  Unparseable files are listed by relative path
only; an unparseable test file can still cover a module by its name.  Every
list in the result is sorted, so the output depends only on the files on disk.
Only the Python standard library is used.
"""

from __future__ import annotations

import ast
import os
from pathlib import Path, PurePosixPath

from .dependency_graph import _parse, _python_files, _resolve_internal, build_internal_import_graph

__all__ = [
    "DEFAULT_HIGH_FAN_IN",
    "PRIORITIES",
    "map_characterization_gaps",
]

DEFAULT_HIGH_FAN_IN = 3
PRIORITIES = ("high", "medium", "low")


def map_characterization_gaps(
    root: str | os.PathLike[str],
    *,
    package_dir: str = "src",
    tests_dir: str = "tests",
    high_fan_in: int = DEFAULT_HIGH_FAN_IN,
) -> dict:
    """Return the untested modules under ``root / package_dir``, riskiest first.

    Args:
        root: Repository root directory.
        package_dir: Source directory relative to ``root`` (see
            :func:`~repo_ready.dependency_graph.build_internal_import_graph`).
        tests_dir: Test directory relative to ``root``.  A missing directory
            means there are no tests, so every candidate module is a gap.
        high_fan_in: Minimum number of internal importers for a gap to be
            ``"high"`` priority; must be a positive integer.

    Returns:
        A dict with:

        - ``total_modules``: number of candidate modules (packages and
          ``__main__`` excluded);
        - ``covered_modules``: candidate module -> sorted test file paths
          covering it, for covered modules only;
        - ``gaps``: one entry per untested module with ``module``, ``path``,
          ``fan_in``, ``fan_out``, ``importers`` and ``priority`` (``"high"``
          when ``fan_in >= high_fan_in``, ``"medium"`` when it is imported at
          all, ``"low"`` otherwise), ordered by descending fan-in, then
          descending fan-out, then module name;
        - ``priority_counts``: number of gaps per priority (all present);
        - ``migration_blockers``: names of the ``"high"`` priority gaps, in
          gap order;
        - ``coverage_ratio``: covered / total modules rounded to four
          decimals (``1.0`` when there are no candidates);
        - ``test_files``: sorted test file paths relative to ``root``;
        - ``parse_errors``: sorted relative paths of unparseable source and
          test files.

    Raises ``ValueError`` for an invalid ``high_fan_in`` or a ``tests_dir``
    that is absolute or escapes ``root``, and the errors of
    ``build_internal_import_graph`` for a bad ``root`` or ``package_dir``.
    """
    if isinstance(high_fan_in, bool) or not isinstance(high_fan_in, int) or high_fan_in < 1:
        raise ValueError("high_fan_in must be a positive integer")
    tests_path = PurePosixPath(str(tests_dir).replace("\\", "/"))
    if tests_path.is_absolute() or ".." in tests_path.parts:
        raise ValueError("tests_dir must be a relative path inside root")

    graph = build_internal_import_graph(root, package_dir=package_dir)
    modules: dict[str, str] = graph["modules"]
    candidates = sorted(
        name
        for name, path in modules.items()
        if PurePosixPath(path).name not in ("__init__.py", "__main__.py")
    )

    base = Path(root).resolve()
    tests_root = base / tests_path
    test_files: list[str] = []
    errors: list[str] = list(graph["parse_errors"])
    coverage: dict[str, set[str]] = {name: set() for name in candidates}
    by_leaf: dict[str, list[str]] = {}
    for name in candidates:
        by_leaf.setdefault(name.rsplit(".", 1)[-1], []).append(name)

    if tests_root.is_dir() and not tests_root.is_symlink():
        for relpath in _python_files(tests_root):
            stem = PurePosixPath(relpath).stem
            if not (stem.startswith("test_") or stem.endswith("_test")):
                continue
            test_path = (tests_root / relpath).relative_to(base).as_posix()
            test_files.append(test_path)

            leaf = stem[len("test_"):] if stem.startswith("test_") else stem[: -len("_test")]
            covered = set(by_leaf.get(leaf, ()))
            tree = _parse(tests_root / relpath)
            if tree is None:
                errors.append(test_path)
            else:
                for imported in _absolute_imports(tree, modules):
                    target = _resolve_internal(imported, modules)
                    if target in coverage:
                        covered.add(target)
            for name in covered:
                coverage[name].add(test_path)

    gaps = [
        {
            "module": name,
            "path": modules[name],
            "fan_in": graph["fan_in"][name],
            "fan_out": graph["fan_out"][name],
            "importers": graph["imported_by"][name],
            "priority": _priority(graph["fan_in"][name], high_fan_in),
        }
        for name in candidates
        if not coverage[name]
    ]
    gaps.sort(key=lambda gap: (-gap["fan_in"], -gap["fan_out"], gap["module"]))

    covered_modules = {name: sorted(coverage[name]) for name in candidates if coverage[name]}
    priority_counts = dict.fromkeys(PRIORITIES, 0)
    for gap in gaps:
        priority_counts[gap["priority"]] += 1

    return {
        "total_modules": len(candidates),
        "covered_modules": covered_modules,
        "gaps": gaps,
        "priority_counts": priority_counts,
        "migration_blockers": [gap["module"] for gap in gaps if gap["priority"] == "high"],
        "coverage_ratio": round(len(covered_modules) / len(candidates), 4) if candidates else 1.0,
        "test_files": sorted(test_files),
        "parse_errors": sorted(errors),
    }


def _priority(fan_in: int, high_fan_in: int) -> str:
    """Return the test-before-migration priority for a module with ``fan_in`` importers."""
    if fan_in >= high_fan_in:
        return "high"
    if fan_in > 0:
        return "medium"
    return "low"


def _absolute_imports(tree: ast.Module, known: dict[str, str]) -> set[str]:
    """Return the module names imported by absolute imports anywhere in ``tree``.

    ``from X import y`` contributes ``X.y`` when that is a ``known`` module and
    ``X`` otherwise.
    """
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and not node.level and node.module:
            for alias in node.names:
                submodule = f"{node.module}.{alias.name}"
                names.add(submodule if submodule in known else node.module)
    return names
