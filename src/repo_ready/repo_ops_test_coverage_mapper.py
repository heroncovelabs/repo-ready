"""Map source modules to matching unit test files and report uncovered ones.

A source file ``<dir>/<name>.py`` is covered by a test file named
``test_<name>.py`` or ``<name>_test.py`` anywhere in the test tree.  Package
``__init__.py`` and ``__main__.py`` files are glue and are never reported.
Works the same for a public repo or a private repo; results are sorted so they
depend only on the input paths.  Only the Python standard library is used.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

__all__ = ["CoverageMap", "map_test_coverage", "scan_test_coverage"]

_IGNORED_SOURCES = ("__init__.py", "__main__.py")
_SKIP_DIRS = frozenset({"__pycache__", "node_modules"})


@dataclass(frozen=True)
class CoverageMap:
    """Result of mapping source files to test files."""

    mapping: dict[str, list[str]]
    uncovered: list[str]
    orphan_tests: list[str]
    coverage_ratio: float

    def to_dict(self) -> dict:
        return {
            "mapping": {k: list(v) for k, v in self.mapping.items()},
            "uncovered": list(self.uncovered),
            "orphan_tests": list(self.orphan_tests),
            "coverage_ratio": self.coverage_ratio,
        }


def _normalize(path: object) -> str:
    if not isinstance(path, str):
        raise ValueError("paths must be strings")
    text = path.replace("\\", "/").strip()
    while text.startswith("./"):
        text = text[2:]
    if not text:
        raise ValueError("paths must not be empty")
    return text


def _normalize_all(paths: object, label: str) -> list[str]:
    if isinstance(paths, (str, bytes)) or not hasattr(paths, "__iter__"):
        raise ValueError(f"{label} must be an iterable of paths")
    return sorted({_normalize(p) for p in paths})  # type: ignore[attr-defined]


def _test_target(filename: str) -> str | None:
    """Return the module leaf a test file name targets, or None."""
    if not filename.endswith(".py"):
        return None
    stem = filename[:-3]
    if stem.startswith("test_") and len(stem) > 5:
        return stem[5:]
    if stem.endswith("_test") and len(stem) > 5:
        return stem[:-5]
    return None


def map_test_coverage(source_paths: object, test_paths: object) -> CoverageMap:
    """Match source files to test files by name.

    Raises ``ValueError`` for non-iterable input or empty/non-string paths.
    Non-``.py`` source paths and glue modules are ignored; a test file that
    matches no source file is reported as an orphan.
    """
    sources = [
        p
        for p in _normalize_all(source_paths, "source_paths")
        if p.endswith(".py") and p.rsplit("/", 1)[-1] not in _IGNORED_SOURCES
    ]
    tests = _normalize_all(test_paths, "test_paths")

    by_leaf: dict[str, list[str]] = {}
    for test in tests:
        leaf = _test_target(test.rsplit("/", 1)[-1])
        if leaf is not None:
            by_leaf.setdefault(leaf, []).append(test)

    mapping: dict[str, list[str]] = {}
    uncovered: list[str] = []
    for src in sources:
        found = by_leaf.get(src.rsplit("/", 1)[-1][:-3])
        if found:
            mapping[src] = list(found)
        else:
            uncovered.append(src)

    source_leaves = {s.rsplit("/", 1)[-1][:-3] for s in sources}
    orphans = []
    for test in tests:
        leaf = _test_target(test.rsplit("/", 1)[-1])
        if leaf is not None and leaf not in source_leaves:
            orphans.append(test)
    ratio = round(len(mapping) / len(sources), 4) if sources else 1.0
    return CoverageMap(mapping, uncovered, orphans, ratio)


def _walk(base: Path) -> list[str]:
    found: list[str] = []
    for dirpath, dirnames, filenames in os.walk(base, followlinks=False):
        dirnames[:] = sorted(
            d for d in dirnames if d not in _SKIP_DIRS and not d.startswith(".")
        )
        for name in sorted(filenames):
            full = Path(dirpath) / name
            if name.endswith(".py") and not full.is_symlink():
                found.append(full.relative_to(base).as_posix())
    return found


def scan_test_coverage(
    root: str | os.PathLike[str],
    *,
    source_dir: str = "src",
    tests_dir: str = "tests",
) -> CoverageMap:
    """Scan ``root / source_dir`` and ``root / tests_dir`` and map them.

    Returned paths are relative to ``root``.  Missing directories count as
    empty.  Raises ``ValueError`` if ``root`` is not a directory or a
    directory argument is absolute or escapes ``root``.
    """
    base = Path(root)
    if not base.is_dir():
        raise ValueError("root must be an existing directory")
    results: list[list[str]] = []
    for label, value in (("source_dir", source_dir), ("tests_dir", tests_dir)):
        rel = _normalize(value)
        if rel.startswith("/") or ".." in rel.split("/"):
            raise ValueError(f"{label} must be a relative path inside root")
        sub = base / rel
        files = _walk(sub) if sub.is_dir() and not sub.is_symlink() else []
        results.append([f"{rel.rstrip('/')}/{f}" for f in files])
    return map_test_coverage(results[0], results[1])
