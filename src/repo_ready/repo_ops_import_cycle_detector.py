"""Find strongly connected import cycles in a Python package tree.

``detect_import_cycles(root)`` parses every ``*.py`` file below ``root`` with
:mod:`ast`, builds the internal import graph and reports every import cycle.
Nothing is imported or executed, no network is used and the analysis works
the same way on a public repo and on a private repo.

Module names
------------
When ``root`` holds an ``__init__.py`` it is itself a package, and its
directory name starts every module name (``<root>.sub.mod``).  Otherwise
``root`` is treated as an import root, like ``src``.  ``__init__.py`` names
its package, and a package wins over a same-named module, as it does in
Python.  Directories without ``__init__.py`` are read as namespace packages.

Edges
-----
Every ``import`` and ``from ... import`` statement counts, wherever it
appears, including function-local and ``TYPE_CHECKING`` blocks, so a reported
cycle is a static dependency cycle and need not fail at import time.
``from X import y`` targets the module ``X.y`` when it exists and ``X``
otherwise.  ``import X.y.z`` targets the longest prefix found in the tree.
The implicit execution of parent packages adds no edge.  Imports of anything
outside the tree, relative imports reaching beyond the top-level package and
a module importing itself are ignored.

Cycles
------
A cycle is a strongly connected component of two or more modules.  Each
component is reported once, however many loops run through it, with its
sorted members and the import statements that connect them.

Files
-----
Symlinks, hidden directories, ``__pycache__``, ``node_modules`` and names
that are not Python identifiers are skipped.  Files that cannot be read or
parsed, or exceed ``MAX_FILE_BYTES``, stay in the graph as modules without
imports and are listed in ``parse_errors``, as are unreadable directories.
An incomplete analysis can miss cycles, so check ``parse_errors`` before
treating an empty ``cycles`` as clean.  All output is sorted and uses POSIX
paths relative to ``root``.
"""

from __future__ import annotations

import ast
import os
import stat
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

__all__ = [
    "CycleReport",
    "ImportCycle",
    "ImportEdge",
    "detect_import_cycles",
    "find_strongly_connected_cycles",
    "format_report",
]

SKIPPED_DIRS = frozenset({"__pycache__", "node_modules"})
MAX_FILE_BYTES = 2_000_000


@dataclass(frozen=True, order=True)
class ImportEdge:
    """``importer`` imports ``imported`` at these source ``lines``."""

    importer: str
    imported: str
    lines: tuple[int, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "importer": self.importer,
            "imported": self.imported,
            "lines": list(self.lines),
        }


@dataclass(frozen=True, order=True)
class ImportCycle:
    """One strongly connected component and the imports inside it."""

    modules: tuple[str, ...]
    edges: tuple[ImportEdge, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "modules": list(self.modules),
            "edges": [edge.to_dict() for edge in self.edges],
        }


@dataclass(frozen=True)
class CycleReport:
    """The import graph of a tree and the cycles found in it.

    ``modules`` holds ``(module name, relative path)`` pairs.
    """

    modules: tuple[tuple[str, str], ...]
    edges: tuple[ImportEdge, ...]
    cycles: tuple[ImportCycle, ...]
    parse_errors: tuple[str, ...]

    @property
    def is_acyclic(self) -> bool:
        """True when no cycle was found among the files that could be analysed."""
        return not self.cycles

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable form of the report."""
        return {
            "modules": dict(self.modules),
            "edges": [edge.to_dict() for edge in self.edges],
            "cycles": [cycle.to_dict() for cycle in self.cycles],
            "parse_errors": list(self.parse_errors),
        }


def detect_import_cycles(root: str | os.PathLike[str]) -> CycleReport:
    """Return the :class:`CycleReport` for the package tree at ``root``.

    Raises:
        TypeError: ``root`` is not a string or a string path.
        ValueError: ``root`` is empty, or is a package whose directory name
            is not a Python identifier.
        NotADirectoryError: ``root`` is not an existing directory.
    """
    raw = os.fspath(root)
    if not isinstance(raw, str):
        raise TypeError("root must be a str or a str path")
    if not raw:
        raise ValueError("root must not be empty")
    base = Path(os.path.abspath(raw))
    if not base.is_dir():
        raise NotADirectoryError("root is not a directory")

    prefix: tuple[str, ...] = ()
    if (base / "__init__.py").is_file():
        if not base.name.isidentifier():
            raise ValueError("root package directory name is not an identifier")
        prefix = (base.name,)

    files, errors = _discover(base, prefix)
    edge_lines: dict[tuple[str, str], set[int]] = {}
    for module, relpath in files.items():
        tree = _parse(base / relpath)
        if tree is None:
            errors.add(relpath)
            continue
        parts = module.split(".")
        is_package = relpath.rsplit("/", 1)[-1] == "__init__.py"
        package = parts if is_package else parts[:-1]
        for target, line in _imports(tree, package, files):
            if target != module:
                edge_lines.setdefault((module, target), set()).add(line)

    edges = tuple(
        ImportEdge(importer, imported, tuple(sorted(lines)))
        for (importer, imported), lines in sorted(edge_lines.items())
    )
    graph: dict[str, set[str]] = {module: set() for module in files}
    for edge in edges:
        graph[edge.importer].add(edge.imported)

    components = find_strongly_connected_cycles(graph)
    component_of = {
        module: number
        for number, component in enumerate(components)
        for module in component
    }
    inner: list[list[ImportEdge]] = [[] for _ in components]
    for edge in edges:
        number = component_of.get(edge.importer)
        if number is not None and component_of.get(edge.imported) == number:
            inner[number].append(edge)

    return CycleReport(
        modules=tuple(sorted(files.items())),
        edges=edges,
        cycles=tuple(
            ImportCycle(component, tuple(found))
            for component, found in zip(components, inner)
        ),
        parse_errors=tuple(sorted(errors)),
    )


def find_strongly_connected_cycles(
    graph: Mapping[str, Iterable[str]],
) -> tuple[tuple[str, ...], ...]:
    """Return the strongly connected components of two or more nodes.

    ``graph`` maps a module name to the names it imports; names that appear
    only as imports are nodes too.  Members and components are sorted.  The
    traversal is iterative, so long import chains are safe.

    Raises:
        TypeError: ``graph`` is not a mapping, a dependency list is a string
            or not iterable, or a name is not a string.
        ValueError: a name is empty.
    """
    adjacency = _normalize_graph(graph)
    index: dict[str, int] = {}
    lowlink: dict[str, int] = {}
    stack: list[str] = []
    on_stack: set[str] = set()
    work: list[tuple[str, Iterable[str]]] = []
    found: list[tuple[str, ...]] = []

    def enter(node: str) -> None:
        index[node] = lowlink[node] = len(index)
        stack.append(node)
        on_stack.add(node)
        work.append((node, iter(sorted(adjacency[node]))))

    for start in sorted(adjacency):
        if start in index:
            continue
        enter(start)
        while work:
            node, children = work[-1]
            child = next(children, None)
            if child is not None:
                if child not in index:
                    enter(child)
                elif child in on_stack:
                    lowlink[node] = min(lowlink[node], index[child])
                continue
            work.pop()
            if work:
                parent = work[-1][0]
                lowlink[parent] = min(lowlink[parent], lowlink[node])
            if lowlink[node] == index[node]:
                component: list[str] = []
                while not component or component[-1] != node:
                    component.append(stack.pop())
                    on_stack.discard(component[-1])
                if len(component) > 1:
                    found.append(tuple(sorted(component)))
    return tuple(sorted(found))


def format_report(report: CycleReport) -> str:
    """Render ``report`` as deterministic plain text, ending with a newline."""
    paths = dict(report.modules)
    lines = [
        "Graded import cycle report",
        f"modules: {len(paths)}",
        f"cycles: {len(report.cycles)}",
    ]
    for number, cycle in enumerate(report.cycles, start=1):
        lines.append(f"cycle {number}: {', '.join(cycle.modules)}")
        for edge in cycle.edges:
            where = ", ".join(str(line) for line in edge.lines)
            lines.append(
                f"  {edge.importer} -> {edge.imported}"
                f" ({paths[edge.importer]}: line {where})"
            )
    if report.parse_errors:
        lines.append("incomplete, could not analyse:")
        lines.extend(f"  {path}" for path in report.parse_errors)
    lines.append("The Ormas team")
    return "\n".join(lines) + "\n"


def _normalize_graph(graph: Mapping[str, Iterable[str]]) -> dict[str, set[str]]:
    if not isinstance(graph, Mapping):
        raise TypeError("graph must be a mapping")
    adjacency: dict[str, set[str]] = {}
    for module, targets in graph.items():
        _check_name(module)
        if isinstance(targets, (str, bytes)) or not isinstance(targets, Iterable):
            raise TypeError("dependencies must be an iterable of module names")
        adjacency.setdefault(module, set())
        for target in targets:
            _check_name(target)
            adjacency.setdefault(target, set())
            adjacency[module].add(target)
    return adjacency


def _check_name(name: object) -> None:
    if not isinstance(name, str):
        raise TypeError("module names must be strings")
    if not name:
        raise ValueError("module names must not be empty")


def _discover(base: Path, prefix: tuple[str, ...]) -> tuple[dict[str, str], set[str]]:
    """Return ``(module name -> relative path, unreadable directories)``."""
    files: dict[str, str] = {}
    errors: set[str] = set()

    def record_error(error: OSError) -> None:
        errors.add(Path(error.filename).relative_to(base).as_posix())

    for dirpath, dirnames, filenames in os.walk(base, onerror=record_error):
        dirnames[:] = sorted(
            name
            for name in dirnames
            if name not in SKIPPED_DIRS and name.isidentifier()
        )
        directory = Path(dirpath)
        for filename in sorted(filenames):
            stem, suffix = os.path.splitext(filename)
            if suffix != ".py" or not stem.isidentifier():
                continue
            path = directory / filename
            if path.is_symlink() or not path.is_file():
                continue
            relative = path.relative_to(base)
            parts = prefix + relative.parts[:-1]
            if stem != "__init__":
                parts += (stem,)
            if not parts:
                continue
            module = ".".join(parts)
            if stem == "__init__" or module not in files:
                files[module] = relative.as_posix()
    return files, errors


def _parse(path: Path) -> ast.Module | None:
    """Parse ``path``, returning ``None`` if it cannot be safely analysed."""
    try:
        info = path.lstat()
        if not stat.S_ISREG(info.st_mode) or info.st_size > MAX_FILE_BYTES:
            return None
        return ast.parse(path.read_bytes())
    except (OSError, SyntaxError, ValueError, RecursionError, MemoryError):
        return None


def _imports(
    tree: ast.Module, package: list[str], known: Mapping[str, str]
) -> Iterable[tuple[str, int]]:
    """Yield ``(internal module, line)`` for every import in ``tree``."""
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                target = _longest_known(alias.name, known)
                if target is not None:
                    yield target, node.lineno
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ""
            if node.level:
                keep = len(package) - node.level + 1
                if keep < 1:
                    continue
                base = ".".join(package[:keep] + ([base] if base else []))
            for alias in node.names:
                submodule = f"{base}.{alias.name}"
                target = (
                    submodule
                    if submodule in known
                    else _longest_known(base, known)
                )
                if target is not None:
                    yield target, node.lineno


def _longest_known(name: str, known: Mapping[str, str]) -> str | None:
    parts = name.split(".")
    for end in range(len(parts), 0, -1):
        candidate = ".".join(parts[:end])
        if candidate in known:
            return candidate
    return None
