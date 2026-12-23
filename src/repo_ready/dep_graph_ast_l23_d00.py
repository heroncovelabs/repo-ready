"""AST-based extraction of internal Python module dependencies.

``build_module_graph`` walks every regular ``*.py`` file below a source root
(without following symlinks, skipping ``__pycache__``, ``node_modules`` and
hidden directories) and maps each file to a dotted module name relative to
that root (``pkg/__init__.py`` is ``pkg``).  ``build_module_graph_from_sources``
does the same for an in-memory mapping of POSIX paths to source text.

Every ``import`` and ``from ... import`` statement in a file, including
function-local ones, is resolved with the standard library :mod:`ast` module
only: relative imports are anchored at the importing module's package, and
each imported name is resolved to the longest internal module it names
(``from pkg import sub`` depends on ``pkg.sub`` when that module exists,
otherwise on ``pkg``).  Imports of modules outside the tree and a module
importing itself are ignored.  Files that cannot be read or parsed are listed
by relative path in ``parse_errors`` and contribute a node without edges.
Every collection in the result is sorted, so the graph depends only on input.
"""

from __future__ import annotations

import ast
import os
import stat
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Iterable, Mapping

SKIPPED_DIRS = frozenset({"__pycache__", "node_modules"})
MAX_FILE_BYTES = 2_000_000


@dataclass(frozen=True)
class ModuleGraph:
    """Internal import graph: ``edges[a]`` lists the modules ``a`` imports."""

    modules: dict[str, str] = field(default_factory=dict)
    edges: dict[str, tuple[str, ...]] = field(default_factory=dict)
    parse_errors: tuple[str, ...] = ()

    @property
    def node_count(self) -> int:
        return len(self.modules)

    @property
    def edge_count(self) -> int:
        return sum(len(targets) for targets in self.edges.values())

    def module_for_path(self, path: str) -> str | None:
        """Return the module defined by the relative POSIX ``path``, if any."""
        normalized = normalize_path(path)
        for name, module_path in self.modules.items():
            if module_path == normalized:
                return name
        return None


def normalize_path(path: str | os.PathLike[str]) -> str:
    """Return ``path`` as a POSIX relative path without empty or ``.`` parts."""
    text = str(path).replace("\\", "/")
    parts = [part for part in PurePosixPath(text).parts if part not in ("", ".")]
    return "/".join(parts)


def module_name_for_path(path: str) -> tuple[str, bool] | None:
    """Map a relative ``*.py`` path to ``(dotted module name, is_package)``.

    Returns ``None`` for non-Python files, absolute paths, paths escaping the
    root or components that are not valid identifiers.
    """
    normalized = normalize_path(path)
    pure = PurePosixPath(normalized)
    if not normalized or str(path).startswith("/") or pure.suffix != ".py" or ".." in pure.parts:
        return None
    parts = list(pure.parts[:-1])
    stem = pure.stem
    is_package = stem == "__init__"
    if not is_package:
        parts.append(stem)
    if not parts or not all(part.isidentifier() for part in parts):
        return None
    return ".".join(parts), is_package


def _anchor_package(module: str, is_package: bool, level: int) -> str | None:
    parts = module.split(".")
    if not is_package:
        parts = parts[:-1]
    drop = level - 1
    if drop > len(parts):
        return None
    if drop:
        parts = parts[:-drop]
    return ".".join(parts)


def imported_names(tree: ast.AST, module: str, is_package: bool) -> list[str]:
    """Return the sorted absolute candidate module names imported in ``tree``.

    ``from X import a`` yields the candidate ``X.a`` (which resolves to ``X``
    when ``a`` is not a submodule) and ``from X import *`` yields ``X``;
    relative imports that climb above the top-level package are dropped.
    """
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                names.add(alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                anchor = _anchor_package(module, is_package, node.level)
                if anchor is None:
                    continue
                base = ".".join(part for part in (anchor, node.module or "") if part)
            else:
                base = node.module or ""
            for alias in node.names:
                if alias.name == "*":
                    if base:
                        names.add(base)
                else:
                    names.add(f"{base}.{alias.name}" if base else alias.name)
    return sorted(names)


def _resolve(candidate: str, known: Mapping[str, str]) -> str | None:
    parts = candidate.split(".")
    while parts:
        name = ".".join(parts)
        if name in known:
            return name
        parts.pop()
    return None


def build_module_graph_from_sources(sources: Mapping[str, str | bytes]) -> ModuleGraph:
    """Build a :class:`ModuleGraph` from relative POSIX paths mapped to source."""
    modules: dict[str, str] = {}
    packages: dict[str, bool] = {}
    for raw_path in sorted(sources, key=normalize_path):
        mapped = module_name_for_path(raw_path)
        if mapped is None:
            continue
        name, is_package = mapped
        path = normalize_path(raw_path)
        if name in modules and modules[name] <= path:
            continue
        modules[name] = path
        packages[name] = is_package

    by_path = {normalize_path(p): src for p, src in sources.items()}
    edges: dict[str, tuple[str, ...]] = {}
    errors: list[str] = []
    for name in sorted(modules):
        path = modules[name]
        try:
            tree = ast.parse(by_path[path], filename=path)
        except (SyntaxError, ValueError):
            errors.append(path)
            edges[name] = ()
            continue
        targets: set[str] = set()
        for candidate in imported_names(tree, name, packages[name]):
            resolved = _resolve(candidate, modules)
            if resolved is not None and resolved != name:
                targets.add(resolved)
        edges[name] = tuple(sorted(targets))
    return ModuleGraph(modules=dict(sorted(modules.items())), edges=edges, parse_errors=tuple(sorted(errors)))


def _iter_python_files(source_root: Path) -> Iterable[tuple[str, Path]]:
    for current, dirnames, filenames in os.walk(source_root, followlinks=False):
        dirnames[:] = sorted(d for d in dirnames if d not in SKIPPED_DIRS and not d.startswith("."))
        for filename in sorted(filenames):
            if not filename.endswith(".py") or filename.startswith("."):
                continue
            full = Path(current) / filename
            rel = full.relative_to(source_root).as_posix()
            yield rel, full


def build_module_graph(root: str | os.PathLike[str]) -> ModuleGraph:
    """Build the internal import graph of every module below ``root``.

    Raises ``NotADirectoryError`` when ``root`` is not a directory.
    """
    base = Path(root)
    if not base.is_dir():
        raise NotADirectoryError("root is not a directory")
    sources: dict[str, str | bytes] = {}
    unreadable: list[str] = []
    for rel, full in _iter_python_files(base):
        try:
            info = full.lstat()
            if not stat.S_ISREG(info.st_mode) or info.st_size > MAX_FILE_BYTES:
                if stat.S_ISREG(info.st_mode):
                    unreadable.append(rel)
                continue
            sources[rel] = full.read_bytes()
        except OSError:
            unreadable.append(rel)
    graph = build_module_graph_from_sources(sources)
    if not unreadable:
        return graph
    modules = dict(graph.modules)
    edges = dict(graph.edges)
    for rel in unreadable:
        mapped = module_name_for_path(rel)
        if mapped is not None and mapped[0] not in modules:
            modules[mapped[0]] = rel
            edges[mapped[0]] = ()
    return ModuleGraph(
        modules=dict(sorted(modules.items())),
        edges=dict(sorted(edges.items())),
        parse_errors=tuple(sorted(set(graph.parse_errors) | set(unreadable))),
    )
