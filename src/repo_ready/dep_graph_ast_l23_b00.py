"""AST-based Python module dependency extraction using only the stdlib :mod:`ast`.

Each ``*.py`` file below ``package_dir`` maps to a dotted module name relative
to that directory (``pkg/__init__.py`` is ``pkg``, ``pkg/mod.py`` is
``pkg.mod``).  Every ``import`` and ``from ... import`` statement in a file,
including function-local ones, is resolved to the longest internal module it
names: absolute (package-local) imports are matched against the scanned
modules and relative imports are anchored at the importing module's package.
Imports of anything outside the tree, relative imports reaching beyond the
top-level package and self-imports are ignored.

Files that cannot be decoded or parsed stay in the graph as modules without
outgoing edges and are listed in ``parse_errors``.  All results are sorted, so
the graph depends only on the given sources.
"""

from __future__ import annotations

import ast
import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

SKIPPED_DIRS = frozenset({"__pycache__", "node_modules"})


@dataclass(frozen=True)
class DependencyGraph:
    """Internal import graph: ``edges`` maps each module to the modules it imports."""

    modules: Mapping[str, str]
    edges: Mapping[str, tuple[str, ...]]
    parse_errors: tuple[str, ...] = ()


def normalize_path(path: str) -> str:
    """Return ``path`` as a POSIX relative path without a leading ``./``."""
    parts = [part for part in str(path).replace("\\", "/").split("/") if part not in ("", ".")]
    return "/".join(parts)


def module_name_for_path(path: str, *, package_dir: str = "") -> tuple[str, bool] | None:
    """Return ``(module name, is_package)`` for a ``.py`` path, or ``None`` if it maps to no module.

    ``path`` is relative to the repository root; ``package_dir`` is the
    directory module names are relative to.  Paths outside ``package_dir``,
    non-Python files and a bare top-level ``__init__.py`` yield ``None``.
    """
    relative = PurePosixPath(normalize_path(path))
    prefix = normalize_path(package_dir)
    if prefix:
        try:
            relative = relative.relative_to(prefix)
        except ValueError:
            return None
    if relative.suffix != ".py":
        return None
    parts = list(relative.with_suffix("").parts)
    is_package = parts[-1] == "__init__"
    if is_package:
        parts.pop()
    if not parts or not all(part.isidentifier() for part in parts):
        return None
    return ".".join(parts), is_package


def _longest_internal(target: str, modules: Mapping[str, object]) -> str | None:
    parts = target.split(".")
    for end in range(len(parts), 0, -1):
        candidate = ".".join(parts[:end])
        if candidate in modules:
            return candidate
    return None


def _relative_base(module: str, is_package: bool, level: int) -> str | None:
    package_parts = module.split(".") if is_package else module.split(".")[:-1]
    keep = len(package_parts) - (level - 1)
    if keep <= 0:
        return None
    return ".".join(package_parts[:keep])


def extract_imports(
    tree: ast.AST, module: str, *, is_package: bool, modules: Mapping[str, object]
) -> tuple[str, ...]:
    """Return the sorted internal modules imported anywhere in ``tree``."""
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            targets = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                base = _relative_base(module, is_package, node.level)
                if base is None:
                    continue
                if node.module:
                    base = f"{base}.{node.module}"
            else:
                base = node.module or ""
            targets = [
                base if alias.name == "*" else f"{base}.{alias.name}" for alias in node.names
            ]
        else:
            continue
        for target in targets:
            resolved = _longest_internal(target, modules)
            if resolved is not None and resolved != module:
                found.add(resolved)
    return tuple(sorted(found))


def _parse(source: str | None, path: str) -> ast.Module | None:
    if source is None:
        return None
    try:
        return ast.parse(source, filename=path)
    except (SyntaxError, ValueError):
        return None


def build_graph_from_sources(
    sources: Mapping[str, str | None], *, package_dir: str = ""
) -> DependencyGraph:
    """Build the import graph from a mapping of relative file path to source text.

    A ``None`` source marks an unreadable file and is reported like a syntax
    error.  When two paths map to the same module (``pkg.py`` and
    ``pkg/__init__.py``), the lexicographically first path wins.
    """
    modules: dict[str, str] = {}
    packages: dict[str, bool] = {}
    for path in sorted(normalize_path(raw) for raw in sources):
        named = module_name_for_path(path, package_dir=package_dir)
        if named is not None and named[0] not in modules:
            modules[named[0]] = path
            packages[named[0]] = named[1]
    by_path = {normalize_path(raw): text for raw, text in sources.items()}

    edges: dict[str, tuple[str, ...]] = {}
    parse_errors: list[str] = []
    for module in sorted(modules):
        path = modules[module]
        tree = _parse(by_path[path], path)
        if tree is None:
            parse_errors.append(path)
            edges[module] = ()
            continue
        edges[module] = extract_imports(tree, module, is_package=packages[module], modules=modules)
    return DependencyGraph(modules=modules, edges=edges, parse_errors=tuple(sorted(parse_errors)))


def build_dependency_graph(root: str | os.PathLike[str], *, package_dir: str = "src") -> DependencyGraph:
    """Scan ``root / package_dir`` for Python files and build their import graph.

    Symlinks are not followed and ``__pycache__``, ``node_modules`` and hidden
    directories are skipped.  Paths in the result are relative to ``root``;
    undecodable files are reported in ``parse_errors``.
    """
    base = Path(root)
    source_root = base / normalize_path(package_dir)
    if not source_root.is_dir():
        raise NotADirectoryError(f"not a directory: {source_root}")

    sources: dict[str, str | None] = {}
    for directory, subdirs, files in os.walk(source_root):
        subdirs[:] = sorted(d for d in subdirs if d not in SKIPPED_DIRS and not d.startswith("."))
        for name in sorted(files):
            file_path = Path(directory) / name
            if not name.endswith(".py") or file_path.is_symlink():
                continue
            relative = file_path.relative_to(base).as_posix()
            try:
                sources[relative] = file_path.read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError):
                sources[relative] = None
    return build_graph_from_sources(sources, package_dir=package_dir)
