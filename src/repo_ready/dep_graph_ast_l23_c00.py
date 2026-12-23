"""AST-based extraction of internal Python module dependencies.

Source files are mapped to dotted module names from their POSIX paths relative
to the scanned root (``pkg/__init__.py`` is ``pkg``, ``pkg/mod.py`` is
``pkg.mod``).  Every ``import`` and ``from ... import`` statement, including
relative ones, is resolved with the stdlib :mod:`ast` module to the longest
internal module it names.  Imports of modules outside the scanned set and a
module importing itself are ignored.  Files that fail to parse are reported by
path and contribute a node without edges.
"""

from __future__ import annotations

import ast
import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

SKIPPED_DIRS = frozenset({"__pycache__", "node_modules"})


@dataclass(frozen=True)
class DependencyGraph:
    """Internal import graph: ``edges`` maps each module to the modules it imports."""

    modules: dict[str, str] = field(default_factory=dict)
    edges: dict[str, tuple[str, ...]] = field(default_factory=dict)
    syntax_errors: tuple[str, ...] = ()


def normalize_path(path: str | os.PathLike[str]) -> str:
    """Return ``path`` as a POSIX relative path without a leading ``./``."""
    return PurePosixPath(str(path).replace("\\", "/")).as_posix().removeprefix("./")


def module_name_for_path(path: str | os.PathLike[str]) -> str:
    """Return the dotted module name for a relative ``*.py`` path."""
    parts = list(PurePosixPath(normalize_path(path)).with_suffix("").parts)
    if len(parts) > 1 and parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts)


def _resolve_relative(module: str, is_package: bool, level: int, name: str | None) -> str | None:
    package = module.split(".") if is_package else module.split(".")[:-1]
    if level > len(package):
        return None  # beyond the top-level package
    base = package[: len(package) - (level - 1)]
    if name:
        base = base + name.split(".")
    return ".".join(base)


def _longest_internal(name: str, known: frozenset[str]) -> str | None:
    parts = name.split(".")
    for end in range(len(parts), 0, -1):
        candidate = ".".join(parts[:end])
        if candidate in known:
            return candidate
    return None


def extract_dependencies(tree: ast.AST, module: str, is_package: bool, known: frozenset[str]) -> set[str]:
    """Return the internal modules imported anywhere in ``tree``."""
    found: set[str] = set()
    for node in ast.walk(tree):
        targets: list[str] = []
        if isinstance(node, ast.Import):
            targets = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                base = _resolve_relative(module, is_package, node.level, node.module)
            else:
                base = node.module
            if base is None:
                continue
            # ``from pkg import sub`` depends on ``pkg.sub`` when it is a module.
            targets = [f"{base}.{alias.name}" for alias in node.names if alias.name != "*"] or [base]
        for target in targets:
            resolved = _longest_internal(target, known)
            if resolved is not None and resolved != module:
                found.add(resolved)
    return found


def build_graph_from_sources(sources: Mapping[str, str]) -> DependencyGraph:
    """Build a graph from a mapping of relative ``*.py`` paths to source text.

    When two paths map to the same module name the lexicographically first wins.
    """
    modules: dict[str, str] = {}
    for path in sorted(normalize_path(p) for p in sources):
        modules.setdefault(module_name_for_path(path), path)
    texts = {normalize_path(p): text for p, text in sources.items()}
    known = frozenset(modules)

    edges: dict[str, tuple[str, ...]] = {}
    errors: list[str] = []
    for module, path in sorted(modules.items()):
        try:
            tree = ast.parse(texts[path], filename=path)
        except (SyntaxError, ValueError):
            errors.append(path)
            edges[module] = ()
            continue
        is_package = PurePosixPath(path).name == "__init__.py"
        edges[module] = tuple(sorted(extract_dependencies(tree, module, is_package, known)))
    return DependencyGraph(modules=dict(sorted(modules.items())), edges=edges, syntax_errors=tuple(sorted(errors)))


def build_dependency_graph(root: str | os.PathLike[str]) -> DependencyGraph:
    """Scan ``*.py`` files below ``root`` (skipping hidden and cache dirs) and build the graph."""
    base = Path(root)
    if not base.is_dir():
        raise NotADirectoryError("root is not a directory")
    sources: dict[str, str] = {}
    for dirpath, dirnames, filenames in os.walk(base):
        dirnames[:] = [d for d in dirnames if d not in SKIPPED_DIRS and not d.startswith(".")]
        for filename in filenames:
            if not filename.endswith(".py"):
                continue
            path = Path(dirpath) / filename
            rel = path.relative_to(base).as_posix()
            try:
                sources[rel] = path.read_bytes().decode("utf-8", errors="replace")
            except OSError:
                continue
    return build_graph_from_sources(sources)
