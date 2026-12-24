"""AST-based dependency extraction for the Python modules of a repository.

Every ``*.py`` file maps to a dotted module name derived from its POSIX path
relative to the scanned root (``pkg/__init__.py`` is ``pkg``, ``pkg/a.py`` is
``pkg.a``).  ``import`` and ``from ... import`` statements anywhere in a file
are resolved, relative imports included, to the longest internal module they
name; imports of anything outside the scanned tree and self-imports are
ignored.  Only the standard library :mod:`ast` module is used, so no code is
ever executed.

Files that cannot be decoded or parsed are reported by path in
``DependencyGraph.syntax_errors`` and contribute a node without edges.
"""

from __future__ import annotations

import ast
import os
from collections.abc import Collection, Mapping
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

SKIPPED_DIRS = frozenset({"__pycache__", "node_modules"})


@dataclass(frozen=True)
class DependencyGraph:
    """Internal import graph: ``edges`` maps each module to the modules it imports."""

    modules: dict[str, str]
    edges: dict[str, tuple[str, ...]]
    syntax_errors: tuple[str, ...] = ()


def normalize_path(path: str) -> str:
    """Return ``path`` as a POSIX relative path without ``./`` segments."""
    return PurePosixPath(str(path).replace("\\", "/")).as_posix().removeprefix("./")


def module_name_for_path(path: str) -> str | None:
    """Return the dotted module name for a relative ``*.py`` path, or ``None``."""
    pure = PurePosixPath(normalize_path(path))
    if pure.suffix != ".py" or pure.is_absolute() or ".." in pure.parts:
        return None
    parts = list(pure.with_suffix("").parts)
    if parts[-1] == "__init__":
        parts.pop()
    if not parts or not all(part.isidentifier() for part in parts):
        return None
    return ".".join(parts)


def _package_parts(module: str, is_package: bool) -> list[str]:
    parts = module.split(".")
    return parts if is_package else parts[:-1]


def _resolve_relative(module: str, is_package: bool, level: int, target: str | None) -> str | None:
    package = _package_parts(module, is_package)
    keep = len(package) - (level - 1)
    if keep < 1:
        return None
    base = package[:keep]
    if target:
        base.append(target)
    return ".".join(base)


def extract_import_names(source: str, module: str, *, is_package: bool = False) -> set[str]:
    """Return the absolute dotted names imported by ``source``.

    ``from X import y`` yields ``X.y`` because ``y`` may be a submodule or an
    attribute; :func:`resolve_internal` later falls back to ``X`` when it is
    not a module.  ``from X import *`` yields ``X``.
    Relative imports are resolved against ``module``; those reaching beyond
    the top-level package are dropped.  Raises :class:`SyntaxError` (or
    :class:`ValueError` for null bytes) when ``source`` does not parse.
    """
    names: set[str] = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                base = _resolve_relative(module, is_package, node.level, node.module)
            else:
                base = node.module
            if base is None:
                continue
            names.update(base if alias.name == "*" else f"{base}.{alias.name}" for alias in node.names)
    return names


def resolve_internal(name: str, known: Collection[str]) -> str | None:
    """Return the longest prefix of dotted ``name`` that is a known module."""
    parts = name.split(".")
    for end in range(len(parts), 0, -1):
        candidate = ".".join(parts[:end])
        if candidate in known:
            return candidate
    return None


def build_graph_from_sources(sources: Mapping[str, str]) -> DependencyGraph:
    """Build the graph from a mapping of relative file path to source text.

    Paths that do not name a valid module are ignored.  When two paths map to
    the same module (``pkg.py`` and ``pkg/__init__.py``) the lexicographically
    first path wins.
    """
    modules: dict[str, str] = {}
    for path in sorted(normalize_path(p) for p in sources):
        module = module_name_for_path(path)
        if module is not None and module not in modules:
            modules[module] = path
    normalized = {normalize_path(p): text for p, text in sources.items()}
    known = set(modules)

    edges: dict[str, tuple[str, ...]] = {}
    errors: list[str] = []
    for module in sorted(modules):
        path = modules[module]
        is_package = PurePosixPath(path).name == "__init__.py"
        try:
            names = extract_import_names(normalized[path], module, is_package=is_package)
        except (SyntaxError, ValueError):
            errors.append(path)
            names = set()
        targets = {resolve_internal(name, known) for name in names}
        targets.discard(None)
        targets.discard(module)
        edges[module] = tuple(sorted(targets))
    return DependencyGraph(modules=dict(sorted(modules.items())), edges=edges, syntax_errors=tuple(errors))


def build_graph_from_directory(root: str | os.PathLike[str]) -> DependencyGraph:
    """Scan ``root`` for ``*.py`` files and build their dependency graph.

    Hidden directories, ``__pycache__``, ``node_modules`` and symlinks are
    skipped.  Files that are not valid UTF-8 are reported as syntax errors.
    """
    base = Path(root)
    if not base.is_dir():
        raise NotADirectoryError(f"not a directory: {root}")
    sources: dict[str, str] = {}
    for dirpath, dirnames, filenames in os.walk(base):
        dirnames[:] = sorted(d for d in dirnames if not d.startswith(".") and d not in SKIPPED_DIRS)
        for filename in sorted(filenames):
            full = Path(dirpath) / filename
            if not filename.endswith(".py") or full.is_symlink():
                continue
            rel = full.relative_to(base).as_posix()
            try:
                sources[rel] = full.read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError):
                # A null byte never parses, so the file is reported as a syntax error.
                sources[rel] = "\0"
    return build_graph_from_sources(sources)
