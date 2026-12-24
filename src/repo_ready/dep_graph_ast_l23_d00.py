"""AST-based extraction of internal Python module dependencies.

Each ``*.py`` file maps to a dotted module name derived from its POSIX path
relative to the analyzed root (``pkg/__init__.py`` is ``pkg``, ``pkg/mod.py``
is ``pkg.mod``).  Every ``import`` and ``from ... import`` statement in a file,
including nested ones, is resolved with the stdlib :mod:`ast` module only:
relative imports are anchored at the importing module's package and absolute
imports are matched against the package-local modules.  Each import resolves
to the longest known module it names; imports of anything outside the tree and
self-imports are ignored.  Files that fail to parse are recorded by path.
"""

from __future__ import annotations

import ast
import os
from collections.abc import Container, Mapping
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

SKIPPED_DIRS = frozenset({"__pycache__", "node_modules"})


@dataclass(frozen=True)
class ModuleGraph:
    """Internal dependency graph: each module maps to the modules it imports."""

    modules: dict[str, str]
    edges: dict[str, tuple[str, ...]]
    syntax_errors: tuple[str, ...] = ()


def module_name_for_path(rel_path: str) -> tuple[str, bool] | None:
    """Return ``(module name, is_package)`` for a relative ``.py`` path, or ``None``.

    ``None`` is returned for non-Python files, a top-level ``__init__.py`` and
    paths whose components are not valid identifiers.
    """
    path = PurePosixPath(rel_path.replace("\\", "/"))
    if path.suffix != ".py" or path.is_absolute():
        return None
    parts = [*path.parent.parts, path.stem]
    is_package = parts[-1] == "__init__"
    if is_package:
        parts.pop()
    if not parts or not all(part.isidentifier() for part in parts):
        return None
    return ".".join(parts), is_package


def _resolve(name: str, known_modules: Container[str]) -> str | None:
    parts = name.split(".")
    for end in range(len(parts), 0, -1):
        candidate = ".".join(parts[:end])
        if candidate in known_modules:
            return candidate
    return None


def _relative_base(module: str, is_package: bool, level: int, name: str | None) -> str | None:
    package_parts = module.split(".") if is_package else module.split(".")[:-1]
    if level - 1 > len(package_parts):
        return None
    anchor = package_parts[: len(package_parts) - (level - 1)]
    if name:
        anchor.extend(name.split("."))
    return ".".join(anchor) or None


def extract_dependencies(
    source: str | bytes,
    module: str,
    *,
    is_package: bool,
    known_modules: Container[str],
) -> list[str]:
    """Return the sorted internal modules imported by ``source``.

    Raises ``SyntaxError`` (or ``ValueError`` for null bytes) when ``source``
    cannot be parsed.
    """
    tree = ast.parse(source)
    found: set[str] = set()
    for node in ast.walk(tree):
        candidates: list[str] = []
        if isinstance(node, ast.Import):
            candidates = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                base = _relative_base(module, is_package, node.level, node.module)
            else:
                base = node.module
            if base is None:
                continue
            # ``from base import name`` resolves to ``base.name`` when that is a
            # module and falls back to ``base`` otherwise.
            candidates = [base if alias.name == "*" else f"{base}.{alias.name}" for alias in node.names]
        for candidate in candidates:
            resolved = _resolve(candidate, known_modules)
            if resolved is not None and resolved != module:
                found.add(resolved)
    return sorted(found)


def build_graph_from_sources(sources: Mapping[str, str | bytes]) -> ModuleGraph:
    """Build a :class:`ModuleGraph` from a mapping of relative path to source.

    When two paths map to the same module (``pkg.py`` and ``pkg/__init__.py``)
    the lexicographically first path wins.
    """
    entries: dict[str, tuple[str, bool]] = {}
    for rel_path in sorted(sources):
        named = module_name_for_path(rel_path)
        if named is not None and named[0] not in entries:
            entries[named[0]] = (rel_path, named[1])

    modules = {name: PurePosixPath(path.replace("\\", "/")).as_posix() for name, (path, _) in entries.items()}
    edges: dict[str, tuple[str, ...]] = {}
    syntax_errors: list[str] = []
    for name, (rel_path, is_package) in sorted(entries.items()):
        try:
            deps = extract_dependencies(sources[rel_path], name, is_package=is_package, known_modules=modules)
        except (SyntaxError, ValueError):
            syntax_errors.append(modules[name])
            deps = []
        edges[name] = tuple(deps)
    return ModuleGraph(modules=modules, edges=edges, syntax_errors=tuple(sorted(syntax_errors)))


def build_graph(root: str | os.PathLike[str]) -> ModuleGraph:
    """Build a :class:`ModuleGraph` for every ``*.py`` file below ``root``.

    Hidden directories, ``__pycache__`` and ``node_modules`` are skipped and
    symlinks are not followed.  Raises ``NotADirectoryError`` if ``root`` is
    not a directory.
    """
    base = Path(root)
    if not base.is_dir():
        raise NotADirectoryError("root is not a directory")
    sources: dict[str, bytes] = {}
    for dirpath, dirnames, filenames in os.walk(base):
        dirnames[:] = sorted(d for d in dirnames if not d.startswith(".") and d not in SKIPPED_DIRS)
        for filename in sorted(filenames):
            path = Path(dirpath) / filename
            if filename.endswith(".py") and path.is_file() and not path.is_symlink():
                sources[path.relative_to(base).as_posix()] = path.read_bytes()
    return build_graph_from_sources(sources)
