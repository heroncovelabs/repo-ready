"""AST-based extraction of internal Python module dependencies.

Every ``*.py`` file maps to a dotted module name derived from its path
relative to the scanned root (``pkg/__init__.py`` is the package ``pkg``).
``import`` and ``from ... import`` statements are parsed with :mod:`ast` only,
never executed.  Relative imports are resolved against the importing module's
package, and absolute imports are resolved to the longest module name that
exists in the scanned tree; anything outside the tree and self-imports are
ignored.  Files that fail to parse are reported by path in ``syntax_errors``.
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

    modules: dict[str, str]
    edges: dict[str, tuple[str, ...]]
    syntax_errors: tuple[str, ...] = ()


def normalize_path(path: str) -> str:
    """Return ``path`` as a POSIX relative path without a leading ``./``."""
    return PurePosixPath(path.replace("\\", "/")).as_posix().removeprefix("./")


def module_name_for_path(path: str) -> str:
    """Return the dotted module name of the ``.py`` file at relative ``path``."""
    parts = list(PurePosixPath(normalize_path(path)).with_suffix("").parts)
    if parts and parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts)


def _resolve_relative(module: str, is_package: bool, level: int, name: str | None) -> str | None:
    package = module.split(".") if module else []
    if not is_package:
        package = package[:-1]
    if level - 1 > len(package):
        return None
    base = package[: len(package) - (level - 1)]
    if name:
        base.extend(name.split("."))
    return ".".join(base) or None


def _longest_known(name: str, known: Mapping[str, str]) -> str | None:
    parts = name.split(".")
    for end in range(len(parts), 0, -1):
        candidate = ".".join(parts[:end])
        if candidate in known:
            return candidate
    return None


def extract_dependencies(
    tree: ast.AST, module: str, is_package: bool, known: Mapping[str, str]
) -> tuple[str, ...]:
    """Return the sorted internal modules imported anywhere in ``tree``."""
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
            # ``from pkg import name`` depends on ``pkg.name`` when it is a module, else on ``pkg``.
            targets = [base if alias.name == "*" else f"{base}.{alias.name}" for alias in node.names]
        for target in targets:
            resolved = _longest_known(target, known)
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


def build_graph_from_sources(sources: Mapping[str, str | None]) -> DependencyGraph:
    """Build the graph from a mapping of relative ``.py`` path to source text.

    A ``None`` source marks an unreadable file and is reported like a syntax
    error.  When two paths map to the same module (``pkg.py`` and
    ``pkg/__init__.py``), the lexicographically first path wins.
    """
    modules: dict[str, str] = {}
    for path in sorted(normalize_path(p) for p in sources):
        modules.setdefault(module_name_for_path(path), path)
    normalized = {normalize_path(p): text for p, text in sources.items()}

    edges: dict[str, tuple[str, ...]] = {}
    errors: list[str] = []
    for module, path in sorted(modules.items()):
        tree = _parse(normalized[path], path)
        if tree is None:
            errors.append(path)
            edges[module] = ()
            continue
        is_package = PurePosixPath(path).name == "__init__.py"
        edges[module] = extract_dependencies(tree, module, is_package, modules)
    return DependencyGraph(dict(sorted(modules.items())), edges, tuple(sorted(errors)))


def build_graph(root: str | os.PathLike[str]) -> DependencyGraph:
    """Scan ``root`` for ``*.py`` files and build their internal import graph.

    Hidden directories, ``__pycache__`` and ``node_modules`` are skipped and
    symlinks are not followed.  Undecodable files count as syntax errors.
    """
    base = Path(root)
    if not base.is_dir():
        raise NotADirectoryError(f"not a directory: {base}")
    sources: dict[str, str | None] = {}
    for dirpath, dirnames, filenames in os.walk(base):
        dirnames[:] = sorted(d for d in dirnames if d not in SKIPPED_DIRS and not d.startswith("."))
        for filename in sorted(filenames):
            path = Path(dirpath, filename)
            if not filename.endswith(".py") or path.is_symlink():
                continue
            rel = path.relative_to(base).as_posix()
            try:
                sources[rel] = path.read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError):
                sources[rel] = None
    return build_graph_from_sources(sources)
