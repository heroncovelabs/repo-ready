"""AST-based module dependency extraction for a Python source tree.

``build_dependency_graph`` walks every ``*.py`` file below ``root`` (sorted,
skipping ``__pycache__`` and hidden directories, never following symlinks),
maps each file to a dotted module name relative to ``root`` (``__init__``
denotes its package) and parses it with :mod:`ast` only, never importing it.

Every ``import`` and ``from ... import`` statement in a file, including nested
ones, is resolved to the longest *package-local* module it names: relative
imports are anchored at the importing module's package, and absolute imports
are kept only when they name a module inside the tree.  Third-party and
stdlib imports, relative imports escaping the tree, and self-imports are
ignored.  Files that fail to parse stay in the graph as nodes without edges
and are listed in ``parse_errors``.
"""

from __future__ import annotations

import ast
import os
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

SKIPPED_DIRS = frozenset({"__pycache__"})


@dataclass(frozen=True)
class DependencyGraph:
    """Internal import graph: ``edges[a]`` lists the modules ``a`` imports."""

    modules: dict[str, str] = field(default_factory=dict)
    edges: dict[str, tuple[str, ...]] = field(default_factory=dict)
    parse_errors: tuple[str, ...] = ()


def module_name_for_path(rel_path: str) -> tuple[str, bool]:
    """Return ``(module name, is_package)`` for a POSIX path relative to the root."""
    parts = list(PurePosixPath(rel_path).with_suffix("").parts)
    is_package = parts[-1] == "__init__"
    if is_package:
        parts.pop()
    return ".".join(parts), is_package


def _resolve_relative(module: str, is_package: bool, level: int, target: str | None) -> str | None:
    package = module.split(".") if module else []
    if not is_package:
        package = package[:-1]
    if level - 1 > len(package):
        return None
    base = package[: len(package) - (level - 1)]
    if target:
        base += target.split(".")
    return ".".join(base) or None


def _longest_known(name: str, known: set[str] | frozenset[str]) -> str | None:
    parts = name.split(".")
    for end in range(len(parts), 0, -1):
        candidate = ".".join(parts[:end])
        if candidate in known:
            return candidate
    return None


def extract_imports(
    source: str,
    module: str,
    *,
    is_package: bool = False,
    known_modules: set[str] | frozenset[str],
) -> set[str]:
    """Return the modules in ``known_modules`` that ``source`` imports.

    Raises :class:`SyntaxError` when ``source`` is not valid Python.
    """
    found: set[str] = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            targets = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                base = _resolve_relative(module, is_package, node.level, node.module)
            else:
                base = node.module
            if base is None:
                continue
            # ``from pkg import sub`` may name a submodule rather than an attribute.
            targets = [f"{base}.{alias.name}" for alias in node.names if alias.name != "*"]
            targets.append(base)
        else:
            continue
        for target in targets:
            resolved = _longest_known(target, known_modules)
            if resolved is not None and resolved != module:
                found.add(resolved)
    return found


def _iter_python_files(base: Path) -> list[str]:
    paths: list[str] = []
    for dirpath, dirnames, filenames in os.walk(base):
        dirnames[:] = sorted(d for d in dirnames if d not in SKIPPED_DIRS and not d.startswith("."))
        for filename in sorted(filenames):
            path = Path(dirpath) / filename
            if filename.endswith(".py") and not path.is_symlink() and path.is_file():
                paths.append(path.relative_to(base).as_posix())
    return sorted(paths)


def build_dependency_graph(root: str | os.PathLike[str]) -> DependencyGraph:
    """Parse every Python file below ``root`` and return its internal import graph.

    When two files map to the same module (``pkg.py`` and ``pkg/__init__.py``)
    the lexicographically first path wins.  Raises ``NotADirectoryError`` if
    ``root`` is not a directory.
    """
    base = Path(root)
    if not base.is_dir():
        raise NotADirectoryError(f"not a directory: {root}")

    modules: dict[str, str] = {}
    packages: set[str] = set()
    for rel_path in _iter_python_files(base):
        module, is_package = module_name_for_path(rel_path)
        if module and module not in modules:
            modules[module] = rel_path
            if is_package:
                packages.add(module)

    known = frozenset(modules)
    edges: dict[str, tuple[str, ...]] = {}
    parse_errors: list[str] = []
    for module in sorted(modules):
        rel_path = modules[module]
        try:
            source = (base / rel_path).read_text(encoding="utf-8")
            imports = extract_imports(source, module, is_package=module in packages, known_modules=known)
        except (OSError, UnicodeDecodeError, SyntaxError, ValueError):
            parse_errors.append(rel_path)
            imports = set()
        edges[module] = tuple(sorted(imports))

    return DependencyGraph(
        modules=dict(sorted(modules.items())),
        edges=edges,
        parse_errors=tuple(sorted(parse_errors)),
    )
