"""AST-based extraction of internal Python module dependencies.

``build_dependency_graph`` walks every ``*.py`` file below a source root
(skipping ``__pycache__`` and hidden directories, never following symlinks),
maps each file to a dotted module name relative to that root (``__init__``
names its package) and parses it with the stdlib :mod:`ast` module.  Every
``import`` and ``from ... import`` statement, including relative ones, is
resolved to the longest module that exists inside the tree; external imports
and self-imports are dropped.  Files that fail to parse stay in the graph as
modules without dependencies and are listed in ``parse_errors``.
"""

from __future__ import annotations

import ast
import os
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

SKIPPED_DIRS = frozenset({"__pycache__"})


@dataclass(frozen=True)
class DependencyGraph:
    """Internal import graph: ``edges`` maps each module to the modules it imports."""

    modules: dict[str, str]
    edges: dict[str, tuple[str, ...]]
    parse_errors: tuple[str, ...]

    @property
    def edge_count(self) -> int:
        return sum(len(targets) for targets in self.edges.values())


def module_name_for_path(relpath: str) -> str | None:
    """Return the dotted module name of a POSIX ``relpath`` ending in ``.py``, if valid."""
    path = PurePosixPath(relpath.replace("\\", "/"))
    if path.suffix != ".py" or path.is_absolute():
        return None
    parts = list(path.with_suffix("").parts)
    if parts and parts[-1] == "__init__":
        parts.pop()
    if not parts or not all(part.isidentifier() for part in parts):
        return None
    return ".".join(parts)


def imported_names(tree: ast.AST, module: str, *, is_package: bool = False) -> list[str]:
    """Return the sorted absolute dotted names referenced by imports in ``tree``.

    ``from X import y`` yields both ``X.y`` (in case ``y`` is a submodule) and
    ``X``; relative imports are resolved against ``module``'s package and
    ignored when they climb above the top-level package.
    """
    package_parts = module.split(".") if is_package else module.split(".")[:-1]
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                if node.level - 1 > len(package_parts):
                    continue
                base_parts = package_parts[: len(package_parts) - (node.level - 1)]
                base = ".".join(base_parts + ([node.module] if node.module else []))
            else:
                base = node.module or ""
            if base:
                names.add(base)
            for alias in node.names:
                if alias.name != "*":
                    names.add(f"{base}.{alias.name}" if base else alias.name)
    return sorted(names)


def resolve_internal(name: str, modules: dict[str, str] | set[str]) -> str | None:
    """Return the longest prefix of dotted ``name`` that is a known module."""
    parts = name.split(".")
    for end in range(len(parts), 0, -1):
        candidate = ".".join(parts[:end])
        if candidate in modules:
            return candidate
    return None


def build_dependency_graph(root: str | os.PathLike[str]) -> DependencyGraph:
    """Parse every Python module below ``root`` and return its internal import graph.

    When two files map to the same module (``pkg.py`` and ``pkg/__init__.py``)
    the lexicographically first path wins.  Raises ``NotADirectoryError`` if
    ``root`` is not a directory.
    """
    base = Path(root)
    if not base.is_dir():
        raise NotADirectoryError(f"not a directory: {base}")

    modules: dict[str, str] = {}
    trees: dict[str, ast.AST] = {}
    errors: list[str] = []
    for relpath in _python_files(base):
        module = module_name_for_path(relpath)
        if module is None or module in modules:
            continue
        modules[module] = relpath
        try:
            source = (base / relpath).read_bytes()
            trees[module] = ast.parse(source, filename=relpath)
        except (OSError, SyntaxError, ValueError):
            errors.append(relpath)

    edges: dict[str, tuple[str, ...]] = {}
    for module in sorted(modules):
        targets: set[str] = set()
        tree = trees.get(module)
        if tree is not None:
            is_package = PurePosixPath(modules[module]).name == "__init__.py"
            for name in imported_names(tree, module, is_package=is_package):
                target = resolve_internal(name, modules)
                if target is not None and target != module:
                    targets.add(target)
        edges[module] = tuple(sorted(targets))
    return DependencyGraph(
        modules=dict(sorted(modules.items())),
        edges=edges,
        parse_errors=tuple(sorted(errors)),
    )


def _python_files(base: Path) -> list[str]:
    found: list[str] = []
    for dirpath, dirnames, filenames in os.walk(base):
        dirnames[:] = sorted(
            name for name in dirnames if name not in SKIPPED_DIRS and not name.startswith(".")
        )
        rel_dir = Path(dirpath).relative_to(base)
        for filename in filenames:
            path = Path(dirpath) / filename
            if filename.endswith(".py") and path.is_file() and not path.is_symlink():
                found.append((rel_dir / filename).as_posix())
    return sorted(found)
