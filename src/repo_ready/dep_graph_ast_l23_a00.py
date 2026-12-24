"""AST-based extraction of internal Python module dependencies.

``build_dependency_graph`` walks every ``*.py`` file below a source root
(skipping ``__pycache__`` and hidden directories, never following symlinks),
maps each file to a dotted module name relative to that root (``__init__``
denotes its package) and parses it with the stdlib :mod:`ast` module only.

Every ``import`` and ``from ... import`` statement, including relative and
function-local ones, is resolved to the longest module that exists in the
tree.  Imports of anything outside the tree and a module importing itself are
ignored.  Files that cannot be decoded or parsed are reported by relative
path and contribute a node without edges.  All output is sorted, so it depends
only on the files on disk.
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
    syntax_errors: tuple[str, ...] = ()


def module_name_for(rel_path: str) -> str:
    """Return the dotted module name of a POSIX path relative to the source root."""
    parts = list(PurePosixPath(rel_path.replace("\\", "/")).with_suffix("").parts)
    if parts and parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts)


def resolve_imports(tree: ast.AST, module: str, *, is_package: bool, known: frozenset[str] | set[str]) -> set[str]:
    """Return the modules from ``known`` that ``tree`` (the AST of ``module``) imports."""
    package_parts = module.split(".") if module else []
    if not is_package:
        package_parts = package_parts[:-1]

    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                _add_longest(alias.name, known, found)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                if node.level - 1 > len(package_parts):
                    continue
                base_parts = package_parts[: len(package_parts) - (node.level - 1)]
                if node.module:
                    base_parts = base_parts + node.module.split(".")
            else:
                base_parts = node.module.split(".") if node.module else []
            base = ".".join(base_parts)
            for alias in node.names:
                candidate = f"{base}.{alias.name}" if base else alias.name
                if alias.name != "*" and candidate in known:
                    found.add(candidate)
                elif base:
                    _add_longest(base, known, found)
    found.discard(module)
    return found


def _add_longest(dotted: str, known: frozenset[str] | set[str], found: set[str]) -> None:
    parts = dotted.split(".")
    for end in range(len(parts), 0, -1):
        candidate = ".".join(parts[:end])
        if candidate in known:
            found.add(candidate)
            return


def _discover(source_root: Path) -> dict[str, str]:
    modules: dict[str, str] = {}
    for dirpath, dirnames, filenames in os.walk(source_root):
        dirnames[:] = sorted(d for d in dirnames if d not in SKIPPED_DIRS and not d.startswith("."))
        for name in sorted(filenames):
            path = Path(dirpath, name)
            if not name.endswith(".py") or path.is_symlink():
                continue
            rel = path.relative_to(source_root).as_posix()
            module = module_name_for(rel)
            if module and (module not in modules or rel < modules[module]):
                modules[module] = rel
    return dict(sorted(modules.items()))


def build_dependency_graph(source_root: str | os.PathLike[str]) -> DependencyGraph:
    """Parse every Python file below ``source_root`` and return its internal import graph.

    Raises ``NotADirectoryError`` if ``source_root`` is not a directory.
    """
    root = Path(source_root)
    if not root.is_dir():
        raise NotADirectoryError(f"not a directory: {source_root}")

    modules = _discover(root)
    known = frozenset(modules)
    edges: dict[str, tuple[str, ...]] = {}
    errors: list[str] = []
    for module, rel in modules.items():
        try:
            tree = ast.parse((root / rel).read_bytes(), filename=rel)
        except (SyntaxError, ValueError, OSError):
            errors.append(rel)
            edges[module] = ()
            continue
        is_package = PurePosixPath(rel).name == "__init__.py"
        edges[module] = tuple(sorted(resolve_imports(tree, module, is_package=is_package, known=known)))
    return DependencyGraph(modules=modules, edges=edges, syntax_errors=tuple(sorted(errors)))
