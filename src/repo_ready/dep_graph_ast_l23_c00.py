"""AST-based extraction of the internal module dependency graph of a Python tree.

``build_dependency_graph`` parses every ``*.py`` file below ``root /
package_dir`` with the stdlib :mod:`ast` module (no code is imported or run),
maps each file to a dotted module name relative to ``package_dir``
(``__init__`` denotes its package) and records which internal modules it
imports.  Relative imports (``from . import x``, ``from ..pkg import y``) are
resolved against the importing module's package, and absolute imports of
package-local modules are resolved to the longest internal module they name.
Imports of anything outside the tree and self-imports are ignored.

Files that fail to decode or parse are reported by relative path in
``parse_errors`` and left out of the graph.  Directory traversal is sorted,
so the result depends only on the files on disk.
"""

from __future__ import annotations

import ast
import os
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

SKIPPED_DIRS = frozenset({"__pycache__", "node_modules"})


@dataclass(frozen=True)
class DependencyGraph:
    """Internal import graph: ``edges[module]`` lists the modules it imports."""

    root: Path
    modules: dict[str, str]
    edges: dict[str, tuple[str, ...]]
    parse_errors: tuple[str, ...]


def module_name(relpath: str) -> str | None:
    """Return the dotted module name for a POSIX ``*.py`` path, or ``None``."""
    path = PurePosixPath(relpath)
    if path.suffix != ".py":
        return None
    parts = list(path.with_suffix("").parts)
    if parts[-1] == "__init__":
        parts.pop()
    if not parts or not all(part.isidentifier() for part in parts):
        return None
    return ".".join(parts)


def extract_imports(tree: ast.AST, module: str, *, is_package: bool, known: set[str] | dict[str, str]) -> set[str]:
    """Return the internal modules in ``known`` imported anywhere in ``tree``.

    ``module`` is the dotted name of the parsed file and ``is_package`` tells
    whether it is a package ``__init__``; both anchor relative imports.
    """
    package = module.split(".") if is_package else module.split(".")[:-1]
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            candidates = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                if node.level > len(package):
                    continue  # beyond the top-level package
                anchor = package[: len(package) - (node.level - 1)]
                base = ".".join(anchor + ([node.module] if node.module else []))
            else:
                base = node.module or ""
            candidates = [f"{base}.{alias.name}" for alias in node.names if alias.name != "*"] or [base]
        else:
            continue
        for name in candidates:
            target = _resolve(name, known)
            if target is not None and target != module:
                found.add(target)
    return found


def build_dependency_graph(root: str | os.PathLike[str], *, package_dir: str = ".") -> DependencyGraph:
    """Parse the Python files under ``root / package_dir`` into a :class:`DependencyGraph`.

    ``modules`` maps each module name to its POSIX path relative to ``root``.
    When two files map to the same module (``pkg.py`` and
    ``pkg/__init__.py``), the lexicographically first path wins.  Raises
    ``NotADirectoryError`` if the source directory does not exist.
    """
    base = Path(root).resolve()
    source_root = (base / package_dir).resolve()
    if not source_root.is_dir():
        raise NotADirectoryError(f"not a directory: {source_root}")

    modules: dict[str, str] = {}
    trees: dict[str, tuple[ast.Module, bool]] = {}
    errors: list[str] = []
    for relpath in _python_files(source_root):
        name = module_name(relpath)
        if name is None or name in modules:
            continue
        path = source_root / relpath
        repo_relpath = path.relative_to(base).as_posix()
        try:
            tree = ast.parse(path.read_bytes(), filename=repo_relpath)
        except (OSError, SyntaxError, ValueError):
            errors.append(repo_relpath)
            continue
        modules[name] = repo_relpath
        trees[name] = (tree, PurePosixPath(relpath).name == "__init__.py")

    edges = {
        name: tuple(sorted(extract_imports(tree, name, is_package=is_package, known=modules)))
        for name, (tree, is_package) in sorted(trees.items())
    }
    return DependencyGraph(
        root=base,
        modules=dict(sorted(modules.items())),
        edges=edges,
        parse_errors=tuple(sorted(errors)),
    )


def _resolve(name: str, known: set[str] | dict[str, str]) -> str | None:
    parts = name.split(".")
    for end in range(len(parts), 0, -1):
        candidate = ".".join(parts[:end])
        if candidate in known:
            return candidate
    return None


def _python_files(source_root: Path) -> list[str]:
    found: list[str] = []
    for dirpath, dirnames, filenames in os.walk(source_root):
        dirnames[:] = sorted(d for d in dirnames if d not in SKIPPED_DIRS and not d.startswith("."))
        rel_dir = Path(dirpath).relative_to(source_root)
        for filename in sorted(filenames):
            if filename.endswith(".py") and not (Path(dirpath) / filename).is_symlink():
                found.append((rel_dir / filename).as_posix())
    return sorted(found)
