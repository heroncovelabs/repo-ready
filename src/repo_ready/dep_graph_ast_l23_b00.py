"""AST-based extraction of internal Python module dependencies.

``build_dependency_graph`` walks every regular ``*.py`` file below ``root``
(skipping ``__pycache__`` and hidden directories, never following symlinks),
maps each file to a dotted module name relative to ``root`` (``__init__``
denotes its package) and parses it with the stdlib :mod:`ast` module only.
Every ``import`` and ``from ... import`` statement in a file, including
function-local ones, is resolved -- relative imports against the importing
module's package, absolute imports against the package-local modules of the
tree -- to the longest internal module it names.  Imports of anything outside
the tree and a module importing itself are ignored.

Files that cannot be decoded or parsed remain nodes of the graph without
outgoing edges and are listed by relative path in ``syntax_errors``.
"""

from __future__ import annotations

import ast
import os
from collections.abc import Collection
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

SKIPPED_DIRS = frozenset({"__pycache__"})


@dataclass(frozen=True)
class DependencyGraph:
    """Internal import graph of a source tree.

    ``modules`` maps module name -> POSIX path relative to the scanned root,
    ``edges`` maps every module name -> sorted tuple of internal modules it
    imports, and ``syntax_errors`` holds the sorted relative paths of files
    that could not be parsed.
    """

    modules: dict[str, str]
    edges: dict[str, tuple[str, ...]]
    syntax_errors: tuple[str, ...] = ()


def module_name_for_path(rel_path: str) -> str | None:
    """Return the dotted module name of a ``*.py`` path relative to the root.

    ``pkg/__init__.py`` maps to ``pkg`` and ``pkg/mod.py`` to ``pkg.mod``;
    paths that are not Python files or name no module return ``None``.
    """
    path = PurePosixPath(rel_path.replace("\\", "/"))
    if path.suffix != ".py" or path.is_absolute() or ".." in path.parts:
        return None
    parts = [*path.parent.parts, path.stem]
    if parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts) or None


def _longest_known(name: str, known_modules: Collection[str]) -> str | None:
    parts = name.split(".")
    for end in range(len(parts), 0, -1):
        candidate = ".".join(parts[:end])
        if candidate in known_modules:
            return candidate
    return None


def _resolve_base(module: str, is_package: bool, level: int, target: str | None) -> str | None:
    """Return the absolute module named by ``from <level dots><target> import``."""
    if level == 0:
        return target
    package = module.split(".") if is_package else module.split(".")[:-1]
    drop = level - 1
    if drop >= len(package):
        return None  # relative import beyond the top-level package
    base = package[: len(package) - drop]
    if target:
        base.append(target)
    return ".".join(base)


def extract_dependencies(
    source: str,
    module: str,
    *,
    is_package: bool,
    known_modules: Collection[str],
    filename: str = "<unknown>",
) -> set[str]:
    """Return the internal modules imported by ``source`` (the code of ``module``).

    Raises ``SyntaxError`` (or ``ValueError`` for null bytes) if ``source``
    cannot be parsed.
    """
    tree = ast.parse(source, filename=filename)
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            base = _resolve_base(module, is_package, node.level, node.module)
            if base is None:
                continue
            names = [base if alias.name == "*" else f"{base}.{alias.name}" for alias in node.names]
        else:
            continue
        for name in names:
            resolved = _longest_known(name, known_modules)
            if resolved is not None and resolved != module:
                found.add(resolved)
    return found


def _iter_python_files(base: Path) -> list[str]:
    files: list[str] = []
    for dirpath, dirnames, filenames in os.walk(base):
        dirnames[:] = sorted(d for d in dirnames if d not in SKIPPED_DIRS and not d.startswith("."))
        for filename in sorted(filenames):
            full = Path(dirpath) / filename
            if filename.endswith(".py") and full.is_file() and not full.is_symlink():
                files.append(full.relative_to(base).as_posix())
    return sorted(files)


def build_dependency_graph(root: str | os.PathLike[str]) -> DependencyGraph:
    """Parse the Python files below ``root`` and return their internal import graph.

    When two files map to the same module name (``pkg.py`` and
    ``pkg/__init__.py``), the lexicographically first path wins.  Raises
    ``NotADirectoryError`` if ``root`` is not a directory.
    """
    base = Path(root)
    if not base.is_dir():
        raise NotADirectoryError(f"not a directory: {root}")

    modules: dict[str, str] = {}
    for rel_path in _iter_python_files(base):
        name = module_name_for_path(rel_path)
        if name is not None:
            modules.setdefault(name, rel_path)

    edges: dict[str, tuple[str, ...]] = {}
    syntax_errors: list[str] = []
    for name in sorted(modules):
        rel_path = modules[name]
        try:
            source = (base / rel_path).read_text(encoding="utf-8")
            deps = extract_dependencies(
                source,
                name,
                is_package=PurePosixPath(rel_path).name == "__init__.py",
                known_modules=modules,
                filename=rel_path,
            )
        except (SyntaxError, ValueError):  # ValueError covers undecodable bytes and null bytes
            syntax_errors.append(rel_path)
            deps = set()
        edges[name] = tuple(sorted(deps))
    return DependencyGraph(modules=modules, edges=edges, syntax_errors=tuple(sorted(syntax_errors)))
