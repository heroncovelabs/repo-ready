"""AST-based extraction of package-local import dependencies for a Python source tree.

``build_dependency_graph`` walks every ``*.py`` file below a source root
(skipping hidden directories and ``__pycache__``), maps each file to a dotted
module name relative to that root (``pkg/__init__.py`` is ``pkg``) and parses
it with :mod:`ast`.  Every ``import`` and ``from ... import`` statement,
relative ones included, is resolved to the longest module of the tree it
names; imports of anything outside the tree and self-imports are dropped.

Files that cannot be decoded or parsed stay in the graph as modules without
outgoing edges and are listed in ``parse_errors``.  All collections are
sorted, so the result depends only on the files on disk.
"""

from __future__ import annotations

import ast
import os
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

SKIPPED_DIRS = frozenset({"__pycache__"})


@dataclass(frozen=True)
class DependencyGraph:
    """Internal import graph of a source tree.

    ``modules`` maps module name -> POSIX path relative to ``root``;
    ``edges`` maps every module to the sorted modules it imports;
    ``parse_errors`` holds the sorted relative paths of unparsable files.
    """

    root: Path
    modules: dict[str, str] = field(default_factory=dict)
    edges: dict[str, tuple[str, ...]] = field(default_factory=dict)
    parse_errors: tuple[str, ...] = ()


def module_name_for_path(rel_path: str) -> str:
    """Return the dotted module name of a ``.py`` path relative to the source root."""
    parts = list(PurePosixPath(rel_path.replace("\\", "/")).with_suffix("").parts)
    if parts and parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts)


def _resolve_longest(dotted: str, known: frozenset[str] | set[str]) -> str | None:
    parts = dotted.split(".")
    for end in range(len(parts), 0, -1):
        candidate = ".".join(parts[:end])
        if candidate in known:
            return candidate
    return None


def _relative_base(module: str, is_package: bool, level: int) -> str | None:
    """Return the package a ``level``-dot relative import inside ``module`` refers to."""
    parts = module.split(".") if module else []
    if not is_package:
        parts = parts[:-1]
    drop = level - 1
    if drop > len(parts):
        return None
    return ".".join(parts[: len(parts) - drop])


def extract_imports(source: str, module: str, *, is_package: bool, known: set[str]) -> set[str]:
    """Return the modules of ``known`` imported by ``source`` (the code of ``module``).

    Raises :class:`SyntaxError` when ``source`` is not valid Python.
    """
    tree = ast.parse(source)
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            targets = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                base = _relative_base(module, is_package, node.level)
                if base is None:
                    continue
                prefix = ".".join(part for part in (base, node.module or "") if part)
            else:
                prefix = node.module or ""
            # ``from pkg import name`` may import submodule ``pkg.name``; longest-prefix
            # resolution falls back to ``pkg`` when ``name`` is an attribute.
            targets = [
                prefix if alias.name == "*" else ".".join(p for p in (prefix, alias.name) if p)
                for alias in node.names
            ]
        else:
            continue
        for target in targets:
            resolved = _resolve_longest(target, known)
            if resolved is not None and resolved != module:
                found.add(resolved)
    return found


def _iter_python_files(root: Path) -> list[str]:
    paths: list[str] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in SKIPPED_DIRS and not d.startswith("."))
        for name in filenames:
            if name.endswith(".py"):
                paths.append((Path(dirpath) / name).relative_to(root).as_posix())
    return sorted(paths)


def build_dependency_graph(root: str | os.PathLike[str]) -> DependencyGraph:
    """Parse every Python file under ``root`` and return its internal import graph.

    When two files map to the same module (``pkg.py`` and ``pkg/__init__.py``),
    the lexicographically first path wins.  Raises :class:`NotADirectoryError`
    if ``root`` is not a directory.
    """
    base = Path(root).resolve()
    if not base.is_dir():
        raise NotADirectoryError(f"not a directory: {root}")

    modules: dict[str, str] = {}
    for rel_path in _iter_python_files(base):
        name = module_name_for_path(rel_path)
        if name:
            modules.setdefault(name, rel_path)

    known = set(modules)
    edges: dict[str, tuple[str, ...]] = {}
    errors: list[str] = []
    for name in sorted(modules):
        rel_path = modules[name]
        try:
            source = (base / rel_path).read_text(encoding="utf-8")
            imports = extract_imports(
                source, name, is_package=rel_path.endswith("__init__.py"), known=known
            )
        except (OSError, UnicodeDecodeError, SyntaxError, ValueError):
            errors.append(rel_path)
            imports = set()
        edges[name] = tuple(sorted(imports))
    return DependencyGraph(root=base, modules=modules, edges=edges, parse_errors=tuple(sorted(errors)))
