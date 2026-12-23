"""AST-based extraction of internal Python module dependencies.

Every ``*.py`` file maps to a dotted module name relative to the scanned root
(``pkg/__init__.py`` denotes ``pkg``).  Each ``import`` and ``from ... import``
statement anywhere in a file, including function-local ones, is resolved
(relative imports included) to the longest module of the tree it names.
Imports of anything outside the tree and a module importing itself are
ignored.  Files that fail to parse remain nodes without outgoing edges and are
listed in ``syntax_errors``.  Only the standard library :mod:`ast` is used and
every collection in the result is sorted, so the graph depends only on the
sources.
"""

from __future__ import annotations

import ast
import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

SKIPPED_DIRS = frozenset({"__pycache__", "node_modules"})


@dataclass(frozen=True)
class ModuleGraph:
    """Internal import graph of a source tree.

    ``modules`` maps module name -> POSIX path relative to the root,
    ``edges`` maps every module to the sorted internal modules it imports and
    ``syntax_errors`` lists the sorted paths of files that could not be parsed.
    """

    modules: dict[str, str]
    edges: dict[str, tuple[str, ...]]
    syntax_errors: tuple[str, ...] = ()


def normalize_path(path: str | os.PathLike[str]) -> str:
    """Return ``path`` as a POSIX string without ``./`` segments."""
    return PurePosixPath(str(path).replace("\\", "/")).as_posix()


def module_name_for(relpath: str | os.PathLike[str]) -> str | None:
    """Return the dotted module name of a relative ``*.py`` path, or ``None``."""
    path = PurePosixPath(normalize_path(relpath))
    if path.suffix != ".py" or path.is_absolute():
        return None
    parts = list(path.with_suffix("").parts)
    if parts and parts[-1] == "__init__":
        parts.pop()
    if not parts or not all(part.isidentifier() for part in parts):
        return None
    return ".".join(parts)


def resolve_relative(module: str, is_package: bool, level: int, target: str | None) -> str | None:
    """Return the absolute name of a ``from`` import with the given ``level``.

    ``None`` is returned when the import climbs above the top-level package.
    """
    package = module.split(".") if is_package else module.split(".")[:-1]
    keep = len(package) - (level - 1)
    if keep <= 0:
        return None
    parts = package[:keep]
    if target:
        parts.extend(target.split("."))
    return ".".join(parts)


def extract_imports(tree: ast.AST, module: str, is_package: bool, known: set[str] | frozenset[str]) -> list[str]:
    """Return the sorted modules of ``known`` imported by ``tree``, excluding ``module``."""
    names: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            base = resolve_relative(module, is_package, node.level, node.module) if node.level else node.module
            if not base:
                continue
            names.extend(base if alias.name == "*" else f"{base}.{alias.name}" for alias in node.names)
    found = {_longest_known_prefix(name, known) for name in names}
    found.discard(None)
    found.discard(module)
    return sorted(found)


def build_graph_from_sources(sources: Mapping[str, str | bytes]) -> ModuleGraph:
    """Build a :class:`ModuleGraph` from a mapping of relative path -> source.

    Paths that do not name a Python module are ignored.  When two paths map to
    the same module (``pkg.py`` and ``pkg/__init__.py``), the
    lexicographically first normalized path wins.
    """
    entries: dict[str, tuple[str, str | bytes]] = {}
    for relpath in sorted(sources, key=normalize_path):
        module = module_name_for(relpath)
        if module is not None and module not in entries:
            entries[module] = (normalize_path(relpath), sources[relpath])

    known = frozenset(entries)
    edges: dict[str, tuple[str, ...]] = {}
    errors: list[str] = []
    for module, (relpath, source) in sorted(entries.items()):
        try:
            tree = ast.parse(source, filename=relpath)
        except (SyntaxError, ValueError):
            errors.append(relpath)
            edges[module] = ()
            continue
        is_package = PurePosixPath(relpath).name == "__init__.py"
        edges[module] = tuple(extract_imports(tree, module, is_package, known))
    modules = {module: relpath for module, (relpath, _) in sorted(entries.items())}
    return ModuleGraph(modules=modules, edges=edges, syntax_errors=tuple(sorted(errors)))


def build_module_graph(root: str | os.PathLike[str]) -> ModuleGraph:
    """Build a :class:`ModuleGraph` from the ``*.py`` files below ``root``.

    Symlinks, hidden directories and ``SKIPPED_DIRS`` are not followed.
    Raises ``NotADirectoryError`` if ``root`` is not a directory.
    """
    base = Path(root)
    if not base.is_dir():
        raise NotADirectoryError(f"not a directory: {base}")
    sources: dict[str, bytes] = {}
    for dirpath, dirnames, filenames in os.walk(base):
        dirnames[:] = sorted(
            name
            for name in dirnames
            if name not in SKIPPED_DIRS and not name.startswith(".") and not os.path.islink(os.path.join(dirpath, name))
        )
        for filename in sorted(filenames):
            path = Path(dirpath, filename)
            if filename.endswith(".py") and path.is_file() and not path.is_symlink():
                try:
                    sources[path.relative_to(base).as_posix()] = path.read_bytes()
                except OSError:
                    continue
    return build_graph_from_sources(sources)


def _longest_known_prefix(name: str, known: set[str] | frozenset[str]) -> str | None:
    parts = name.split(".")
    for end in range(len(parts), 0, -1):
        candidate = ".".join(parts[:end])
        if candidate in known:
            return candidate
    return None
