"""AST-based internal import extraction for Python source trees (stdlib :mod:`ast` only).

``build_dependency_graph`` takes a mapping of POSIX relative paths to source
text, maps each ``*.py`` path to a dotted module name (``pkg/__init__.py``
denotes ``pkg``) and resolves every ``import`` / ``from ... import``
statement, including relative and function-local imports, to the longest
internal module it names.  Imports of modules outside the mapping and a
module importing itself are ignored.  Files that fail to parse are reported
in ``parse_errors`` by path and contribute a node without edges.

``scan_directory`` reads such a mapping from disk.  Every collection in the
result is sorted so the output depends only on the inputs.
"""

from __future__ import annotations

import ast
import os
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Mapping

SKIPPED_DIRS = frozenset({"__pycache__", "node_modules"})
MAX_FILE_BYTES = 2_000_000


@dataclass(frozen=True)
class DependencyGraph:
    """Internal module dependency graph: ``edges[a]`` lists modules ``a`` imports."""

    modules: dict[str, str] = field(default_factory=dict)
    edges: dict[str, list[str]] = field(default_factory=dict)
    parse_errors: list[str] = field(default_factory=list)

    @property
    def node_count(self) -> int:
        return len(self.modules)

    @property
    def edge_count(self) -> int:
        return sum(len(targets) for targets in self.edges.values())


def normalize_path(path: str | os.PathLike[str]) -> str:
    """Return ``path`` as a normalized POSIX relative path."""
    text = str(path).replace("\\", "/")
    while text.startswith("./"):
        text = text[2:]
    return str(PurePosixPath(text))


def module_name_for_path(path: str | os.PathLike[str]) -> tuple[str, bool] | None:
    """Map a relative ``*.py`` path to ``(dotted_name, is_package)``; ``None`` if not a module."""
    posix = PurePosixPath(normalize_path(path))
    if posix.suffix != ".py" or posix.is_absolute() or ".." in posix.parts:
        return None
    parts = list(posix.with_suffix("").parts)
    is_package = parts[-1] == "__init__"
    if is_package:
        parts = parts[:-1]
    if not parts or not all(part.isidentifier() for part in parts):
        return None
    return ".".join(parts), is_package


def _resolve_relative(module: str, is_package: bool, level: int, name: str | None) -> str | None:
    package_parts = module.split(".") if is_package else module.split(".")[:-1]
    if level - 1 > len(package_parts):
        return None
    base = package_parts[: len(package_parts) - (level - 1)]
    if name:
        base = base + name.split(".")
    return ".".join(base) if base else None


def _longest_internal(name: str, known: set[str] | frozenset[str]) -> str | None:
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
    known_modules: set[str] | frozenset[str] | None = None,
) -> list[str]:
    """Return the sorted modules imported by ``source`` (which belongs to ``module``).

    Relative imports are made absolute.  With ``known_modules`` given, each
    import resolves to the longest internal module it names (``from pkg import
    sub`` prefers ``pkg.sub``) and everything else is dropped; without it, the
    absolute imported names are returned as written.  Raises ``SyntaxError``
    for invalid source.
    """
    tree = ast.parse(source)
    found: set[str] = set()

    def add(name: str | None, fallback: str | None = None) -> None:
        if not name:
            return
        if known_modules is None:
            found.add(name)
            return
        resolved = _longest_internal(name, known_modules)
        if resolved is None and fallback:
            resolved = _longest_internal(fallback, known_modules)
        if resolved is not None:
            found.add(resolved)

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                add(alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                base = _resolve_relative(module, is_package, node.level, node.module)
            else:
                base = node.module
            if base is None:
                continue
            if known_modules is None:
                found.add(base)
                continue
            for alias in node.names:
                if alias.name == "*":
                    add(base)
                else:
                    add(f"{base}.{alias.name}", base)
    found.discard(module)
    return sorted(found)


def build_dependency_graph(sources: Mapping[str, str]) -> DependencyGraph:
    """Build the internal dependency graph of ``sources`` (relative path -> source text).

    Non-module paths are ignored.  When two paths map to the same module
    (``pkg.py`` and ``pkg/__init__.py``) the lexicographically first wins.
    """
    entries: dict[str, tuple[str, bool]] = {}
    for raw_path in sorted(sources, key=normalize_path):
        path = normalize_path(raw_path)
        mapped = module_name_for_path(path)
        if mapped is None or mapped[0] in entries:
            continue
        entries[mapped[0]] = (path, mapped[1])

    known = frozenset(entries)
    edges: dict[str, list[str]] = {}
    errors: list[str] = []
    by_path = {normalize_path(p): text for p, text in sources.items()}
    for name in sorted(entries):
        path, is_package = entries[name]
        try:
            edges[name] = extract_imports(by_path[path], name, is_package=is_package, known_modules=known)
        except (SyntaxError, ValueError):
            edges[name] = []
            errors.append(path)
    return DependencyGraph(
        modules={name: entries[name][0] for name in sorted(entries)},
        edges=edges,
        parse_errors=sorted(errors),
    )


def scan_directory(root: str | os.PathLike[str]) -> dict[str, str]:
    """Read every regular ``*.py`` file below ``root`` into a relative path -> text mapping.

    Symlinks, hidden directories, ``__pycache__``/``node_modules`` and files
    over ``MAX_FILE_BYTES`` are skipped; undecodable bytes are replaced.
    """
    base = Path(root)
    if not base.is_dir():
        raise NotADirectoryError("root is not a directory")
    found: dict[str, str] = {}
    for current, dirs, files in os.walk(base, followlinks=False):
        dirs[:] = sorted(d for d in dirs if d not in SKIPPED_DIRS and not d.startswith("."))
        for filename in sorted(files):
            if not filename.endswith(".py"):
                continue
            full = Path(current) / filename
            if full.is_symlink() or not full.is_file() or full.stat().st_size > MAX_FILE_BYTES:
                continue
            rel = full.relative_to(base).as_posix()
            found[rel] = full.read_bytes().decode("utf-8", errors="replace")
    return found
