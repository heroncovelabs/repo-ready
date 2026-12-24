"""AST-based extraction of package-local Python module dependencies.

``build_dependency_graph`` parses a mapping of repository-relative ``.py``
paths to source text with the stdlib ``ast`` module and records, for every
module, which other modules *of the same repository* it imports.  Absolute
imports (``import pkg.mod``, ``from pkg import mod``) and relative imports
(``from . import mod``, ``from ..pkg import name``) are both resolved against
the discovered module set; third-party and stdlib imports are dropped.  Files
that fail to parse stay in the graph as nodes without edges and are listed in
``DependencyGraph.parse_errors``.  ``scan_repository`` reads the files from
disk and delegates to ``build_dependency_graph``.
"""

from __future__ import annotations

import ast
import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

_SKIPPED_DIRS = frozenset({"__pycache__", "node_modules", "venv", "build", "dist"})


@dataclass(frozen=True)
class DependencyGraph:
    """Package-local import graph.

    ``modules`` maps dotted module names to their repository-relative POSIX
    paths, ``edges`` maps every module to the sorted tuple of local modules
    it imports, and ``parse_errors`` maps paths of unparsable files to a short
    ``"line N: message"`` description.
    """

    modules: dict[str, str]
    edges: dict[str, tuple[str, ...]]
    parse_errors: dict[str, str]

    def module_for_path(self, path: str) -> str | None:
        """Return the module defined by ``path`` or ``None`` if unknown."""
        normalized = normalize_path(path)
        for module, module_path in self.modules.items():
            if module_path == normalized:
                return module
        return None


def normalize_path(path: str) -> str:
    """Return ``path`` as a POSIX path without ``./`` prefixes."""
    return PurePosixPath(path.replace("\\", "/")).as_posix()


def module_name_for_path(path: str) -> str | None:
    """Map ``pkg/sub/mod.py`` to ``pkg.sub.mod`` and ``pkg/__init__.py`` to ``pkg``.

    Returns ``None`` for non-Python paths and for paths whose parts are not
    valid identifiers, since such files cannot be imported by name.
    """
    pure = PurePosixPath(normalize_path(path))
    if pure.suffix != ".py":
        return None
    parts = list(pure.with_suffix("").parts)
    if parts and parts[-1] == "__init__":
        parts.pop()
    if not parts or not all(part.isidentifier() for part in parts):
        return None
    return ".".join(parts)


def build_dependency_graph(sources: Mapping[str, str]) -> DependencyGraph:
    """Build the local import graph for ``sources`` (path -> source text)."""
    normalized_sources = {normalize_path(path): text for path, text in sources.items()}
    modules: dict[str, str] = {}
    packages: set[str] = set()
    for path in sorted(normalized_sources):
        module = module_name_for_path(path)
        if module is None:
            continue
        modules[module] = path
        if PurePosixPath(path).name == "__init__.py":
            packages.add(module)

    edges: dict[str, tuple[str, ...]] = {}
    parse_errors: dict[str, str] = {}
    for module, path in sorted(modules.items()):
        try:
            tree = ast.parse(normalized_sources[path], filename=path)
        except SyntaxError as exc:
            parse_errors[path] = f"line {exc.lineno}: {exc.msg}"
            edges[module] = ()
            continue
        imported = _local_imports(tree, module, module in packages, modules)
        imported.discard(module)
        edges[module] = tuple(sorted(imported))
    return DependencyGraph(modules=modules, edges=edges, parse_errors=parse_errors)


def scan_repository(root: str | os.PathLike[str]) -> DependencyGraph:
    """Read every ``.py`` file under ``root`` and build its dependency graph.

    Hidden directories and common build/cache directories are skipped.
    """
    base = Path(root)
    sources: dict[str, str] = {}
    for dirpath, dirnames, filenames in os.walk(base):
        dirnames[:] = sorted(d for d in dirnames if not d.startswith(".") and d not in _SKIPPED_DIRS)
        for filename in sorted(filenames):
            if filename.endswith(".py"):
                full = Path(dirpath, filename)
                sources[full.relative_to(base).as_posix()] = full.read_text(encoding="utf-8", errors="replace")
    return build_dependency_graph(sources)


def _local_imports(tree: ast.Module, module: str, is_package: bool, modules: Mapping[str, str]) -> set[str]:
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                resolved = _longest_local_prefix(alias.name, modules)
                if resolved is not None:
                    found.add(resolved)
        elif isinstance(node, ast.ImportFrom):
            base = _import_from_base(node, module, is_package)
            if base is None:
                continue
            for alias in node.names:
                candidate = f"{base}.{alias.name}" if base else alias.name
                if alias.name != "*" and candidate in modules:
                    found.add(candidate)
                    continue
                resolved = _longest_local_prefix(base, modules) if base else None
                if resolved is not None:
                    found.add(resolved)
    return found


def _import_from_base(node: ast.ImportFrom, module: str, is_package: bool) -> str | None:
    """Return the absolute module named by ``from <...> import``, or ``None``.

    ``None`` means a relative import climbs above the top-level package.
    """
    if node.level == 0:
        return node.module or ""
    package_parts = module.split(".") if is_package else module.split(".")[:-1]
    climb = node.level - 1
    if climb >= len(package_parts):
        return None
    anchor = package_parts[: len(package_parts) - climb]
    if node.module:
        anchor.append(node.module)
    return ".".join(anchor)


def _longest_local_prefix(name: str, modules: Mapping[str, str]) -> str | None:
    parts = name.split(".")
    for end in range(len(parts), 0, -1):
        candidate = ".".join(parts[:end])
        if candidate in modules:
            return candidate
    return None
