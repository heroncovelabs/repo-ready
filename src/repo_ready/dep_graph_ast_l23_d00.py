"""AST-based internal module dependency extraction for Python source trees.

Each ``*.py`` file maps to a dotted module name derived from its POSIX path
relative to the source root (``pkg/__init__.py`` is ``pkg``,
``pkg/mod.py`` is ``pkg.mod``).  Every ``import`` and ``from ... import``
statement, including function-local ones, is resolved with :mod:`ast` only:
relative imports are anchored at the importing module's package and absolute
imports are matched against the package-local modules, using the longest
dotted prefix that names a known module.  Imports of anything outside the
tree and self-imports are ignored.

Files that fail to parse still become nodes (without outgoing edges) and are
reported in ``parse_errors`` so that changes to them can still be traced.
"""

from __future__ import annotations

import ast
import os
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

SKIPPED_DIRS = frozenset({"__pycache__", "node_modules"})


@dataclass(frozen=True)
class DependencyGraph:
    """Internal import graph: ``edges`` maps each module to the modules it imports."""

    modules: dict[str, str]
    edges: dict[str, tuple[str, ...]]
    parse_errors: tuple[str, ...] = ()

    def module_for_path(self, path: str) -> str | None:
        """Return the module defined by ``path`` (relative to the source root), if any."""
        wanted = normalize_path(path)
        for module, module_path in self.modules.items():
            if module_path == wanted:
                return module
        return None


def normalize_path(path: str) -> str:
    """Return ``path`` as a POSIX relative path without leading ``./`` segments."""
    parts = [part for part in str(path).replace("\\", "/").split("/") if part not in ("", ".")]
    return "/".join(parts)


def module_name_for_path(path: str) -> tuple[str, bool]:
    """Return ``(module_name, is_package)`` for a ``.py`` path relative to the source root."""
    pure = PurePosixPath(normalize_path(path))
    if pure.suffix != ".py" or not pure.parts:
        raise ValueError(f"not a Python source path: {path!r}")
    parts = list(pure.with_suffix("").parts)
    is_package = parts[-1] == "__init__"
    if is_package:
        parts.pop()
    if not parts:
        raise ValueError(f"top-level __init__.py has no module name: {path!r}")
    return ".".join(parts), is_package


def _longest_known_prefix(dotted: str, known: Iterable[str] | Mapping[str, object]) -> str | None:
    parts = dotted.split(".")
    for end in range(len(parts), 0, -1):
        candidate = ".".join(parts[:end])
        if candidate in known:
            return candidate
    return None


def _relative_base(module: str, is_package: bool, level: int) -> str | None:
    package_parts = module.split(".") if is_package else module.split(".")[:-1]
    if level > len(package_parts):
        return None
    return ".".join(package_parts[: len(package_parts) - (level - 1)])


def extract_dependencies(
    tree: ast.AST, module: str, is_package: bool, known_modules: Mapping[str, object] | set[str]
) -> tuple[str, ...]:
    """Return the sorted internal modules imported anywhere in ``tree``."""
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                target = _longest_known_prefix(alias.name, known_modules)
                if target:
                    found.add(target)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                base = _relative_base(module, is_package, node.level)
                if base is None:
                    continue
                target = ".".join(part for part in (base, node.module) if part)
            else:
                target = node.module or ""
            if not target:
                continue
            for alias in node.names:
                submodule = f"{target}.{alias.name}"
                if alias.name != "*" and submodule in known_modules:
                    found.add(submodule)
                else:
                    resolved = _longest_known_prefix(target, known_modules)
                    if resolved:
                        found.add(resolved)
    found.discard(module)
    return tuple(sorted(found))


def build_graph_from_sources(sources: Mapping[str, str]) -> DependencyGraph:
    """Build the graph from a mapping of relative ``.py`` path -> source text.

    When two paths define the same module (``pkg.py`` and ``pkg/__init__.py``)
    the lexicographically first path wins.
    """
    modules: dict[str, str] = {}
    packages: dict[str, bool] = {}
    for path in sorted(normalize_path(p) for p in sources):
        name, is_package = module_name_for_path(path)
        if name not in modules:
            modules[name] = path
            packages[name] = is_package
    by_path = {normalize_path(p): text for p, text in sources.items()}

    edges: dict[str, tuple[str, ...]] = {}
    parse_errors: list[str] = []
    for name in sorted(modules):
        path = modules[name]
        try:
            tree = ast.parse(by_path[path], filename=path)
        except (SyntaxError, ValueError):
            parse_errors.append(path)
            edges[name] = ()
            continue
        edges[name] = extract_dependencies(tree, name, packages[name], modules)
    return DependencyGraph(modules=modules, edges=edges, parse_errors=tuple(sorted(parse_errors)))


def scan_source_tree(root: str | os.PathLike[str]) -> DependencyGraph:
    """Build the graph for every ``*.py`` file below ``root``.

    Hidden directories, ``__pycache__`` and ``node_modules`` are skipped and
    symlinks are not followed.  Undecodable files are reported as parse errors.
    """
    base = Path(root)
    if not base.is_dir():
        raise NotADirectoryError(f"not a directory: {root!s}")
    sources: dict[str, str] = {}
    undecodable: list[str] = []
    for dirpath, dirnames, filenames in os.walk(base):
        dirnames[:] = sorted(d for d in dirnames if not d.startswith(".") and d not in SKIPPED_DIRS)
        for filename in sorted(filenames):
            full = Path(dirpath) / filename
            if not filename.endswith(".py") or full.is_symlink() or not full.is_file():
                continue
            rel = full.relative_to(base).as_posix()
            if rel == "__init__.py":
                continue
            try:
                sources[rel] = full.read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError):
                undecodable.append(rel)
                sources[rel] = ""
    graph = build_graph_from_sources(sources)
    if not undecodable:
        return graph
    errors = tuple(sorted(set(graph.parse_errors) | set(undecodable)))
    return DependencyGraph(modules=graph.modules, edges=graph.edges, parse_errors=errors)
