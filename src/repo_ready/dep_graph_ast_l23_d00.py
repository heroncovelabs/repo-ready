"""AST-based extraction of package-local Python import dependencies.

``build_graph_from_sources`` maps repository-relative ``*.py`` paths to
dotted module names, parses each file with :mod:`ast` (never importing or
executing it) and records an edge from a module to every *local* module it
imports.  Relative imports are resolved against the importing module's
package; imports of modules outside the analysed file set (stdlib,
third-party) are dropped.  Files that fail to parse become nodes without
edges and are reported in ``DependencyGraph.errors``.
"""

from __future__ import annotations

import ast
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

DEFAULT_SOURCE_ROOTS = ("src",)
_SKIPPED_DIRS = frozenset({"__pycache__", "node_modules", "build", "dist"})


@dataclass(frozen=True)
class DependencyGraph:
    """Local import graph: ``edges[module]`` lists the modules it imports."""

    modules: dict[str, str] = field(default_factory=dict)
    edges: dict[str, tuple[str, ...]] = field(default_factory=dict)
    errors: dict[str, str] = field(default_factory=dict)


def normalize_path(path: str) -> str:
    """Return ``path`` as a POSIX relative path without a leading ``./``."""
    return PurePosixPath(path.replace("\\", "/")).as_posix().removeprefix("./")


def module_name_for_path(
    path: str, source_roots: Iterable[str] = DEFAULT_SOURCE_ROOTS
) -> tuple[str, bool] | None:
    """Return ``(module_name, is_package)`` for a ``.py`` path, or ``None``.

    A leading source root directory (``src/`` by default) is stripped, so
    ``src/pkg/mod.py`` becomes ``pkg.mod``; ``pkg/__init__.py`` becomes the
    package ``pkg``.  Non-Python paths and a bare ``__init__.py`` give ``None``.
    """
    parts = list(PurePosixPath(normalize_path(path)).parts)
    if not parts or not parts[-1].endswith(".py"):
        return None
    if len(parts) > 1 and parts[0] in set(source_roots):
        parts = parts[1:]
    parts[-1] = parts[-1][: -len(".py")]
    is_package = parts[-1] == "__init__"
    if is_package:
        parts = parts[:-1]
    if not parts or not all(part.isidentifier() for part in parts):
        return None
    return ".".join(parts), is_package


def extract_import_targets(source: str, module: str, is_package: bool) -> list[str]:
    """Return the absolute dotted names a module's imports may refer to.

    ``from X import y`` yields ``X.y`` because ``y`` may be a submodule; when
    it is not, resolution falls back to the longest local prefix ``X``.
    ``from X import *`` yields ``X``.  Relative imports climbing above the
    top-level package are skipped.  Raises :class:`SyntaxError` if ``source``
    does not parse.
    """
    tree = ast.parse(source)
    targets: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            targets.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            base = _import_from_base(node, module, is_package)
            if base is None:
                continue
            targets.extend(base if alias.name == "*" else f"{base}.{alias.name}" for alias in node.names)
    return targets


def build_graph_from_sources(
    sources: Mapping[str, str], source_roots: Iterable[str] = DEFAULT_SOURCE_ROOTS
) -> DependencyGraph:
    """Build a :class:`DependencyGraph` from ``{relative_path: source}``."""
    roots = tuple(source_roots)
    parsed: dict[str, tuple[str, bool, str]] = {}
    for path, source in sources.items():
        named = module_name_for_path(path, roots)
        if named is not None:
            parsed[named[0]] = (normalize_path(path), named[1], source)

    modules = {module: parsed[module][0] for module in sorted(parsed)}
    edges: dict[str, tuple[str, ...]] = {}
    errors: dict[str, str] = {}
    for module, (path, is_package, source) in sorted(parsed.items()):
        try:
            targets = extract_import_targets(source, module, is_package)
        except SyntaxError as exc:
            errors[path] = f"SyntaxError: line {exc.lineno}: {exc.msg}"
            targets = []
        resolved = {_longest_local_prefix(target, modules) for target in targets}
        resolved.discard(None)
        resolved.discard(module)
        edges[module] = tuple(sorted(resolved))
    return DependencyGraph(modules=modules, edges=edges, errors=errors)


def build_graph_from_directory(
    root: str | Path, source_roots: Iterable[str] = DEFAULT_SOURCE_ROOTS
) -> DependencyGraph:
    """Build a :class:`DependencyGraph` from every ``*.py`` file under ``root``.

    Hidden directories and common build/cache directories are skipped.
    Files are decoded as UTF-8 with replacement so decoding never fails.
    """
    base = Path(root)
    sources: dict[str, str] = {}
    for file_path in sorted(base.rglob("*.py")):
        relative = file_path.relative_to(base)
        if any(part.startswith(".") or part in _SKIPPED_DIRS for part in relative.parts[:-1]):
            continue
        if file_path.is_file():
            sources[relative.as_posix()] = file_path.read_text(encoding="utf-8", errors="replace")
    return build_graph_from_sources(sources, source_roots)


def _import_from_base(node: ast.ImportFrom, module: str, is_package: bool) -> str | None:
    if node.level == 0:
        return node.module
    package = module.split(".") if is_package else module.split(".")[:-1]
    climb = node.level - 1
    if climb >= len(package):
        return None
    parts = package[: len(package) - climb]
    if node.module:
        parts.append(node.module)
    return ".".join(parts)


def _longest_local_prefix(name: str, modules: Mapping[str, str]) -> str | None:
    parts = name.split(".")
    for end in range(len(parts), 0, -1):
        candidate = ".".join(parts[:end])
        if candidate in modules:
            return candidate
    return None
