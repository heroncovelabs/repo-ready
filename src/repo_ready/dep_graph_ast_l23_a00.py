"""AST-based extraction of in-repository Python module dependencies.

``extract_import_graph`` maps relative ``.py`` paths and their source text to
an ``ImportGraph``: module names, and for each module the sorted set of
in-repository modules it imports.  Absolute imports, ``from`` imports and
relative imports (``from . import x``, ``from ..pkg import y``) are resolved
against the set of known modules using the stdlib ``ast`` module only;
imports of anything outside the repository are ignored.  Files that fail to
parse stay in the graph as nodes without edges and are listed in ``errors``.
"""

from __future__ import annotations

import ast
import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

_SKIPPED_DIRS = frozenset({".git", ".hg", ".svn", ".tox", ".venv", "venv", "__pycache__", "node_modules"})


@dataclass(frozen=True)
class ImportGraph:
    """In-repository import graph.

    ``modules`` maps module name to its relative posix path, ``edges`` maps
    every module to the sorted tuple of modules it imports, and ``errors``
    maps the path of each unparsable file to a short error description.
    """

    modules: Mapping[str, str]
    edges: Mapping[str, tuple[str, ...]]
    errors: Mapping[str, str] = field(default_factory=dict)


def normalize_path(path: str) -> str:
    """Return ``path`` as a relative posix path without a leading ``./``."""
    parts = [part for part in path.replace("\\", "/").split("/") if part not in ("", ".")]
    return "/".join(parts)


def module_name_for_path(path: str) -> str | None:
    """Return the dotted module name for a relative ``.py`` path, if any.

    ``pkg/__init__.py`` maps to ``pkg`` and ``pkg/mod.py`` to ``pkg.mod``.
    Paths that are not ``.py`` files or contain non-identifier segments
    return ``None``.
    """
    normalized = normalize_path(path)
    if not normalized.endswith(".py"):
        return None
    parts = normalized[: -len(".py")].split("/")
    if parts[-1] == "__init__":
        parts.pop()
    if not parts or not all(part.isidentifier() for part in parts):
        return None
    return ".".join(parts)


def collect_sources(root: str | os.PathLike[str]) -> dict[str, str]:
    """Read every ``.py`` file under ``root`` keyed by relative posix path.

    Common tool and VCS directories are skipped; files are decoded as UTF-8
    with replacement so undecodable bytes surface as syntax errors later.
    """
    base = Path(root)
    sources: dict[str, str] = {}
    for dirpath, dirnames, filenames in os.walk(base):
        dirnames[:] = sorted(name for name in dirnames if name not in _SKIPPED_DIRS)
        for filename in sorted(filenames):
            if filename.endswith(".py"):
                full = Path(dirpath, filename)
                rel = full.relative_to(base).as_posix()
                sources[rel] = full.read_text(encoding="utf-8", errors="replace")
    return sources


def extract_import_graph(sources: Mapping[str, str]) -> ImportGraph:
    """Build the in-repository ``ImportGraph`` for ``sources``.

    ``sources`` maps relative ``.py`` paths to source text.  Paths that do
    not name an importable module are skipped.  Self-imports are dropped.
    """
    normalized = {normalize_path(path): text for path, text in sources.items()}
    modules: dict[str, str] = {}
    for path in sorted(normalized):
        name = module_name_for_path(path)
        if name is not None and name not in modules:
            modules[name] = path

    edges: dict[str, tuple[str, ...]] = {}
    errors: dict[str, str] = {}
    known = frozenset(modules)
    for name, path in modules.items():
        try:
            tree = ast.parse(normalized[path], filename=path)
        except (SyntaxError, ValueError) as exc:
            line = getattr(exc, "lineno", None)
            errors[path] = f"{type(exc).__name__} at line {line}" if line else type(exc).__name__
            edges[name] = ()
            continue
        is_package = path.rpartition("/")[2] == "__init__.py"
        package = name if is_package else name.rpartition(".")[0]
        deps = _imported_modules(tree, package, known)
        deps.discard(name)
        edges[name] = tuple(sorted(deps))
    return ImportGraph(modules=modules, edges=edges, errors=errors)


def _imported_modules(tree: ast.AST, package: str, known: frozenset[str]) -> set[str]:
    deps: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                _add_known_prefix(deps, alias.name, known)
        elif isinstance(node, ast.ImportFrom):
            base = _resolve_from_base(node, package)
            if base is None:
                continue
            for alias in node.names:
                submodule = f"{base}.{alias.name}" if base else alias.name
                if alias.name != "*" and submodule in known:
                    deps.add(submodule)
                elif base:
                    _add_known_prefix(deps, base, known)
    return deps


def _resolve_from_base(node: ast.ImportFrom, package: str) -> str | None:
    """Return the absolute module named by a ``from`` import, or ``None``.

    ``None`` means a relative import climbs above the top-level package.
    """
    if node.level == 0:
        return node.module or ""
    anchor = package.split(".") if package else []
    climb = node.level - 1
    if climb >= len(anchor):
        return None
    anchor = anchor[: len(anchor) - climb]
    if node.module:
        anchor.append(node.module)
    return ".".join(anchor)


def _add_known_prefix(deps: set[str], dotted: str, known: frozenset[str]) -> None:
    parts = dotted.split(".")
    for end in range(len(parts), 0, -1):
        candidate = ".".join(parts[:end])
        if candidate in known:
            deps.add(candidate)
            return
