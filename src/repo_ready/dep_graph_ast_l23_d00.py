"""AST-based extraction of package-local Python import dependencies.

``build_graph_from_sources`` parses each ``.py`` file with the stdlib ``ast``
module (no code is imported or executed) and records an edge from a module to
every *package-local* module it imports.  Relative imports are resolved
against the importing module's package, and imports of names that are not
modules in the scanned tree (stdlib, third-party) are dropped.  Files that
fail to parse are kept as nodes without edges and reported in ``errors``.
``build_graph`` does the same for every ``.py`` file below a directory.
"""

from __future__ import annotations

import ast
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

_SKIPPED_DIRS = frozenset({"__pycache__", "node_modules", "build", "dist"})


@dataclass(frozen=True)
class DependencyGraph:
    """Package-local import graph of a set of Python files.

    ``modules`` maps dotted module names to their POSIX file paths,
    ``edges`` maps every module to the sorted modules it imports, and
    ``errors`` maps paths that failed to parse to a short error message.
    """

    modules: dict[str, str] = field(default_factory=dict)
    edges: dict[str, tuple[str, ...]] = field(default_factory=dict)
    errors: dict[str, str] = field(default_factory=dict)


def module_name_for_path(path: str) -> str | None:
    """Return the dotted module name for a relative ``.py`` path.

    ``pkg/__init__.py`` maps to ``pkg`` and ``pkg/mod.py`` to ``pkg.mod``.
    Returns ``None`` for non-Python files, a top-level ``__init__.py`` and
    paths whose parts are not valid identifiers.
    """
    pure = PurePosixPath(normalize_path(path))
    if pure.suffix != ".py":
        return None
    parts = list(pure.parent.parts)
    if pure.stem != "__init__":
        parts.append(pure.stem)
    if not parts or not all(part.isidentifier() for part in parts):
        return None
    return ".".join(parts)


def normalize_path(path: str) -> str:
    """Return ``path`` with forward slashes and no leading ``./``."""
    return PurePosixPath(path.replace("\\", "/")).as_posix()


def build_graph(root: str | Path) -> DependencyGraph:
    """Build the import graph of every ``.py`` file below ``root``.

    Hidden directories and build/cache directories are skipped.  Module
    names and paths are relative to ``root``.
    """
    base = Path(root)
    sources = {path.relative_to(base).as_posix(): path.read_bytes() for path in _iter_python_files(base)}
    return build_graph_from_sources(sources)


def build_graph_from_sources(sources: Mapping[str, str | bytes]) -> DependencyGraph:
    """Build the import graph from a ``{relative path: source}`` mapping.

    Paths that do not name an importable module are ignored.
    """
    paths: dict[str, str] = {}
    for path in sorted(sources):
        module = module_name_for_path(path)
        if module is not None:
            paths[module] = path

    modules = dict(sorted(paths.items()))
    edges: dict[str, tuple[str, ...]] = {}
    errors: dict[str, str] = {}
    for module, path in modules.items():
        try:
            tree = ast.parse(sources[path], filename=path)
        except (SyntaxError, ValueError) as exc:
            errors[normalize_path(path)] = _describe_error(exc)
            edges[module] = ()
            continue
        is_package = PurePosixPath(normalize_path(path)).stem == "__init__"
        targets = extract_dependencies(tree, module, is_package=is_package, known_modules=modules.keys())
        edges[module] = tuple(sorted(targets - {module}))
    return DependencyGraph(
        modules={module: normalize_path(path) for module, path in modules.items()},
        edges=edges,
        errors=dict(sorted(errors.items())),
    )


def extract_dependencies(
    tree: ast.AST,
    module: str,
    *,
    is_package: bool,
    known_modules: Iterable[str],
) -> set[str]:
    """Return the known modules imported anywhere in ``tree``.

    ``module`` is the importing module's dotted name and ``is_package`` tells
    whether it is a package ``__init__``, which decides what ``.`` means in
    relative imports.  Imports that resolve outside ``known_modules`` or
    climb above the top-level package are ignored.
    """
    known = set(known_modules)
    package = module if is_package else module.rpartition(".")[0]
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                _add(found, _longest_known_prefix(alias.name, known))
        elif isinstance(node, ast.ImportFrom):
            base = _resolve_from_base(node, package)
            if base is None:
                continue
            for alias in node.names:
                submodule = f"{base}.{alias.name}" if base else alias.name
                if alias.name != "*" and submodule in known:
                    found.add(submodule)
                elif base:
                    _add(found, _longest_known_prefix(base, known))
    return found


def _resolve_from_base(node: ast.ImportFrom, package: str) -> str | None:
    """Return the absolute module named by a ``from ... import`` statement.

    Returns ``None`` when a relative import climbs above the top-level
    package (including any relative import from a top-level module).
    """
    if node.level == 0:
        return node.module or None
    parts = package.split(".") if package else []
    keep = len(parts) - (node.level - 1)
    if keep < 1:
        return None
    base = parts[:keep]
    if node.module:
        base.append(node.module)
    return ".".join(base)


def _longest_known_prefix(name: str, known: set[str]) -> str | None:
    """Return the longest dotted prefix of ``name`` that is a known module."""
    parts = name.split(".")
    for end in range(len(parts), 0, -1):
        candidate = ".".join(parts[:end])
        if candidate in known:
            return candidate
    return None


def _add(found: set[str], module: str | None) -> None:
    if module is not None:
        found.add(module)


def _describe_error(exc: SyntaxError | ValueError) -> str:
    if isinstance(exc, SyntaxError):
        return f"{type(exc).__name__}: {exc.msg} (line {exc.lineno})"
    return f"{type(exc).__name__}: {exc}"


def _iter_python_files(root: Path) -> Iterator[Path]:
    for path in sorted(root.rglob("*.py")):
        relative = path.relative_to(root).parts[:-1]
        if any(part.startswith(".") or part in _SKIPPED_DIRS for part in relative):
            continue
        if path.is_file():
            yield path
