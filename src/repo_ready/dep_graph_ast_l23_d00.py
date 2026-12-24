"""AST-based import dependency extraction for Python repositories.

Uses only the standard library (``ast``). Relative imports are resolved against
the importing module's package, and absolute imports are resolved to the
longest prefix that is a module of the analysed source set. Imports that do not
map to any analysed module (third-party, stdlib) are dropped from the graph.
"""

from __future__ import annotations

import ast
from typing import Mapping

__all__ = [
    "DepGraphError",
    "module_name_for_path",
    "extract_import_candidates",
    "resolve_module_name",
    "build_dependency_graph",
]


class DepGraphError(ValueError):
    """Raised for malformed paths or sources, syntax errors and bad relative imports."""


def _split_path(path: str) -> tuple[str, bool]:
    """Return ``(dotted_module_name, is_package)`` for a repo-relative ``.py`` path."""
    if not isinstance(path, str):
        raise DepGraphError(f"path must be a string, got {type(path).__name__}")
    norm = path.replace("\\", "/")
    if not norm or norm.startswith("/"):
        raise DepGraphError(f"path must be a non-empty relative path: {path!r}")
    if not norm.endswith(".py"):
        raise DepGraphError(f"path must end with .py: {path!r}")
    parts = norm.split("/")
    if any(p in ("", ".", "..") for p in parts):
        raise DepGraphError(f"path has empty or dot segments: {path!r}")
    is_package = parts[-1] == "__init__.py"
    parts[-1] = parts[-1][: -len(".py")]
    if is_package:
        parts = parts[:-1]
    if not parts or not all(p.isidentifier() for p in parts):
        raise DepGraphError(f"path does not map to a dotted module name: {path!r}")
    return ".".join(parts), is_package


def module_name_for_path(path: str) -> str:
    """Map a repo-relative path such as ``pkg/sub/mod.py`` to ``pkg.sub.mod``.

    ``pkg/__init__.py`` maps to ``pkg``. Backslashes are accepted as separators.
    Raises :class:`DepGraphError` for non-strings, empty or absolute paths,
    paths not ending in ``.py``, dot or empty segments, and non-identifier segments.
    """
    return _split_path(path)[0]


def extract_import_candidates(source: str, module: str, is_package: bool = False) -> list[str]:
    """Return the sorted, de-duplicated absolute dotted names imported by ``source``.

    ``module`` is the dotted name of the module that owns ``source`` and
    ``is_package`` says whether it is a package ``__init__``. For
    ``from X import a`` both ``X`` and ``X.a`` are candidates; the caller
    resolves them against the known modules. Star imports add only ``X``.

    Raises :class:`DepGraphError` on non-string input, empty module names,
    syntax errors, and relative imports that climb above the top-level package.
    """
    if not isinstance(source, str):
        raise DepGraphError(f"source must be a string, got {type(source).__name__}")
    if not isinstance(module, str) or not module:
        raise DepGraphError("module must be a non-empty dotted name")
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        raise DepGraphError(f"syntax error in {module}: {exc.msg} (line {exc.lineno})") from exc

    package = module if is_package else module.rpartition(".")[0]
    package_parts = package.split(".") if package else []
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                found.add(alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.level == 0:
                base = node.module or ""
            else:
                climb = node.level - 1
                if climb > len(package_parts):
                    raise DepGraphError(
                        f"relative import in {module} escapes the top-level package"
                    )
                kept = package_parts[: len(package_parts) - climb]
                if node.module:
                    kept = kept + [node.module]
                base = ".".join(kept)
            if base:
                found.add(base)
            for alias in node.names:
                if alias.name == "*":
                    continue
                found.add(f"{base}.{alias.name}" if base else alias.name)
    return sorted(found)


def resolve_module_name(candidate: str, known: set[str] | frozenset[str]) -> str | None:
    """Return the longest dotted prefix of ``candidate`` that is in ``known``, or None."""
    parts = candidate.split(".")
    for end in range(len(parts), 0, -1):
        name = ".".join(parts[:end])
        if name in known:
            return name
    return None


def build_dependency_graph(sources: Mapping[str, str]) -> dict[str, list[str]]:
    """Build a module -> sorted list of analysed modules it imports mapping.

    ``sources`` maps repo-relative ``.py`` paths to their source text. Every
    analysed module is a key, even if it has no internal dependencies. Self
    imports are dropped. Two paths mapping to the same module raise
    :class:`DepGraphError`.
    """
    if not isinstance(sources, Mapping):
        raise DepGraphError("sources must be a mapping of path to source text")
    modules: dict[str, tuple[str, bool]] = {}
    for path in sources:
        name, is_package = _split_path(path)
        if name in modules:
            raise DepGraphError(f"duplicate module {name!r} from path {path!r}")
        modules[name] = (path, is_package)

    known = frozenset(modules)
    graph: dict[str, list[str]] = {}
    for name in sorted(modules):
        path, is_package = modules[name]
        deps: set[str] = set()
        for candidate in extract_import_candidates(sources[path], name, is_package):
            target = resolve_module_name(candidate, known)
            if target is not None and target != name:
                deps.add(target)
        graph[name] = sorted(deps)
    return graph
