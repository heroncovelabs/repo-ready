"""AST-based import dependency extraction for Python source files.

``build_import_graph`` takes a mapping of repository-relative POSIX paths
(``"pkg/mod.py"``) to their source text and returns the package-local import
graph.  Every ``import`` and ``from ... import`` statement, including ones
nested in functions, is parsed with :mod:`ast` only.  Relative imports are
resolved against the importing module's package, and every imported name is
mapped to the longest internal module it names.  Imports of anything outside
the given sources and self-imports are ignored.

Files whose source cannot be parsed are still modules (other files may import
them) but contribute no outgoing edges; their paths are listed in
``parse_errors``.  Every list and mapping in the result is sorted, so the
output depends only on the inputs.
"""

from __future__ import annotations

import ast
from collections.abc import Collection, Mapping

MODULE_SUFFIX = ".py"


def module_name_for_path(relative_path: str) -> tuple[str, bool]:
    """Return ``(dotted_module_name, is_package)`` for a relative ``.py`` path.

    ``"pkg/__init__.py"`` gives ``("pkg", True)`` and ``"pkg/mod.py"`` gives
    ``("pkg.mod", False)``.  Raises ``TypeError`` for non-string input and
    ``ValueError`` for absolute paths, paths not ending in ``.py``, empty or
    non-identifier path segments, and a root-level ``__init__.py``.
    """
    if not isinstance(relative_path, str):
        raise TypeError("path must be a string")
    if not relative_path.endswith(MODULE_SUFFIX):
        raise ValueError(f"not a Python source path: {relative_path!r}")
    if relative_path.startswith("/"):
        raise ValueError(f"path must be relative: {relative_path!r}")
    parts = relative_path[: -len(MODULE_SUFFIX)].split("/")
    if any(not part or not part.isidentifier() for part in parts):
        raise ValueError(f"path is not an importable module path: {relative_path!r}")
    is_package = parts[-1] == "__init__"
    if is_package:
        parts = parts[:-1]
    if not parts:
        raise ValueError("root __init__.py has no module name")
    return ".".join(parts), is_package


def _resolve_relative(module: str, is_package: bool, level: int, name: str | None) -> str | None:
    """Return the absolute dotted base of a relative import, or ``None`` if it escapes the top."""
    parts = module.split(".")
    package_parts = parts if is_package else parts[:-1]
    drop = level - 1
    if drop > len(package_parts):
        return None
    target = package_parts[: len(package_parts) - drop]
    if name:
        target = target + name.split(".")
    return ".".join(target) if target else None


def _longest_known(dotted: str, known: set[str]) -> str | None:
    """Return the longest prefix of ``dotted`` (itself included) that is a known module."""
    parts = dotted.split(".")
    for end in range(len(parts), 0, -1):
        candidate = ".".join(parts[:end])
        if candidate in known:
            return candidate
    return None


def _collect_imports(tree: ast.AST, module: str, is_package: bool, known: set[str]) -> set[str]:
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                hit = _longest_known(alias.name, known)
                if hit is not None:
                    found.add(hit)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                base = _resolve_relative(module, is_package, node.level, node.module)
            else:
                base = node.module
            if not base:
                continue
            hit = _longest_known(base, known)
            if hit is not None:
                found.add(hit)
            for alias in node.names:
                if alias.name != "*" and f"{base}.{alias.name}" in known:
                    found.add(f"{base}.{alias.name}")
    found.discard(module)
    return found


def resolve_module_imports(
    source: str,
    module: str,
    *,
    is_package: bool = False,
    known_modules: Collection[str],
) -> list[str]:
    """Return the sorted internal modules imported by ``source``.

    ``module`` is the dotted name of the file being analysed and
    ``known_modules`` the set of internal module names.  Raises ``TypeError``
    for a non-string source, ``ValueError`` for an empty module name, and
    ``SyntaxError`` if the source does not parse.
    """
    if not isinstance(source, str):
        raise TypeError("source must be a string")
    if not isinstance(module, str) or not module:
        raise ValueError("module must be a non-empty string")
    tree = ast.parse(source)
    found = _collect_imports(tree, module, bool(is_package), set(known_modules))
    return sorted(found)


def build_import_graph(sources: Mapping[str, str]) -> dict:
    """Return the package-local import graph for ``sources``.

    ``sources`` maps repository-relative POSIX ``.py`` paths to source text.
    The result has these keys:

    - ``modules``: module name -> relative path;
    - ``imports``: module name -> sorted list of internal modules it imports;
    - ``parse_errors``: sorted relative paths whose source does not parse.

    When two paths map to the same module name, the lexicographically first
    path wins and the other is ignored.  Raises ``TypeError`` for a non-mapping
    or non-string values and ``ValueError`` for invalid paths (see
    ``module_name_for_path``).
    """
    if not isinstance(sources, Mapping):
        raise TypeError("sources must be a mapping of path to source text")
    modules: dict[str, str] = {}
    module_flags: dict[str, bool] = {}
    for path in sorted(sources):
        name, is_package = module_name_for_path(path)
        if name in modules:
            continue
        modules[name] = path
        module_flags[name] = is_package
    for path in sources.values():
        if not isinstance(path, str):
            raise TypeError("source text must be a string")

    known = set(modules)
    imports: dict[str, list[str]] = {}
    parse_errors: list[str] = []
    for name in sorted(modules):
        path = modules[name]
        try:
            tree = ast.parse(sources[path])
        except (SyntaxError, ValueError):
            parse_errors.append(path)
            imports[name] = []
            continue
        found = _collect_imports(tree, name, module_flags[name], known)
        imports[name] = sorted(found)
    return {
        "modules": dict(sorted(modules.items())),
        "imports": dict(sorted(imports.items())),
        "parse_errors": sorted(parse_errors),
    }
