"""AST-based import extraction and resolution for Python module sources.

``module_name_for_path`` maps a repository-relative ``*.py`` path to a dotted
module name (``pkg/__init__.py`` denotes ``pkg``).  ``extract_import_candidates``
parses one source with :mod:`ast` and returns every dotted name the source may
import, resolving relative imports against the module's own package.
``resolve_candidate`` maps a candidate to the longest known module it names, so
``from pkg import name`` depends on ``pkg.name`` when that is a module and on
``pkg`` otherwise.  ``build_import_graph`` ties these together for a mapping of
relative paths to source text.

Imports that cannot be resolved (relative imports above the top-level package,
or names outside the analysed set) produce no edge.  Files with syntax errors
are reported by path in ``parse_errors`` and contribute no edges.
"""

from __future__ import annotations

import ast
from collections.abc import Iterable, Mapping


def module_name_for_path(path: str) -> tuple[str, bool]:
    """Return ``(module_name, is_package)`` for a relative ``*.py`` path.

    Backslashes are treated as separators.  Raises ``ValueError`` for empty,
    absolute, non-``.py``, ``..``-containing or non-identifier paths, and for
    a root-level ``__init__.py`` that names no module.
    """
    if not isinstance(path, str) or not path:
        raise ValueError("path must be a non-empty string")
    posix = path.replace("\\", "/")
    if posix.startswith("/"):
        raise ValueError(f"path must be relative: {path!r}")
    parts = posix.split("/")
    if any(part in ("", ".", "..") for part in parts):
        raise ValueError(f"malformed path: {path!r}")
    if not parts[-1].endswith(".py"):
        raise ValueError(f"path must end with .py: {path!r}")
    is_package = parts[-1] == "__init__.py"
    if is_package:
        parts = parts[:-1]
    else:
        parts[-1] = parts[-1][:-3]
    if not parts:
        raise ValueError(f"path does not name a module: {path!r}")
    for part in parts:
        if not part.isidentifier():
            raise ValueError(f"not a valid module segment {part!r} in {path!r}")
    return ".".join(parts), is_package


def extract_import_candidates(source: str, module: str, is_package: bool = False) -> list[str]:
    """Return the sorted dotted names imported by ``source`` for ``module``.

    ``import a.b`` yields ``a.b``; ``from x import y`` yields ``x`` and
    ``x.y``; ``from . import y`` (or ``..``) is resolved against the package
    containing ``module`` (``module`` itself when ``is_package`` is true).
    Star imports and relative imports escaping the top-level package are
    skipped.  Raises ``SyntaxError`` for invalid source and ``ValueError`` for
    an empty module name.
    """
    if not isinstance(source, str):
        raise TypeError("source must be a string")
    if not isinstance(module, str) or not module:
        raise ValueError("module must be a non-empty string")
    tree = ast.parse(source)
    package = module if is_package else module.rpartition(".")[0]
    package_parts = package.split(".") if package else []
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                found.add(alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.level == 0:
                target_parts = node.module.split(".") if node.module else []
            else:
                up = node.level - 1
                if up > len(package_parts):
                    continue
                target_parts = package_parts[: len(package_parts) - up]
                if node.module:
                    target_parts = target_parts + node.module.split(".")
            target = ".".join(target_parts)
            if target:
                found.add(target)
            for alias in node.names:
                if alias.name == "*":
                    continue
                found.add(f"{target}.{alias.name}" if target else alias.name)
    return sorted(name for name in found if name)


def resolve_candidate(candidate: str, known: Iterable[str]) -> str | None:
    """Return the longest prefix of dotted ``candidate`` present in ``known``, or ``None``."""
    known_set = known if isinstance(known, (set, frozenset, dict)) else set(known)
    parts = candidate.split(".")
    for size in range(len(parts), 0, -1):
        name = ".".join(parts[:size])
        if name in known_set:
            return name
    return None


def build_import_graph(sources: Mapping[str, str]) -> dict:
    """Build the internal import graph for ``sources`` (relative path -> source text).

    Returns a dict with:

    - ``modules``: module name -> relative path (sorted by module name);
    - ``imports``: module name -> sorted list of internal modules it imports
      (self-imports excluded);
    - ``parse_errors``: sorted relative paths whose source has a syntax error.

    When two paths map to the same module, the lexicographically first path
    wins.  Raises ``ValueError`` for malformed paths and ``TypeError`` if a
    source is not a string.
    """
    if not isinstance(sources, Mapping):
        raise TypeError("sources must be a mapping of path to source text")
    modules: dict[str, tuple[str, bool]] = {}
    for path in sorted(sources):
        name, is_package = module_name_for_path(path)
        if name not in modules:
            modules[name] = (path, is_package)
    known = set(modules)
    imports: dict[str, list[str]] = {}
    parse_errors: list[str] = []
    for name in sorted(modules):
        path, is_package = modules[name]
        try:
            candidates = extract_import_candidates(sources[path], name, is_package)
        except SyntaxError:
            parse_errors.append(path)
            imports[name] = []
            continue
        resolved = {resolve_candidate(c, known) for c in candidates}
        resolved.discard(None)
        resolved.discard(name)
        imports[name] = sorted(resolved)
    return {
        "modules": {name: modules[name][0] for name in sorted(modules)},
        "imports": imports,
        "parse_errors": sorted(parse_errors),
    }
