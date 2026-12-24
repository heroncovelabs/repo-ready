"""AST-based Python import dependency extraction (stdlib ``ast`` only).

Source files are mapped to dotted module names from their repository-relative
paths. Each file's imports (absolute, relative, and ``from pkg import name``
forms) are resolved to absolute names and kept only when they refer to a
package-local module that is part of the analysed file set.

Graph representation: a ``dict`` mapping every module name to a sorted list of
the package-local modules it depends on (its direct imports). Self-references
are never edges.
"""

from __future__ import annotations

import ast
from typing import Dict, List, Mapping, Set, Tuple


class DependencyParseError(ValueError):
    """Raised for unparseable sources, malformed paths or invalid relative imports."""


def module_name_from_path(path: str) -> Tuple[str, bool]:
    """Return ``(dotted_module_name, is_package)`` for a relative ``.py`` path.

    Backslashes are treated as path separators. ``pkg/__init__.py`` names the
    package ``pkg`` and sets ``is_package`` to True. Every path component must be
    a valid Python identifier.
    """
    if not isinstance(path, str):
        raise TypeError("path must be a string")
    norm = path.replace("\\", "/")
    if not norm or norm.startswith("/"):
        raise ValueError(f"path must be a non-empty relative path: {path!r}")
    if not norm.endswith(".py"):
        raise ValueError(f"path is not a Python source file: {path!r}")
    parts = norm[:-3].split("/")
    is_package = parts[-1] == "__init__"
    if is_package:
        parts = parts[:-1]
    if not parts:
        raise ValueError(f"path does not name a module: {path!r}")
    for part in parts:
        if not part.isidentifier():
            raise ValueError(f"invalid module path component {part!r} in {path!r}")
    return ".".join(parts), is_package


def _package_of(module: str, is_package: bool) -> str:
    if is_package:
        return module
    return module.rpartition(".")[0]


def _resolve_relative(module: str, is_package: bool, level: int, target: str | None) -> str:
    """Resolve a relative import of ``level`` dots against ``module``."""
    pkg = _package_of(module, is_package)
    base_parts = pkg.split(".") if pkg else []
    up = level - 1
    if up >= len(base_parts):
        raise DependencyParseError(
            f"relative import goes beyond the top-level package in {module!r}"
        )
    if up:
        base_parts = base_parts[: len(base_parts) - up]
    prefix = ".".join(base_parts)
    if target:
        return f"{prefix}.{target}" if prefix else target
    return prefix


def extract_import_refs(source: str, module: str, is_package: bool = False) -> List[str]:
    """Return sorted unique absolute import references found in ``source``.

    ``from X import Y`` contributes both ``X`` and ``X.Y``; relative imports are
    resolved against ``module``. References are not yet filtered to known modules.
    Raises ``DependencyParseError`` on a syntax error.
    """
    if not isinstance(source, str):
        raise TypeError("source must be a string")
    try:
        tree = ast.parse(source, filename=module)
    except SyntaxError as exc:
        raise DependencyParseError(
            f"syntax error in {module}: {exc.msg} (line {exc.lineno})"
        ) from exc

    refs: Set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                refs.add(alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.level == 0:
                base = node.module or ""
            else:
                base = _resolve_relative(module, is_package, node.level, node.module)
            if base:
                refs.add(base)
            for alias in node.names:
                if alias.name != "*":
                    refs.add(f"{base}.{alias.name}" if base else alias.name)
    return sorted(ref for ref in refs if ref)


def build_dependency_graph(sources: Mapping[str, str]) -> Dict[str, List[str]]:
    """Build the package-local import graph from ``{relative_path: source_text}``.

    Each module maps to the sorted list of known modules it imports. Every known
    prefix of an import reference counts, so ``import a.b.c`` depends on ``a``,
    ``a.b`` and ``a.b.c`` whichever of them exist. Raises ``ValueError`` for two
    paths naming the same module and ``DependencyParseError`` for bad sources.
    """
    if not isinstance(sources, Mapping):
        raise TypeError("sources must be a mapping of path to source text")
    by_module: Dict[str, Tuple[str, bool]] = {}
    for path in sorted(sources):
        if not isinstance(sources[path], str):
            raise TypeError(f"source for {path!r} must be a string")
        name, is_package = module_name_from_path(path)
        if name in by_module:
            raise ValueError(f"multiple files define module {name!r}")
        by_module[name] = (path, is_package)

    known = set(by_module)
    graph: Dict[str, List[str]] = {}
    for name in sorted(by_module):
        path, is_package = by_module[name]
        refs = extract_import_refs(sources[path], name, is_package)
        deps: Set[str] = set()
        for ref in refs:
            parts = ref.split(".")
            for i in range(1, len(parts) + 1):
                prefix = ".".join(parts[:i])
                if prefix in known and prefix != name:
                    deps.add(prefix)
        graph[name] = sorted(deps)
    return graph
