"""AST-based Python import extraction and package-local resolution (stdlib ``ast`` only).

Paths are repository-relative paths to Python source files, e.g. ``pkg/sub/mod.py``.
A file ``pkg/__init__.py`` is the package ``pkg``. Module names are dotted strings.
"""

from __future__ import annotations

import ast
from collections.abc import Iterable, Mapping

__all__ = [
    "ImportSyntaxError",
    "path_to_module",
    "extract_imports",
    "resolve_imports",
    "build_import_graph",
]


class ImportSyntaxError(ValueError):
    """Raised when a Python source file cannot be parsed."""

    def __init__(self, source_name: str, detail: str) -> None:
        super().__init__(f"{source_name}: {detail}")
        self.source_name = source_name
        self.detail = detail


def path_to_module(rel_path: str) -> tuple[str, bool]:
    """Map a repo-relative ``.py`` path to ``(module_name, is_package)``.

    ``pkg/a.py`` -> ``("pkg.a", False)``; ``pkg/__init__.py`` -> ``("pkg", True)``.
    Backslashes are normalised to ``/`` and a leading ``./`` is dropped.
    Raises ``TypeError`` for non-strings and ``ValueError`` for empty, absolute,
    non-``.py``, or non-identifier paths.
    """
    if not isinstance(rel_path, str):
        raise TypeError("rel_path must be a string")
    path = rel_path.strip().replace("\\", "/")
    if not path:
        raise ValueError("path must not be empty")
    if path.startswith("/"):
        raise ValueError(f"path must be relative: {rel_path!r}")
    if path.startswith("./"):
        path = path[2:]
    if not path.endswith(".py"):
        raise ValueError(f"not a Python source file: {rel_path!r}")
    parts = path[: -len(".py")].split("/")
    is_package = parts[-1] == "__init__"
    if is_package:
        parts = parts[:-1]
    if not parts:
        raise ValueError(f"cannot derive a module name from {rel_path!r}")
    for part in parts:
        if not part.isidentifier():
            raise ValueError(f"invalid path segment {part!r} in {rel_path!r}")
    return ".".join(parts), is_package


def _relative_base(module_name: str, is_package: bool, level: int, source_name: str) -> list[str]:
    """Return the package parts that a relative import of ``level`` dots starts from."""
    parts = module_name.split(".")
    package = parts if is_package else parts[:-1]
    if level > len(package):
        raise ValueError(
            f"{source_name}: relative import level {level} goes beyond the top-level package"
        )
    return package[: len(package) - (level - 1)]


def extract_imports(
    source: str,
    module_name: str,
    is_package: bool = False,
    source_name: str | None = None,
) -> list[str]:
    """Return the sorted, de-duplicated candidate module names imported by ``source``.

    Every ``import`` statement contributes its dotted names. Every ``from ... import``
    contributes its (absolute or relative-resolved) source module plus, for each
    imported name other than ``*``, the dotted name ``<module>.<name>`` (which may be
    a submodule). Imports nested in functions or blocks are included.
    Candidates are not checked against the repository; see ``resolve_imports``.
    """
    if not isinstance(source, str):
        raise TypeError("source must be a string")
    if not isinstance(module_name, str) or not module_name:
        raise ValueError("module_name must be a non-empty string")
    name = source_name or module_name
    try:
        tree = ast.parse(source, filename=name)
    except (SyntaxError, ValueError) as exc:
        detail = getattr(exc, "msg", None) or str(exc)
        line = getattr(exc, "lineno", None)
        suffix = f" (line {line})" if line is not None else ""
        raise ImportSyntaxError(name, f"syntax error: {detail}{suffix}") from exc

    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                found.add(alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                base = _relative_base(module_name, is_package, node.level, name)
                target_parts = base + (node.module.split(".") if node.module else [])
            else:
                target_parts = node.module.split(".") if node.module else []
            if target_parts:
                found.add(".".join(target_parts))
            for alias in node.names:
                if alias.name != "*":
                    found.add(".".join(target_parts + [alias.name]))
    return sorted(found)


def resolve_imports(candidates: Iterable[str], known_modules: Iterable[str]) -> list[str]:
    """Map candidate names onto known repository modules.

    Each candidate resolves to its longest dotted prefix that is a known module;
    candidates with no known prefix (third-party or stdlib) are dropped.
    Returns a sorted, de-duplicated list.
    """
    known = set(known_modules)
    resolved: set[str] = set()
    for candidate in candidates:
        if not isinstance(candidate, str) or not candidate:
            raise ValueError("candidate names must be non-empty strings")
        parts = candidate.split(".")
        for size in range(len(parts), 0, -1):
            prefix = ".".join(parts[:size])
            if prefix in known:
                resolved.add(prefix)
                break
    return sorted(resolved)


def build_import_graph(sources: Mapping[str, str]) -> dict[str, tuple[str, ...]]:
    """Build ``{module: sorted tuple of repository modules it imports}``.

    ``sources`` maps repo-relative paths to file contents. Self-imports are dropped.
    Raises ``ImportSyntaxError`` (naming the path) for unparsable files and
    ``ValueError`` when two paths map to the same module name.
    """
    if not isinstance(sources, Mapping):
        raise TypeError("sources must be a mapping of path to source text")
    path_of: dict[str, str] = {}
    package_flag: dict[str, bool] = {}
    for path in sorted(sources):
        module, is_package = path_to_module(path)
        if module in path_of:
            raise ValueError(
                f"duplicate module {module!r} from {path_of[module]!r} and {path!r}"
            )
        path_of[module] = path
        package_flag[module] = is_package

    known = set(path_of)
    graph: dict[str, tuple[str, ...]] = {}
    for module in sorted(path_of):
        path = path_of[module]
        candidates = extract_imports(
            sources[path], module, package_flag[module], source_name=path
        )
        deps = [dep for dep in resolve_imports(candidates, known) if dep != module]
        graph[module] = tuple(deps)
    return graph
