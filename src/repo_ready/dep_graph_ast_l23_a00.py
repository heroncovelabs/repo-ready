"""AST-based extraction of package-local Python import dependencies.

``build_graph_from_sources`` parses Python sources with the stdlib ``ast``
module (code is never imported or executed) and resolves ``import`` and
``from ... import`` statements, including relative ones, to modules that exist
in the same source tree.  Imports of third-party or stdlib modules are
ignored.  Files that fail to parse stay in the graph without dependencies and
are reported in ``ModuleGraph.errors``.  ``build_dependency_graph`` does the
same for the ``.py`` files found under a directory.
"""

from __future__ import annotations

import ast
import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

_SKIPPED_DIRS = frozenset({"__pycache__", "node_modules", "venv"})


@dataclass(frozen=True)
class ModuleGraph:
    """Package-local import graph keyed by dotted module name.

    ``modules`` maps each module to its POSIX path relative to the scanned
    root, ``dependencies`` maps each module to the sorted local modules it
    imports (never itself) and ``errors`` maps the path of each unparsable
    file to a short description.
    """

    modules: dict[str, str] = field(default_factory=dict)
    dependencies: dict[str, tuple[str, ...]] = field(default_factory=dict)
    errors: dict[str, str] = field(default_factory=dict)

    @property
    def edge_count(self) -> int:
        return sum(len(targets) for targets in self.dependencies.values())


def module_name_for_path(path: str) -> tuple[str, bool] | None:
    """Return ``(module, is_package)`` for a relative ``.py`` path.

    ``pkg/a.py`` maps to ``("pkg.a", False)`` and ``pkg/__init__.py`` to
    ``("pkg", True)``.  Returns ``None`` for non-Python files and for paths
    that cannot be imported as a module (non-identifier parts).
    """
    parts = list(normalize_path(path).parts)
    if not parts or not parts[-1].endswith(".py"):
        return None
    parts[-1] = parts[-1][: -len(".py")]
    is_package = parts[-1] == "__init__"
    if is_package:
        parts.pop()
    if not parts or not all(part.isidentifier() for part in parts):
        return None
    return ".".join(parts), is_package


def normalize_path(path: str) -> PurePosixPath:
    """Return ``path`` as a relative POSIX path without ``.`` components."""
    return PurePosixPath(*(part for part in PurePosixPath(path.replace("\\", "/")).parts if part not in (".", "/")))


def extract_imports(source: str, module: str, *, is_package: bool = False) -> list[str]:
    """Return the sorted absolute module names imported by ``source``.

    Relative imports are resolved against ``module``; ``is_package`` says
    whether ``module`` is a package ``__init__``.  For ``from X import y``
    both ``X`` and ``X.y`` are returned, since ``y`` may be a submodule.
    Relative imports reaching above the top-level package are skipped.
    Raises ``SyntaxError`` (or ``ValueError`` for null bytes) when
    ``source`` cannot be parsed.
    """
    tree = ast.parse(source)
    package = module if is_package else module.rpartition(".")[0]
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            base = _resolve_from_base(node, package)
            if base is None:
                continue
            names.add(base)
            names.update(f"{base}.{alias.name}" for alias in node.names if alias.name != "*")
    return sorted(names)


def _resolve_from_base(node: ast.ImportFrom, package: str) -> str | None:
    """Return the absolute base module of ``node``, or ``None`` if unresolvable."""
    if node.level == 0:
        return node.module
    package_parts = package.split(".") if package else []
    if node.level > len(package_parts):
        return None
    base_parts = package_parts[: len(package_parts) - node.level + 1]
    if node.module:
        base_parts.append(node.module)
    return ".".join(base_parts)


def _resolve_local(name: str, known: Mapping[str, str]) -> str | None:
    """Return the longest dotted prefix of ``name`` that is a known module."""
    parts = name.split(".")
    for end in range(len(parts), 0, -1):
        candidate = ".".join(parts[:end])
        if candidate in known:
            return candidate
    return None


def build_graph_from_sources(sources: Mapping[str, str]) -> ModuleGraph:
    """Build a ``ModuleGraph`` from a mapping of relative path to source text.

    Non-Python and non-importable paths are ignored.  When two paths map to
    the same module (``pkg/a.py`` and ``pkg/a/__init__.py``) the
    lexicographically first path wins.
    """
    located: dict[str, tuple[str, bool, str]] = {}
    for path in sorted(sources):
        named = module_name_for_path(path)
        if named is not None:
            located.setdefault(named[0], (normalize_path(path).as_posix(), named[1], sources[path]))

    modules = {module: info[0] for module, info in sorted(located.items())}
    dependencies: dict[str, tuple[str, ...]] = {}
    errors: dict[str, str] = {}
    for module, (path, is_package, source) in sorted(located.items()):
        try:
            imported = extract_imports(source, module, is_package=is_package)
        except SyntaxError as exc:
            errors[path] = f"SyntaxError: {exc.msg} (line {exc.lineno})"
            imported = []
        except ValueError as exc:
            errors[path] = f"ValueError: {exc}"
            imported = []
        targets = {_resolve_local(name, modules) for name in imported}
        dependencies[module] = tuple(sorted(target for target in targets if target and target != module))
    return ModuleGraph(modules=modules, dependencies=dependencies, errors=dict(sorted(errors.items())))


def build_dependency_graph(root: str | os.PathLike[str]) -> ModuleGraph:
    """Scan ``root`` for ``.py`` files and build their package-local import graph.

    Hidden directories, ``__pycache__``, ``node_modules`` and ``venv`` are
    skipped.  Module names are relative to ``root``, so pass the source root
    (for example ``src``) of a src-layout project.  Files that are not valid
    UTF-8 are reported in ``errors``.
    """
    base = Path(root)
    sources: dict[str, str] = {}
    decode_errors: dict[str, str] = {}
    for dirpath, dirnames, filenames in os.walk(base):
        dirnames[:] = sorted(name for name in dirnames if not name.startswith(".") and name not in _SKIPPED_DIRS)
        for filename in sorted(filenames):
            if not filename.endswith(".py"):
                continue
            file_path = Path(dirpath) / filename
            relative = file_path.relative_to(base).as_posix()
            try:
                sources[relative] = file_path.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                decode_errors[relative] = "UnicodeDecodeError: file is not valid UTF-8"
                sources[relative] = ""
    graph = build_graph_from_sources(sources)
    errors = dict(sorted({**graph.errors, **decode_errors}.items()))
    return ModuleGraph(modules=graph.modules, dependencies=graph.dependencies, errors=errors)
