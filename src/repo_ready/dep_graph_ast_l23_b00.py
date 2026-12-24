"""AST-based extraction of package-local Python module dependencies.

``build_module_graph`` takes repository-relative ``.py`` paths mapped to
their source text, derives dotted module names from the paths
(``pkg/__init__.py`` is ``pkg``, ``pkg/mod.py`` is ``pkg.mod``) and parses
every file with :mod:`ast`.  ``import`` and ``from ... import`` statements,
including relative ones, are resolved against the known modules; imports of
anything outside the repository are dropped.  Files that fail to parse stay
in the graph as nodes without dependencies and are reported in ``errors``.
``scan_repository`` builds the same graph from the files under a directory.
"""

from __future__ import annotations

import ast
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath


@dataclass(frozen=True)
class ModuleGraph:
    """Package-local import graph.

    ``modules`` maps each module name to its repository-relative POSIX path,
    ``dependencies`` maps each module name to the sorted modules it imports,
    and ``errors`` maps the paths of unparsable files to an error message.
    """

    modules: dict[str, str] = field(default_factory=dict)
    dependencies: dict[str, list[str]] = field(default_factory=dict)
    errors: dict[str, str] = field(default_factory=dict)


def normalize_path(path: str) -> str:
    """Return ``path`` as a POSIX relative path without ``./`` segments."""
    return PurePosixPath(path.replace("\\", "/")).as_posix().removeprefix("./")


def module_name_for_path(path: str) -> tuple[str, bool]:
    """Return ``(module_name, is_package)`` for a relative ``.py`` path.

    Raises ``ValueError`` for paths that are not ``.py`` files or that do not
    name a module (such as a bare top-level ``__init__.py``).
    """
    pure = PurePosixPath(normalize_path(path))
    if pure.suffix != ".py" or pure.is_absolute():
        raise ValueError("path must be a relative .py file")
    parts = list(pure.with_suffix("").parts)
    is_package = parts[-1] == "__init__"
    if is_package:
        parts.pop()
    if not parts:
        raise ValueError("path does not name a module")
    return ".".join(parts), is_package


def extract_imports(source: str, module: str, is_package: bool = False) -> set[str]:
    """Return absolute dotted names imported by ``source``.

    ``module`` and ``is_package`` locate the file so relative imports can be
    resolved.  ``from x import y`` yields ``x.y`` (``y`` may be a submodule or
    an attribute; graph building falls back to ``x`` for attributes) and
    ``from x import *`` yields ``x``.  Relative imports that climb above the
    top-level package are ignored.  Raises ``SyntaxError`` for invalid source.
    """
    tree = ast.parse(source)
    package_parts = module.split(".") if is_package else module.split(".")[:-1]
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            base = _resolve_from_base(node, package_parts)
            if base is None:
                continue
            for alias in node.names:
                if alias.name == "*":
                    names.add(base)
                else:
                    names.add(f"{base}.{alias.name}" if base else alias.name)
    return names


def _resolve_from_base(node: ast.ImportFrom, package_parts: list[str]) -> str | None:
    """Return the absolute module a ``from`` import reads from, or ``None``."""
    if node.level == 0:
        return node.module
    climb = node.level - 1
    if climb > len(package_parts):
        return None
    parts = package_parts[: len(package_parts) - climb]
    if node.module:
        parts = [*parts, node.module]
    return ".".join(parts)


def _resolve_known(name: str, known: Mapping[str, str]) -> str | None:
    """Return the longest known module that is ``name`` or one of its parents."""
    parts = name.split(".")
    while parts:
        candidate = ".".join(parts)
        if candidate in known:
            return candidate
        parts.pop()
    return None


def build_module_graph(sources: Mapping[str, str]) -> ModuleGraph:
    """Build a :class:`ModuleGraph` from relative ``.py`` paths and their source.

    When two paths map to the same module name, the lexicographically first
    path wins.  Self-imports are not recorded as dependencies.
    """
    located: dict[str, tuple[str, bool]] = {}
    modules: dict[str, str] = {}
    for raw_path in sorted(sources, key=normalize_path):
        path = normalize_path(raw_path)
        name, is_package = module_name_for_path(path)
        if name not in modules:
            modules[name] = path
            located[name] = (raw_path, is_package)

    dependencies: dict[str, list[str]] = {}
    errors: dict[str, str] = {}
    for name in sorted(modules):
        raw_path, is_package = located[name]
        try:
            imported = extract_imports(sources[raw_path], name, is_package)
        except SyntaxError as exc:
            errors[modules[name]] = f"line {exc.lineno}: {exc.msg}"
            imported = set()
        resolved = {_resolve_known(item, modules) for item in imported}
        dependencies[name] = sorted(dep for dep in resolved if dep is not None and dep != name)
    return ModuleGraph(modules=dict(sorted(modules.items())), dependencies=dependencies, errors=errors)


def scan_repository(root: str | Path, exclude_dirs: Iterable[str] = ("__pycache__",)) -> ModuleGraph:
    """Build a :class:`ModuleGraph` from every ``.py`` file under ``root``.

    Hidden directories and directories named in ``exclude_dirs`` are skipped.
    Files are decoded as UTF-8; undecodable bytes are replaced.
    """
    root_path = Path(root)
    excluded = set(exclude_dirs)
    sources: dict[str, str] = {}
    for file_path in sorted(root_path.rglob("*.py")):
        relative = file_path.relative_to(root_path)
        if any(part.startswith(".") or part in excluded for part in relative.parts[:-1]):
            continue
        if relative.as_posix() == "__init__.py" or not file_path.is_file():
            continue
        sources[relative.as_posix()] = file_path.read_text(encoding="utf-8", errors="replace")
    return build_module_graph(sources)
