"""AST-based extraction of internal Python module dependencies.

``build_import_graph`` walks every ``*.py`` file below a source root (skipping
``__pycache__`` and hidden directories), maps each file to a dotted module
name relative to that root (``pkg/__init__.py`` is ``pkg``) and parses it with
:mod:`ast`.  Every ``import`` and ``from ... import`` statement, including
nested ones, is resolved to the longest internal module it names: relative
imports are resolved against the importing module's package and absolute
imports count only when they name a module inside the root.  External and
self imports are dropped.  Files that fail to parse are reported by relative
path and contribute a node without edges.
"""

from __future__ import annotations

import ast
import os
from dataclasses import dataclass, field
from pathlib import Path

SKIPPED_DIRS = frozenset({"__pycache__"})


@dataclass(frozen=True)
class ImportGraph:
    """Internal import graph: ``edges`` maps each module to the modules it imports."""

    modules: dict[str, str] = field(default_factory=dict)
    edges: dict[str, tuple[str, ...]] = field(default_factory=dict)
    syntax_errors: tuple[str, ...] = ()


def module_name_for_path(rel_path: str) -> tuple[str, bool]:
    """Return ``(dotted module name, is_package)`` for a POSIX path relative to the root."""
    parts = rel_path[: -len(".py")].split("/")
    if parts[-1] == "__init__":
        return ".".join(parts[:-1]), True
    return ".".join(parts), False


def resolve_relative(module: str, is_package: bool, level: int, target: str | None) -> str | None:
    """Resolve a ``from <level dots><target> import`` against ``module``.

    Returns ``None`` when the import climbs above the top-level package.
    """
    package = module.split(".") if is_package else module.split(".")[:-1]
    if level > len(package):
        return None
    base = package[: len(package) - (level - 1)]
    if target:
        base = base + target.split(".")
    return ".".join(base)


def extract_import_candidates(tree: ast.AST, module: str, is_package: bool) -> list[tuple[str, ...]]:
    """Return, per import target, its candidate module names ordered longest first."""
    candidates: list[tuple[str, ...]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                candidates.append(_prefixes(alias.name))
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                base = resolve_relative(module, is_package, node.level, node.module)
            else:
                base = node.module
            if not base:
                continue
            for alias in node.names:
                if alias.name == "*":
                    candidates.append(_prefixes(base))
                else:
                    candidates.append(_prefixes(f"{base}.{alias.name}"))
    return candidates


def build_import_graph(root: str | os.PathLike[str]) -> ImportGraph:
    """Parse every Python file under ``root`` and return its internal :class:`ImportGraph`.

    When ``pkg.py`` and ``pkg/__init__.py`` both exist, the lexicographically
    first path wins.  Raises ``NotADirectoryError`` if ``root`` is not a directory.
    """
    base = Path(root)
    if not base.is_dir():
        raise NotADirectoryError(f"not a directory: {root}")

    modules: dict[str, str] = {}
    packages: dict[str, bool] = {}
    for rel_path in _python_files(base):
        name, is_package = module_name_for_path(rel_path)
        if name and name not in modules:
            modules[name] = rel_path
            packages[name] = is_package

    edges: dict[str, tuple[str, ...]] = {}
    syntax_errors: list[str] = []
    for name in sorted(modules):
        rel_path = modules[name]
        try:
            source = (base / rel_path).read_text(encoding="utf-8")
            tree = ast.parse(source, filename=rel_path)
        except (SyntaxError, UnicodeDecodeError, ValueError):
            syntax_errors.append(rel_path)
            edges[name] = ()
            continue
        targets: set[str] = set()
        for prefixes in extract_import_candidates(tree, name, packages[name]):
            internal = next((p for p in prefixes if p in modules), None)
            if internal is not None and internal != name:
                targets.add(internal)
        edges[name] = tuple(sorted(targets))

    return ImportGraph(modules=modules, edges=edges, syntax_errors=tuple(sorted(syntax_errors)))


def _prefixes(dotted: str) -> tuple[str, ...]:
    parts = dotted.split(".")
    return tuple(".".join(parts[:i]) for i in range(len(parts), 0, -1))


def _python_files(base: Path) -> list[str]:
    found: list[str] = []
    for dirpath, dirnames, filenames in os.walk(base):
        dirnames[:] = [d for d in dirnames if d not in SKIPPED_DIRS and not d.startswith(".")]
        rel_dir = Path(dirpath).relative_to(base).as_posix()
        for filename in filenames:
            if filename.endswith(".py") and not filename.startswith("."):
                found.append(filename if rel_dir == "." else f"{rel_dir}/{filename}")
    return sorted(found)
