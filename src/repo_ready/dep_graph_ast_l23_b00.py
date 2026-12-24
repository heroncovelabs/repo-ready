"""AST-based extraction of package-local Python import dependencies.

``build_import_graph`` parses Python sources with the stdlib :mod:`ast` module
(the code is never imported or executed) and returns an :class:`ImportGraph`
of ``(dependent, dependency)`` edges between modules of the scanned tree.
Relative imports are resolved against the importing module's package and
absolute imports are kept only when they name a module of the tree, so
stdlib and third-party imports never appear as edges.  Files that fail to
parse stay in the graph as nodes without edges and are reported in
``ImportGraph.errors``.
"""

from __future__ import annotations

import ast
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

_SKIPPED_DIRS = frozenset({"__pycache__", "node_modules", "venv"})


@dataclass(frozen=True)
class ImportGraph:
    """Package-local import graph.

    ``modules`` maps dotted module names to their POSIX file paths, ``edges``
    holds sorted ``(dependent, dependency)`` pairs and ``errors`` maps the
    paths of unparsable files to a short message.
    """

    modules: Mapping[str, str]
    edges: tuple[tuple[str, str], ...]
    errors: Mapping[str, str]

    @property
    def nodes(self) -> list[str]:
        """Return all module names in sorted order."""
        return sorted(self.modules)

    def module_for_path(self, path: str) -> str | None:
        """Return the module defined by ``path``, or ``None`` if it is unknown."""
        wanted = normalize_path(path)
        for module, module_path in self.modules.items():
            if module_path == wanted:
                return module
        return None


def normalize_path(path: str) -> str:
    """Return ``path`` as a POSIX relative path without a leading ``./``."""
    parts = [part for part in path.replace("\\", "/").split("/") if part not in ("", ".")]
    return "/".join(parts)


def module_name_for_path(path: str) -> tuple[str, bool] | None:
    """Return ``(dotted_name, is_package)`` for a ``.py`` path, else ``None``.

    ``pkg/__init__.py`` maps to ``("pkg", True)`` and ``pkg/mod.py`` to
    ``("pkg.mod", False)``.  Paths whose parts are not identifiers are rejected.
    """
    posix = PurePosixPath(normalize_path(path))
    if posix.suffix != ".py":
        return None
    parts = list(posix.with_suffix("").parts)
    is_package = parts[-1] == "__init__"
    if is_package:
        parts.pop()
    if not parts or not all(part.isidentifier() for part in parts):
        return None
    return ".".join(parts), is_package


def resolve_relative(module: str, is_package: bool, level: int, name: str | None) -> str | None:
    """Resolve a ``from <dots><name> import`` target to an absolute module name.

    Returns ``None`` when ``level`` climbs above the top-level package, as
    Python itself would reject such an import.
    """
    if level == 0:
        return name
    package = module.split(".") if is_package else module.split(".")[:-1]
    if level - 1 >= len(package):
        return None
    base = package[: len(package) - (level - 1)]
    if name:
        base.append(name)
    return ".".join(base)


def extract_imports(source: str, module: str, is_package: bool = False) -> list[str]:
    """Return sorted absolute names imported by ``source``.

    ``from x import y`` yields both ``x`` and ``x.y`` because ``y`` may be a
    submodule; callers keep whichever names exist in the tree.  Raises
    :class:`SyntaxError` when ``source`` cannot be parsed.
    """
    names: set[str] = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            base = resolve_relative(module, is_package, node.level, node.module)
            if base is None:
                continue
            names.add(base)
            names.update(f"{base}.{alias.name}" for alias in node.names if alias.name != "*")
    return sorted(names)


def build_import_graph(sources: Mapping[str, str]) -> ImportGraph:
    """Build an :class:`ImportGraph` from a ``{path: source}`` mapping.

    Paths are relative to the import root (``pkg/mod.py``); non-Python paths
    are ignored.  An imported name links to the longest known module prefix,
    so ``import pkg.sub.thing`` depends on ``pkg.sub`` when ``pkg/sub`` is a
    package without a ``thing`` module.  Self-imports are dropped.
    """
    located: dict[str, tuple[str, bool, str]] = {}
    for path in sorted(sources):
        parsed = module_name_for_path(path)
        if parsed is not None:
            name, is_package = parsed
            located[name] = (normalize_path(path), is_package, sources[path])

    edges: set[tuple[str, str]] = set()
    errors: dict[str, str] = {}
    for name, (path, is_package, source) in located.items():
        try:
            imported = extract_imports(source, name, is_package)
        except SyntaxError as exc:
            errors[path] = f"syntax error at line {exc.lineno}: {exc.msg}"
            continue
        for target in imported:
            dependency = _longest_known_prefix(target, located)
            if dependency is not None and dependency != name:
                edges.add((name, dependency))

    return ImportGraph(
        modules={name: located[name][0] for name in sorted(located)},
        edges=tuple(sorted(edges)),
        errors=dict(sorted(errors.items())),
    )


def scan_repository(root: str | Path) -> ImportGraph:
    """Read every ``.py`` file below ``root`` and build its import graph.

    Hidden directories, ``__pycache__`` and virtual environments are skipped.
    Files are decoded as UTF-8 with replacement so odd bytes surface as
    syntax errors rather than crashes.
    """
    base = Path(root)
    sources: dict[str, str] = {}
    for file in sorted(base.rglob("*.py")):
        relative = file.relative_to(base)
        if any(part.startswith(".") or part in _SKIPPED_DIRS for part in relative.parts[:-1]):
            continue
        sources[relative.as_posix()] = file.read_text(encoding="utf-8", errors="replace")
    return build_import_graph(sources)


def _longest_known_prefix(name: str, known: Mapping[str, object]) -> str | None:
    """Return the longest dotted prefix of ``name`` present in ``known``."""
    parts = name.split(".")
    for end in range(len(parts), 0, -1):
        candidate = ".".join(parts[:end])
        if candidate in known:
            return candidate
    return None
