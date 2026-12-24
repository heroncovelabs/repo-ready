"""AST-based internal module dependency extraction for a Python source tree.

``build_dependency_graph`` walks every regular ``*.py`` file below
``root / package_dir`` (skipping ``__pycache__``, ``node_modules``, hidden
directories and symlinks), maps each file to a dotted module name (an
``__init__.py`` names its package) and parses it with :mod:`ast` only, so no
module code is ever imported or executed.

Every ``import`` and ``from ... import`` statement in a file, including
function-local ones, is resolved to the longest *internal* module it names.
Relative imports are resolved against the importing module's package, and
``from pkg import name`` prefers the submodule ``pkg.name`` when it exists.
Imports of anything outside the tree, relative imports that climb above the
top level and self imports are ignored.  Files that cannot be decoded or
parsed are still graph nodes (with no dependencies) and are listed in
``parse_errors`` by relative path only.

``build_graph_from_sources`` does the same for an in-memory mapping of
relative paths to source text, which keeps callers and tests off the disk.
Every collection in the result is sorted, so output depends only on input.
"""

from __future__ import annotations

import ast
import os
import stat
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

SKIPPED_DIRS = frozenset({"__pycache__", "node_modules"})
MAX_FILE_BYTES = 2_000_000


@dataclass(frozen=True)
class DependencyGraph:
    """Internal import graph: ``edges[module]`` are the modules it imports."""

    modules: dict[str, str] = field(default_factory=dict)
    edges: dict[str, list[str]] = field(default_factory=dict)
    parse_errors: list[str] = field(default_factory=list)

    @property
    def node_count(self) -> int:
        return len(self.modules)

    @property
    def edge_count(self) -> int:
        return sum(len(targets) for targets in self.edges.values())

    def module_for_path(self, path: str) -> str | None:
        """Return the module defined by relative ``path``, or ``None``."""
        wanted = _normalize_path(path)
        for module, rel in self.modules.items():
            if rel == wanted:
                return module
        return None


def module_name_for_path(rel_path: str) -> str | None:
    """Map a POSIX relative ``*.py`` path to its dotted module name."""
    pure = PurePosixPath(_normalize_path(rel_path))
    if pure.suffix != ".py" or not pure.parts:
        return None
    parts = list(pure.with_suffix("").parts)
    if parts[-1] == "__init__":
        parts.pop()
    if not parts or not all(part.isidentifier() for part in parts):
        return None
    return ".".join(parts)


def resolve_relative(module: str, is_package: bool, level: int, name: str | None) -> str | None:
    """Resolve a ``level``-dot relative import of ``name`` made from ``module``."""
    if level <= 0:
        return name or None
    package = module.split(".") if is_package else module.split(".")[:-1]
    climb = level - 1
    if climb > len(package):
        return None
    base = package[: len(package) - climb]
    if name:
        base = base + name.split(".")
    return ".".join(base) or None


def extract_imports(source: str, module: str, *, is_package: bool = False) -> list[list[str]]:
    """Return candidate target lists for every import in ``source``.

    Each entry lists dotted names in order of preference; the caller keeps the
    first that is (a prefix of) an internal module.  Raises ``SyntaxError``.
    """
    tree = ast.parse(source)
    candidates: list[list[str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                candidates.append([alias.name])
        elif isinstance(node, ast.ImportFrom):
            base = resolve_relative(module, is_package, node.level, node.module)
            if base is None:
                continue
            for alias in node.names:
                if alias.name == "*":
                    candidates.append([base])
                else:
                    candidates.append([f"{base}.{alias.name}", base])
    return candidates


def _longest_internal(name: str, internal: Mapping[str, str]) -> str | None:
    parts = name.split(".")
    for end in range(len(parts), 0, -1):
        candidate = ".".join(parts[:end])
        if candidate in internal:
            return candidate
    return None


def _resolve(candidates: list[str], internal: Mapping[str, str]) -> str | None:
    for candidate in candidates:
        if candidate in internal:
            return candidate
    return _longest_internal(candidates[-1], internal)


def build_graph_from_sources(sources: Mapping[str, str]) -> DependencyGraph:
    """Build a :class:`DependencyGraph` from ``{relative_path: source}``."""
    modules: dict[str, str] = {}
    for path in sorted(sources):
        rel = _normalize_path(path)
        name = module_name_for_path(rel)
        if name is not None and name not in modules:
            modules[name] = rel
    return _build(modules, sources)


def _build(modules: dict[str, str], sources: Mapping[str, str | None]) -> DependencyGraph:
    by_path = {_normalize_path(path): text for path, text in sources.items()}
    edges: dict[str, list[str]] = {}
    errors: list[str] = []
    for name in sorted(modules):
        rel = modules[name]
        text = by_path.get(rel)
        targets: set[str] = set()
        if text is None:
            errors.append(rel)
        else:
            try:
                imports = extract_imports(text, name, is_package=rel.endswith("__init__.py"))
            except (SyntaxError, ValueError):
                errors.append(rel)
                imports = []
            for candidates in imports:
                target = _resolve(candidates, modules)
                if target is not None and target != name:
                    targets.add(target)
        edges[name] = sorted(targets)
    return DependencyGraph(
        modules=dict(sorted(modules.items())),
        edges=edges,
        parse_errors=sorted(errors),
    )


def build_dependency_graph(root: str | os.PathLike[str], *, package_dir: str = "src") -> DependencyGraph:
    """Parse the Python files under ``root / package_dir`` into a graph.

    Module paths in the result are POSIX paths relative to ``root``.
    """
    root_path = Path(root)
    base = root_path / package_dir if package_dir else root_path
    modules: dict[str, str] = {}
    sources: dict[str, str | None] = {}
    for file_path in _iter_python_files(base):
        rel_to_base = file_path.relative_to(base).as_posix()
        name = module_name_for_path(rel_to_base)
        if name is None or name in modules:
            continue
        rel = file_path.relative_to(root_path).as_posix()
        modules[name] = rel
        sources[rel] = _read_text(file_path)
    return _build(modules, sources)


def _iter_python_files(base: Path) -> list[Path]:
    found: list[Path] = []
    if not base.is_dir() or base.is_symlink():
        return found
    stack = [base]
    while stack:
        current = stack.pop()
        try:
            entries = sorted(os.scandir(current), key=lambda entry: entry.name)
        except OSError:
            continue
        for entry in entries:
            if entry.name.startswith(".") or entry.is_symlink():
                continue
            if entry.is_dir(follow_symlinks=False):
                if entry.name not in SKIPPED_DIRS:
                    stack.append(Path(entry.path))
            elif entry.name.endswith(".py") and entry.is_file(follow_symlinks=False):
                found.append(Path(entry.path))
    return sorted(found)


def _read_text(path: Path) -> str | None:
    try:
        info = path.lstat()
        if not stat.S_ISREG(info.st_mode) or info.st_size > MAX_FILE_BYTES:
            return None
        return path.read_bytes().decode("utf-8-sig")
    except (OSError, UnicodeDecodeError):
        return None


def _normalize_path(path: str) -> str:
    text = str(path).replace("\\", "/")
    while text.startswith("./"):
        text = text[2:]
    return PurePosixPath(text).as_posix()


def iter_edges(graph: DependencyGraph) -> Iterable[tuple[str, str]]:
    """Yield ``(dependent, dependency)`` pairs in sorted order."""
    for source in sorted(graph.edges):
        for target in graph.edges[source]:
            yield source, target
