"""AST-based internal module dependency extraction for a Python source tree.

``build_dependency_graph`` walks every regular ``*.py`` file below
``root / package_dir`` (skipping ``__pycache__``, ``node_modules``, hidden
directories and symlinks) and ``build_graph_from_sources`` does the same for an
in-memory mapping of POSIX relative path -> source text.  Each file maps to a
dotted module name relative to the package directory (``pkg/__init__.py`` is
``pkg``).

Every ``import`` and ``from ... import`` statement anywhere in a file is parsed
with the standard library :mod:`ast` module only (the code is never imported or
executed).  Relative imports are resolved against the importing module's
package, and absolute imports are resolved to the longest *internal* module
they name, so ``from pkg import sub`` depends on ``pkg.sub`` when that module
exists and on ``pkg`` otherwise.  Imports of anything outside the tree and a
module importing itself are ignored.

Files that cannot be read or parsed are reported in ``errors`` by relative path
with a short message and still appear as nodes without outgoing edges.  All
collections are sorted, so results depend only on the input files.
"""

from __future__ import annotations

import ast
import os
import stat
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Iterable, Mapping

SKIPPED_DIRS = frozenset({"__pycache__", "node_modules"})
MAX_FILE_BYTES = 2_000_000


@dataclass
class DependencyGraph:
    """Internal import graph: ``edges[a]`` lists the modules ``a`` imports."""

    modules: dict[str, str] = field(default_factory=dict)
    edges: dict[str, list[str]] = field(default_factory=dict)
    errors: list[dict[str, str]] = field(default_factory=list)

    @property
    def node_count(self) -> int:
        return len(self.modules)

    @property
    def edge_count(self) -> int:
        return sum(len(targets) for targets in self.edges.values())

    def path_to_module(self) -> dict[str, str]:
        """Return a mapping of relative POSIX path -> module name."""
        return {path: name for name, path in self.modules.items()}

    def to_dict(self) -> dict:
        return {
            "modules": dict(sorted(self.modules.items())),
            "edges": {name: list(self.edges.get(name, [])) for name in sorted(self.modules)},
            "errors": [dict(err) for err in self.errors],
        }


def module_name_for_path(rel_path: str) -> tuple[str, bool] | None:
    """Return ``(dotted_name, is_package)`` for a relative ``.py`` path, or ``None``."""
    pure = PurePosixPath(str(rel_path).replace("\\", "/"))
    if pure.suffix != ".py" or pure.is_absolute():
        return None
    parts = list(pure.with_suffix("").parts)
    if not parts or any(not part.isidentifier() for part in parts):
        return None
    if parts[-1] == "__init__":
        parts = parts[:-1]
        if not parts:
            return None
        return ".".join(parts), True
    return ".".join(parts), False


def resolve_relative(module: str, is_package: bool, level: int, name: str | None) -> str | None:
    """Resolve a relative import of ``level`` dots from ``module`` to an absolute name.

    Returns ``None`` when the import climbs above the top-level package.
    """
    if level <= 0:
        return name or None
    package = module.split(".") if is_package else module.split(".")[:-1]
    climb = level - 1
    if climb > len(package) or (climb == len(package) and not name):
        return None
    base = package[: len(package) - climb]
    if name:
        base = base + name.split(".")
    return ".".join(base) if base else None


def extract_import_targets(source: str, module: str, is_package: bool, filename: str = "<unknown>") -> list[str]:
    """Return the sorted absolute dotted names a module's import statements may refer to.

    ``from X import a`` yields ``X.a``; resolving it to the longest internal
    module then picks submodule ``X.a`` when it exists and ``X`` otherwise.  Raises :class:`SyntaxError` on bad
    source.
    """
    tree = ast.parse(source, filename=filename)
    targets: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                targets.add(alias.name)
        elif isinstance(node, ast.ImportFrom):
            base = resolve_relative(module, is_package, node.level or 0, node.module)
            if base is None:
                continue
            for alias in node.names:
                targets.add(base if alias.name == "*" else f"{base}.{alias.name}")
    return sorted(targets)


def _longest_internal(name: str, known: Iterable[str] | set[str]) -> str | None:
    parts = name.split(".")
    for end in range(len(parts), 0, -1):
        candidate = ".".join(parts[:end])
        if candidate in known:
            return candidate
    return None


def resolve_dependencies(targets: Iterable[str], module: str, known: set[str]) -> list[str]:
    """Map raw import targets to the sorted internal modules they depend on."""
    deps: set[str] = set()
    for target in targets:
        resolved = _longest_internal(target, known)
        if resolved is not None and resolved != module:
            deps.add(resolved)
    return sorted(deps)


def build_graph_from_sources(sources: Mapping[str, str]) -> DependencyGraph:
    """Build a :class:`DependencyGraph` from ``{relative_posix_path: source_text}``."""
    entries: dict[str, tuple[str, bool, str]] = {}
    for rel_path in sorted(sources):
        named = module_name_for_path(rel_path)
        if named is None:
            continue
        name, is_package = named
        posix = str(PurePosixPath(str(rel_path).replace("\\", "/")))
        if name in entries and entries[name][2] <= posix:
            continue
        entries[name] = (posix, is_package, rel_path)

    graph = DependencyGraph()
    known = set(entries)
    for name in sorted(entries):
        posix, is_package, key = entries[name]
        graph.modules[name] = posix
        source = sources[key]
        try:
            targets = extract_import_targets(source, name, is_package, filename=posix)
        except SyntaxError as exc:
            graph.errors.append({"path": posix, "error": f"SyntaxError: {exc.msg} (line {exc.lineno})"})
            graph.edges[name] = []
            continue
        except ValueError as exc:  # e.g. null bytes in source
            graph.errors.append({"path": posix, "error": f"ValueError: {exc}"})
            graph.edges[name] = []
            continue
        graph.edges[name] = resolve_dependencies(targets, name, known)
    graph.errors.sort(key=lambda err: err["path"])
    return graph


def _iter_python_files(base: Path) -> list[Path]:
    found: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(base, followlinks=False):
        dirnames[:] = sorted(d for d in dirnames if d not in SKIPPED_DIRS and not d.startswith("."))
        for filename in sorted(filenames):
            if filename.endswith(".py") and not filename.startswith("."):
                found.append(Path(dirpath) / filename)
    return found


def build_dependency_graph(root: str | os.PathLike[str], *, package_dir: str = "src") -> DependencyGraph:
    """Build the internal import graph of the Python files under ``root / package_dir``.

    ``modules`` maps each module to its POSIX path relative to ``root``.
    """
    root_path = Path(root)
    base = root_path / package_dir if package_dir else root_path
    sources: dict[str, str] = {}
    unreadable: list[dict[str, str]] = []
    if base.is_dir():
        for path in _iter_python_files(base):
            rel = path.relative_to(base).as_posix()
            try:
                info = path.lstat()
                if not stat.S_ISREG(info.st_mode) or info.st_size > MAX_FILE_BYTES:
                    continue
                sources[rel] = path.read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError) as exc:
                unreadable.append({"path": rel, "error": type(exc).__name__})
    graph = build_graph_from_sources(sources)
    prefix = PurePosixPath(package_dir) if package_dir else None

    def rooted(rel: str) -> str:
        return str(prefix / rel) if prefix is not None else rel

    graph.modules = {name: rooted(rel) for name, rel in graph.modules.items()}
    errors = [{"path": rooted(err["path"]), "error": err["error"]} for err in graph.errors + unreadable]
    graph.errors = sorted(errors, key=lambda err: err["path"])
    return graph
