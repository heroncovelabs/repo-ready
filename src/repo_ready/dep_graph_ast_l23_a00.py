"""AST-based extraction of internal Python module dependencies.

Only the standard library :mod:`ast` module is used; no code is imported or
executed.  A file's module name is derived from its POSIX path relative to the
source root (``pkg/__init__.py`` -> ``pkg``, ``pkg/mod.py`` -> ``pkg.mod``).

Every ``import`` and ``from ... import`` statement in a file, including ones
nested in functions or conditionals, is resolved to the longest *internal*
module it names.  Relative imports are resolved against the importing
module's package.  ``from pkg import name`` maps to ``pkg.name`` when that is
a known module and to ``pkg`` otherwise.  Imports of modules outside the
scanned set and self-imports are dropped.

Files that fail to parse are reported in ``parse_errors`` by relative path and
keep a node in the graph with no outgoing edges.  All outputs are sorted so
results depend only on the inputs.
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


@dataclass(frozen=True)
class ModuleGraph:
    """Internal import graph.

    ``modules`` maps module name -> relative POSIX path, ``edges`` maps every
    module name -> sorted tuple of internal modules it imports, and
    ``parse_errors`` lists relative paths that could not be read or parsed.
    """

    modules: dict[str, str] = field(default_factory=dict)
    edges: dict[str, tuple[str, ...]] = field(default_factory=dict)
    parse_errors: tuple[str, ...] = ()

    @property
    def node_count(self) -> int:
        return len(self.edges)

    @property
    def edge_count(self) -> int:
        return sum(len(deps) for deps in self.edges.values())

    def path_to_module(self) -> dict[str, str]:
        return {path: name for name, path in self.modules.items()}


def module_name_for_path(rel_path: str) -> tuple[str, bool] | None:
    """Return ``(module_name, is_package)`` for a relative ``.py`` path, or ``None``."""
    pure = PurePosixPath(str(rel_path).replace("\\", "/"))
    if pure.is_absolute() or pure.suffix != ".py" or ".." in pure.parts:
        return None
    parts = list(pure.with_suffix("").parts)
    if not parts:
        return None
    is_package = parts[-1] == "__init__"
    if is_package:
        parts = parts[:-1]
        if not parts:
            return None
    if not all(part.isidentifier() for part in parts):
        return None
    return ".".join(parts), is_package


def resolve_relative(module: str, is_package: bool, level: int, target: str | None) -> str | None:
    """Resolve a ``from <dots><target>`` import made inside ``module``.

    Returns the absolute dotted name, or ``None`` when the import climbs above
    the top-level package.
    """
    if level <= 0:
        return target or None
    package_parts = module.split(".") if is_package else module.split(".")[:-1]
    climb = level - 1
    if climb > len(package_parts):
        return None
    base = package_parts[: len(package_parts) - climb]
    if target:
        base = base + target.split(".")
    return ".".join(base) or None


def _longest_known(name: str, known: frozenset[str] | set[str]) -> str | None:
    parts = name.split(".")
    for end in range(len(parts), 0, -1):
        candidate = ".".join(parts[:end])
        if candidate in known:
            return candidate
    return None


def extract_imports(
    source: str,
    module: str,
    *,
    is_package: bool = False,
    known_modules: Iterable[str] | None = None,
    filename: str = "<unknown>",
) -> list[str]:
    """Return the sorted internal modules imported by ``source``.

    When ``known_modules`` is ``None`` every resolved absolute name is
    returned unfiltered.  Raises :class:`SyntaxError` for invalid source.
    """
    tree = ast.parse(source, filename=filename)
    known = None if known_modules is None else frozenset(known_modules)
    found: set[str] = set()

    def add(name: str | None) -> None:
        if not name:
            return
        if known is None:
            found.add(name)
            return
        hit = _longest_known(name, known)
        if hit is not None:
            found.add(hit)

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                add(alias.name)
        elif isinstance(node, ast.ImportFrom):
            base = resolve_relative(module, is_package, node.level, node.module)
            if base is None:
                continue
            for alias in node.names:
                if alias.name == "*":
                    add(base)
                    continue
                candidate = f"{base}.{alias.name}"
                if known is not None and candidate in known:
                    add(candidate)
                elif known is None and node.module is None:
                    add(candidate)
                else:
                    add(base)
    found.discard(module)
    return sorted(found)


def build_graph_from_sources(sources: Mapping[str, str]) -> ModuleGraph:
    """Build a :class:`ModuleGraph` from ``{relative_path: source_text}``.

    Paths that do not name a valid module are ignored.  When two paths map to
    the same module (``pkg.py`` and ``pkg/__init__.py``) the lexicographically
    first path wins.
    """
    modules: dict[str, tuple[str, bool]] = {}
    for rel in sorted(sources):
        named = module_name_for_path(rel)
        if named is None:
            continue
        name, is_package = named
        norm = str(PurePosixPath(str(rel).replace("\\", "/")))
        if name not in modules:
            modules[name] = (norm, is_package)
    known = frozenset(modules)
    norm_sources = {str(PurePosixPath(str(k).replace("\\", "/"))): v for k, v in sources.items()}
    edges: dict[str, tuple[str, ...]] = {}
    errors: list[str] = []
    for name in sorted(modules):
        rel, is_package = modules[name]
        text = norm_sources[rel]
        if text is None:
            errors.append(rel)
            edges[name] = ()
            continue
        try:
            deps = extract_imports(text, name, is_package=is_package, known_modules=known, filename=rel)
        except (SyntaxError, ValueError):
            errors.append(rel)
            deps = []
        edges[name] = tuple(deps)
    return ModuleGraph(
        modules={name: modules[name][0] for name in sorted(modules)},
        edges=edges,
        parse_errors=tuple(sorted(errors)),
    )


def _read_source(path: Path) -> str | None:
    try:
        info = path.lstat()
        if not stat.S_ISREG(info.st_mode) or info.st_size > MAX_FILE_BYTES:
            return None
        return path.read_bytes().decode("utf-8-sig")
    except (OSError, UnicodeDecodeError):
        return None


def scan_tree(root: str | os.PathLike[str], *, package_dir: str = "src") -> ModuleGraph:
    """Scan ``root / package_dir`` for ``*.py`` files and build their import graph.

    Symlinks, hidden directories, ``__pycache__`` and ``node_modules`` are
    skipped.  Module paths in the result are relative to ``package_dir``.
    Raises ``ValueError`` for an absolute or escaping ``package_dir`` and
    ``NotADirectoryError`` when the directory is missing.
    """
    base = Path(root).resolve()
    if not base.is_dir():
        raise NotADirectoryError("root is not a directory")
    package_path = PurePosixPath(str(package_dir).replace("\\", "/"))
    if package_path.is_absolute() or ".." in package_path.parts:
        raise ValueError("package_dir must be a relative path inside root")
    source_root = base / package_path
    if source_root.is_symlink() or not source_root.is_dir():
        raise NotADirectoryError("package_dir is not a directory inside root")

    sources: dict[str, str | None] = {}
    for dirpath, dirnames, filenames in os.walk(source_root, followlinks=False):
        dirnames[:] = sorted(
            d for d in dirnames
            if d not in SKIPPED_DIRS and not d.startswith(".") and not (Path(dirpath) / d).is_symlink()
        )
        for filename in sorted(filenames):
            if not filename.endswith(".py") or filename.startswith("."):
                continue
            full = Path(dirpath) / filename
            rel = full.relative_to(source_root).as_posix()
            if module_name_for_path(rel) is None:
                continue
            sources[rel] = _read_source(full)
    return build_graph_from_sources(sources)  # type: ignore[arg-type]
