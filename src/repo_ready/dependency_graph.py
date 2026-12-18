"""Deterministic internal import graph for a Python source tree, built with :mod:`ast`.

``build_internal_import_graph`` parses every regular ``*.py`` file below
``root / package_dir`` (``src`` by default) without following symlinks,
skipping ``__pycache__``, ``node_modules`` and hidden directories as well as
files larger than ``MAX_FILE_BYTES``.  Each file maps to a dotted
module name relative to ``package_dir`` (``__init__`` denotes its package).
Every ``import`` and ``from ... import`` statement anywhere in a file,
including function-local ones, is resolved (relative imports included) to the
longest internal module it names; imports of anything outside the tree and a
module importing itself are ignored.

The result reports the internal edges, circular import cycles (strongly
connected components of more than one module) and fan-in/fan-out counts.
Files that cannot be read or parsed are listed by relative path only, never
by content.  Every list and mapping in the result is sorted, so the output
depends only on the files on disk.
"""

from __future__ import annotations

import ast
import os
import stat
from pathlib import Path, PurePosixPath

SKIPPED_DIRS = frozenset({"__pycache__", "node_modules"})
MAX_FILE_BYTES = 2_000_000


def build_internal_import_graph(root: str | os.PathLike[str], *, package_dir: str = "src") -> dict:
    """Return the internal import graph of the Python modules under ``root / package_dir``.

    The returned dictionary has these keys:

    - ``modules``: module name -> POSIX path relative to ``root``;
    - ``imports``: module name -> sorted list of internal modules it imports;
    - ``imported_by``: module name -> sorted list of internal modules importing it;
    - ``fan_in`` / ``fan_out``: module name -> number of distinct internal
      importers / imported modules;
    - ``cycles``: sorted list of import cycles, each a sorted list of modules;
    - ``parse_errors``: sorted relative paths of unreadable or invalid files.

    When two files map to the same module name (``pkg.py`` and
    ``pkg/__init__.py``), the lexicographically first path wins.  Raises
    ``ValueError`` if ``package_dir`` is absolute or escapes ``root`` and
    ``NotADirectoryError`` if ``root`` or the package directory is missing.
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

    modules: dict[str, str] = {}
    trees: dict[str, tuple[ast.Module, bool]] = {}
    errors: list[str] = []
    for relpath in _python_files(source_root):
        module = _module_name(relpath)
        if module is None or module in modules:
            continue
        repo_relpath = (source_root / relpath).relative_to(base).as_posix()
        tree = _parse(source_root / relpath)
        if tree is None:
            errors.append(repo_relpath)
            continue
        modules[module] = repo_relpath
        trees[module] = (tree, PurePosixPath(relpath).name == "__init__.py")

    imports: dict[str, set[str]] = {module: set() for module in modules}
    imported_by: dict[str, set[str]] = {module: set() for module in modules}
    for module, (tree, is_package) in trees.items():
        for name in _imported_names(tree, module, is_package, modules):
            target = _resolve_internal(name, modules)
            if target is not None and target != module:
                imports[module].add(target)
                imported_by[target].add(module)

    names = sorted(modules)
    return {
        "modules": {name: modules[name] for name in names},
        "imports": {name: sorted(imports[name]) for name in names},
        "imported_by": {name: sorted(imported_by[name]) for name in names},
        "fan_in": {name: len(imported_by[name]) for name in names},
        "fan_out": {name: len(imports[name]) for name in names},
        "cycles": _find_cycles(imports),
        "parse_errors": sorted(errors),
    }


def _python_files(source_root: Path) -> list[str]:
    """Return sorted paths, relative to ``source_root``, of regular ``*.py`` files."""
    found: list[str] = []
    for dirpath, dirnames, filenames in os.walk(source_root):
        dirnames[:] = sorted(d for d in dirnames if d not in SKIPPED_DIRS and not d.startswith("."))
        directory = Path(dirpath)
        for filename in filenames:
            if not filename.endswith(".py"):
                continue
            path = directory / filename
            try:
                info = path.lstat()
            except OSError:
                continue
            if stat.S_ISREG(info.st_mode) and info.st_size <= MAX_FILE_BYTES:
                found.append(path.relative_to(source_root).as_posix())
    return sorted(found)


def _module_name(relpath: str) -> str | None:
    """Map ``relpath`` to a dotted module name, or ``None`` if it is not importable."""
    parts = list(PurePosixPath(relpath).with_suffix("").parts)
    if parts[-1] == "__init__":
        parts = parts[:-1]
    if not parts or not all(part.isidentifier() for part in parts):
        return None
    return ".".join(parts)


def _parse(path: Path) -> ast.Module | None:
    """Parse ``path`` as Python source, returning ``None`` on any failure."""
    try:
        return ast.parse(path.read_bytes(), filename=path.name)
    except (OSError, SyntaxError, ValueError, RecursionError, MemoryError):
        return None


def _imported_names(tree: ast.Module, module: str, is_package: bool, known: dict[str, str]) -> set[str]:
    """Return the absolute module names imported anywhere in ``tree``.

    ``from X import y`` contributes ``X.y`` when that is a ``known`` module and
    ``X`` otherwise; relative imports reaching above the top level are dropped.
    """
    package = module.split(".") if is_package else module.split(".")[:-1]
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                if node.level - 1 > len(package):
                    continue
                anchor = package[: len(package) - (node.level - 1)]
                base = ".".join(anchor + ([node.module] if node.module else []))
            else:
                base = node.module or ""
            for alias in node.names:
                submodule = f"{base}.{alias.name}" if base else alias.name
                if submodule in known:
                    names.add(submodule)
                elif base:
                    names.add(base)
    return names


def _resolve_internal(name: str, modules: dict[str, str]) -> str | None:
    """Return the longest internal module that ``name`` refers to, if any."""
    parts = name.split(".")
    for end in range(len(parts), 0, -1):
        candidate = ".".join(parts[:end])
        if candidate in modules:
            return candidate
    return None


def _find_cycles(adjacency: dict[str, set[str]]) -> list[list[str]]:
    """Return import cycles as sorted member lists, ordered by first member.

    Uses an iterative Tarjan strongly-connected-components traversal so deep
    graphs do not hit the recursion limit.  Self-imports are never edges, so
    only components with several modules are cycles.
    """
    index_of: dict[str, int] = {}
    lowlink: dict[str, int] = {}
    stack: list[str] = []
    on_stack: set[str] = set()
    cycles: list[list[str]] = []

    def visit(node: str, work: list[tuple[str, list[str]]]) -> None:
        index_of[node] = lowlink[node] = len(index_of)
        stack.append(node)
        on_stack.add(node)
        work.append((node, sorted(adjacency[node], reverse=True)))

    for start in sorted(adjacency):
        if start in index_of:
            continue
        work: list[tuple[str, list[str]]] = []
        visit(start, work)
        while work:
            node, pending = work[-1]
            if pending:
                child = pending.pop()
                if child not in index_of:
                    visit(child, work)
                elif child in on_stack:
                    lowlink[node] = min(lowlink[node], index_of[child])
                continue
            work.pop()
            if work:
                parent = work[-1][0]
                lowlink[parent] = min(lowlink[parent], lowlink[node])
            if lowlink[node] == index_of[node]:
                component: list[str] = []
                while True:
                    member = stack.pop()
                    on_stack.discard(member)
                    component.append(member)
                    if member == node:
                        break
                if len(component) > 1:
                    cycles.append(sorted(component))
    return sorted(cycles)
