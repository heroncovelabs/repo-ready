"""Deterministic Python symbol and import graph built with :mod:`ast`.

``build_python_symbol_graph`` walks a repository without following symlinks,
skipping ``.git``, ``.venv``, ``node_modules``, ``__pycache__`` and other hidden
directories, and parses every regular ``*.py`` file.  Each file is mapped to a
dotted module name (a leading ``src/`` directory is dropped and ``__init__``
denotes its package), and the graph records:

- class and function definitions (including methods and nested definitions,
  named by dotted qualified name);
- the absolute module names each file imports, with relative imports resolved;
- the repository-internal dependencies of each module and their reverse.

``find_impacted_modules`` uses the reverse dependencies to list every module
that may be affected by a set of changed files.

Files that cannot be read or parsed are reported by relative path only; their
contents never appear in the result.  All outputs are sorted.
"""

from __future__ import annotations

import ast
import os
import stat
from collections.abc import Container, Iterable
from dataclasses import dataclass, field
from pathlib import Path, PurePath, PurePosixPath, PureWindowsPath

SKIPPED_DIRS = frozenset({".git", ".venv", "node_modules", "__pycache__"})
MAX_FILE_BYTES = 2_000_000

CLASS = "class"
FUNCTION = "function"


@dataclass(frozen=True, order=True)
class SymbolDef:
    """A class or function defined in a repository module."""

    module: str
    qualname: str
    kind: str
    relpath: str
    line: int


@dataclass(frozen=True)
class ModuleGraph:
    """Symbols and import relationships of the Python modules in a repository.

    ``modules`` maps module names to repository-relative POSIX paths,
    ``imports`` lists every absolute module name a module imports (internal or
    not), ``dependencies`` keeps only the internal modules among them and
    ``reverse_dependencies`` maps each module to the modules importing it.
    ``parse_errors`` holds the relative paths of unreadable or invalid files.
    """

    modules: dict[str, str] = field(default_factory=dict)
    symbols: tuple[SymbolDef, ...] = ()
    imports: dict[str, tuple[str, ...]] = field(default_factory=dict)
    dependencies: dict[str, tuple[str, ...]] = field(default_factory=dict)
    reverse_dependencies: dict[str, tuple[str, ...]] = field(default_factory=dict)
    parse_errors: tuple[str, ...] = ()


def build_python_symbol_graph(repo_root: Path) -> ModuleGraph:
    """Parse the Python files under ``repo_root`` into a :class:`ModuleGraph`.

    Symlinks are never followed and nothing outside ``repo_root`` is read.
    When two files map to the same module name, the lexicographically first
    path wins.  Raises ``NotADirectoryError`` if ``repo_root`` is not a directory.
    """
    root = Path(repo_root).resolve()
    if not root.is_dir():
        raise NotADirectoryError(f"repository root is not a directory: {root}")

    modules: dict[str, str] = {}
    trees: dict[str, ast.Module] = {}
    errors: list[str] = []

    for relpath in _python_files(root):
        module = _module_name(relpath)
        if module is None or module in modules:
            continue
        tree = _parse(root / relpath)
        if tree is None:
            errors.append(relpath)
            continue
        modules[module] = relpath
        trees[module] = tree

    symbols: list[SymbolDef] = []
    imports: dict[str, tuple[str, ...]] = {}
    dependencies: dict[str, tuple[str, ...]] = {}
    reverse: dict[str, set[str]] = {module: set() for module in modules}

    for module, tree in trees.items():
        relpath = modules[module]
        symbols.extend(_collect_symbols(tree.body, module, relpath, ""))
        is_package = PurePosixPath(relpath).name == "__init__.py"
        imported = _collect_imports(tree, module, is_package, modules)
        imports[module] = tuple(sorted(imported))
        internal = {
            target
            for name in imported
            if (target := _resolve_internal(name, modules)) and target != module
        }
        dependencies[module] = tuple(sorted(internal))
        for target in internal:
            reverse[target].add(module)

    return ModuleGraph(
        modules=dict(sorted(modules.items())),
        symbols=tuple(sorted(symbols)),
        imports=dict(sorted(imports.items())),
        dependencies=dict(sorted(dependencies.items())),
        reverse_dependencies={m: tuple(sorted(reverse[m])) for m in sorted(reverse)},
        parse_errors=tuple(sorted(errors)),
    )


def find_impacted_modules(
    graph: ModuleGraph, changed_files: Iterable[str | PurePath]
) -> list[str]:
    """Return the sorted modules affected by ``changed_files``.

    A changed module impacts itself and, transitively, every module importing
    it.  Paths are repository-relative; absolute paths, paths escaping the
    repository and files that are not indexed modules are ignored.
    """
    by_path = {relpath: module for module, relpath in graph.modules.items()}
    pending = [
        by_path[rel]
        for path in changed_files
        if (rel := _normalize(path)) is not None and rel in by_path
    ]
    impacted: set[str] = set()
    while pending:
        module = pending.pop()
        if module in impacted:
            continue
        impacted.add(module)
        pending.extend(graph.reverse_dependencies.get(module, ()))
    return sorted(impacted)


def _python_files(root: Path) -> list[str]:
    """Return sorted relative paths of regular ``*.py`` files under ``root``."""
    found: list[str] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(
            d for d in dirnames if d not in SKIPPED_DIRS and not d.startswith(".")
        )
        base = Path(dirpath)
        for name in filenames:
            if not name.endswith(".py"):
                continue
            path = base / name
            try:
                info = path.lstat()
            except OSError:
                continue
            if stat.S_ISREG(info.st_mode) and info.st_size <= MAX_FILE_BYTES:
                found.append(path.relative_to(root).as_posix())
    return sorted(found)


def _module_name(relpath: str) -> str | None:
    """Map ``relpath`` to a dotted module name, or ``None`` if not importable."""
    parts = list(PurePosixPath(relpath).with_suffix("").parts)
    if len(parts) > 1 and parts[0] == "src":
        parts = parts[1:]
    if parts[-1] == "__init__":
        parts = parts[:-1]
    if not parts or not all(part.isidentifier() for part in parts):
        return None
    return ".".join(parts)


def _parse(path: Path) -> ast.Module | None:
    """Parse ``path`` as Python source, returning ``None`` on any failure."""
    try:
        source = path.read_bytes()
        return ast.parse(source, filename=path.name)
    except (OSError, SyntaxError, ValueError, RecursionError, MemoryError):
        return None


def _collect_symbols(
    body: list[ast.stmt], module: str, relpath: str, prefix: str
) -> list[SymbolDef]:
    """Collect class and function definitions in ``body``, recursively."""
    symbols: list[SymbolDef] = []
    for node in body:
        if isinstance(node, ast.ClassDef):
            kind = CLASS
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            kind = FUNCTION
        else:
            continue
        qualname = f"{prefix}{node.name}"
        symbols.append(SymbolDef(module, qualname, kind, relpath, node.lineno))
        symbols.extend(_collect_symbols(node.body, module, relpath, f"{qualname}."))
    return symbols


def _collect_imports(
    tree: ast.Module, module: str, is_package: bool, known: Container[str]
) -> set[str]:
    """Return absolute module names imported anywhere in ``tree``.

    ``from X import y`` contributes ``X``, plus ``X.y`` when that is one of the
    ``known`` modules; unresolvable relative imports are dropped.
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
            if base:
                names.add(base)
            for alias in node.names:
                submodule = f"{base}.{alias.name}" if base else alias.name
                if submodule in known:
                    names.add(submodule)
    return names


def _resolve_internal(name: str, modules: dict[str, str]) -> str | None:
    """Return the longest indexed module that ``name`` refers to, if any."""
    parts = name.split(".")
    for end in range(len(parts), 0, -1):
        candidate = ".".join(parts[:end])
        if candidate in modules:
            return candidate
    return None


def _normalize(path: str | PurePath) -> str | None:
    """Normalize ``path`` to a repository-relative POSIX path, or ``None``."""
    text = str(path).replace("\\", "/")
    posix = PurePosixPath(text)
    if (
        not text
        or posix.is_absolute()
        or PureWindowsPath(text).drive
        or ".." in posix.parts
    ):
        return None
    normalized = posix.as_posix()
    return None if normalized == "." else normalized
