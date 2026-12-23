"""AST-based Python import dependency extraction (stdlib ``ast`` only).

The analyzer maps every ``.py`` file under a package root to a dotted module
name, parses each file with :mod:`ast`, and resolves its imports to modules
that exist inside the same root. Relative imports (``from . import x``,
``from ..pkg import y``) are resolved against the importing module's package.
Imports that point outside the root are ignored.

Conventions:
    * Module names are dotted, e.g. ``pkg.sub.mod``; ``pkg/__init__.py`` is ``pkg``.
    * A graph is a ``dict`` mapping each module name to a sorted list of the
      module names it depends on. Self-dependencies are never recorded.
    * Malformed input raises :class:`ImportGraphError` (a ``ValueError``).
"""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Dict, Iterable, List, Set, Union

PathLike = Union[str, Path]


class ImportGraphError(ValueError):
    """Raised for syntax errors, unreadable files, invalid module paths or bad roots."""


def module_name_for_path(path: PathLike, root: PathLike) -> str:
    """Return the dotted module name of ``path`` relative to ``root``.

    ``path`` may be absolute or relative to ``root``. ``pkg/__init__.py`` maps
    to ``pkg``. Raises :class:`ImportGraphError` if the file is outside
    ``root``, is not a ``.py`` file, or does not form a valid dotted name.
    """
    root_path = Path(root).resolve()
    file_path = Path(path)
    if not file_path.is_absolute():
        file_path = root_path / file_path
    file_path = file_path.resolve()
    try:
        rel = file_path.relative_to(root_path)
    except ValueError as exc:
        raise ImportGraphError(f"{path} is outside root {root}") from exc
    if rel.suffix != ".py":
        raise ImportGraphError(f"not a Python file: {path}")
    parts = rel.with_suffix("").parts
    if parts[-1] == "__init__":
        parts = parts[:-1]
    if not parts:
        raise ImportGraphError(f"{path} does not name a module")
    for part in parts:
        if not part.isidentifier():
            raise ImportGraphError(f"invalid module path segment {part!r} in {path}")
    return ".".join(parts)


def build_module_index(root: PathLike) -> Dict[str, Path]:
    """Map every importable module under ``root`` to its file path.

    Hidden directories and directories or files whose names are not Python
    identifiers are skipped, since they cannot be imported. Raises
    :class:`ImportGraphError` if ``root`` is not a directory or if two files
    claim the same module name (``foo.py`` and ``foo/__init__.py``).
    """
    root_path = Path(root).resolve()
    if not root_path.is_dir():
        raise ImportGraphError(f"root is not a directory: {root}")
    index: Dict[str, Path] = {}
    for file_path in sorted(root_path.rglob("*.py")):
        rel_dirs = file_path.relative_to(root_path).parts[:-1]
        if any(not part.isidentifier() for part in rel_dirs):
            continue
        try:
            name = module_name_for_path(file_path, root_path)
        except ImportGraphError:
            continue
        if name in index:
            raise ImportGraphError(
                f"duplicate module {name}: {index[name]} and {file_path}"
            )
        index[name] = file_path
    return index


def resolve_imports(source: str, module: str, is_package: bool) -> List[str]:
    """Return sorted candidate absolute module names imported by ``source``.

    ``module`` is the dotted name of the file being analysed and ``is_package``
    tells whether it is an ``__init__`` module (relative imports then start at
    the module itself). Candidates are not filtered against any index: an
    ``import a.b.c`` yields ``a``, ``a.b`` and ``a.b.c``; ``from a.b import c``
    yields ``a.b`` and ``a.b.c``. Imports nested in functions or ``try`` blocks
    are included.

    Raises :class:`ImportGraphError` on a syntax error, on a null byte in the
    source, or on a relative import that climbs above the top-level package.
    """
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        raise ImportGraphError(
            f"syntax error in {module} at line {exc.lineno}: {exc.msg}"
        ) from exc
    except ValueError as exc:
        raise ImportGraphError(f"cannot parse {module}: {exc}") from exc

    package_parts = module.split(".") if is_package else module.split(".")[:-1]
    found: Set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                parts = alias.name.split(".")
                for i in range(1, len(parts) + 1):
                    found.add(".".join(parts[:i]))
        elif isinstance(node, ast.ImportFrom):
            if node.level == 0:
                base = node.module.split(".") if node.module else []
            else:
                up = node.level - 1
                if up > len(package_parts):
                    raise ImportGraphError(
                        f"relative import beyond top-level package in {module} "
                        f"at line {node.lineno}"
                    )
                base = package_parts[: len(package_parts) - up]
                if node.module:
                    base = base + node.module.split(".")
            if base:
                found.add(".".join(base))
            for alias in node.names:
                if alias.name == "*":
                    continue
                candidate = base + [alias.name]
                found.add(".".join(candidate))
    return sorted(found)


def build_graph(root: PathLike) -> Dict[str, List[str]]:
    """Build the package-local import graph of every module under ``root``.

    Every module in the index is a key, even if it imports nothing. Each value
    is the sorted list of indexed modules it imports, excluding itself.
    Raises :class:`ImportGraphError` for unreadable files or syntax errors.
    """
    index = build_module_index(root)
    graph: Dict[str, List[str]] = {}
    for name in sorted(index):
        path = index[name]
        try:
            source = path.read_text(encoding="utf-8")
        except UnicodeDecodeError as exc:
            raise ImportGraphError(f"{path} is not valid UTF-8") from exc
        candidates = resolve_imports(source, name, path.name == "__init__.py")
        deps: Set[str] = {c for c in candidates if c in index and c != name}
        graph[name] = sorted(deps)
    return graph


def modules_for_paths(
    paths: Iterable[PathLike], root: PathLike, modules: Iterable[str]
) -> List[str]:
    """Map changed file paths to the known module names they belong to.

    Non-Python paths, paths outside ``root``, and paths whose module is not in
    ``modules`` are ignored. The result is sorted and has no duplicates.
    """
    known = set(modules)
    changed: Set[str] = set()
    for path in paths:
        try:
            name = module_name_for_path(path, root)
        except ImportGraphError:
            continue
        if name in known:
            changed.add(name)
    return sorted(changed)
