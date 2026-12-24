"""AST-based internal import extraction for Python source trees.

``parse_module_imports`` parses one module's source with :mod:`ast` and returns
the absolute dotted names it may import, resolving relative imports
(``from . import x``, ``from ..pkg import y``) against the importing module's
package.  Imports nested in functions or classes are included.

``build_import_graph`` walks ``root / package_dir`` (``src`` by default),
maps every ``*.py`` file to a dotted module name (``pkg/__init__.py`` is the
module ``pkg``), resolves each import to the longest internal module it names
and returns the internal import graph.  Symlinks, ``__pycache__``,
``node_modules`` and hidden directories are skipped; files whose names are
not valid Python identifiers are not importable and are ignored.  Files that
cannot be read or parsed are reported by relative path only.

``modules_for_changed_paths`` maps changed file paths onto module names.
Every mapping is sorted, so results depend only on the files on disk.
"""

from __future__ import annotations

import ast
import os
from collections.abc import Iterable, Mapping
from pathlib import Path, PurePosixPath

SKIPPED_DIRS = frozenset({"__pycache__", "node_modules"})


def parse_module_imports(source: str | bytes, module: str, *, is_package: bool = False) -> set[str]:
    """Return the absolute dotted names imported by ``source`` belonging to ``module``.

    ``module`` is the dotted name of the module being parsed and
    ``is_package`` tells whether it is a package ``__init__`` (relative imports
    then resolve against the module itself rather than its parent).  Each
    returned name is a candidate: the module path named by the statement and,
    for ``from X import a``, also ``X.a``.  Relative imports that climb above
    the top-level package are ignored.

    Raises ``ValueError`` for an empty or non-dotted-identifier ``module``,
    ``TypeError`` for a non-text ``source`` or non-bool ``is_package`` and
    ``SyntaxError`` when ``source`` is not valid Python.
    """
    if not isinstance(source, (str, bytes)):
        raise TypeError("source must be str or bytes")
    if not isinstance(is_package, bool):
        raise TypeError("is_package must be bool")
    if not isinstance(module, str) or not module or not all(p.isidentifier() for p in module.split(".")):
        raise ValueError("module must be a dotted Python module name")
    tree = ast.parse(source)
    return _candidate_names(tree, module, is_package)


def build_import_graph(root: str | os.PathLike[str], *, package_dir: str = "src") -> dict:
    """Return the internal import graph of the Python modules under ``root / package_dir``.

    The returned dictionary has these keys:

    - ``modules``: module name -> POSIX path relative to ``root``;
    - ``imports``: module name -> sorted list of internal modules it imports
      (every module appears as a key, possibly with an empty list; self
      imports are dropped);
    - ``parse_errors``: sorted relative paths of unreadable or invalid files.

    When two files map to the same module name (``pkg.py`` and
    ``pkg/__init__.py``), the lexicographically first path wins.  Raises
    ``ValueError`` if ``package_dir`` is absolute or escapes ``root``, and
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
        try:
            tree = ast.parse((source_root / relpath).read_bytes(), filename=repo_relpath)
        except (OSError, SyntaxError, ValueError):
            errors.append(repo_relpath)
            continue
        modules[module] = repo_relpath
        trees[module] = (tree, PurePosixPath(relpath).name == "__init__.py")

    imports: dict[str, set[str]] = {module: set() for module in modules}
    for module, (tree, is_package) in trees.items():
        for name in _candidate_names(tree, module, is_package):
            target = _resolve_internal(name, modules)
            if target is not None and target != module:
                imports[module].add(target)

    return {
        "modules": dict(sorted(modules.items())),
        "imports": {module: sorted(imports[module]) for module in sorted(modules)},
        "parse_errors": sorted(errors),
    }


def modules_for_changed_paths(modules: Mapping[str, str], changed_paths: Iterable[str]) -> list[str]:
    """Return the sorted module names whose file path appears in ``changed_paths``.

    ``modules`` is the ``modules`` mapping of :func:`build_import_graph`.
    Paths are normalised to POSIX form (backslashes become ``/``, ``./``
    prefixes and duplicate separators are removed).  Paths that match no
    module, such as documentation files, are ignored.

    Raises ``TypeError`` if ``changed_paths`` is text or contains non-text
    entries, and ``ValueError`` for a blank entry.
    """
    if not isinstance(modules, Mapping):
        raise TypeError("modules must be a mapping of module name -> path")
    if isinstance(changed_paths, (str, bytes)) or not isinstance(changed_paths, Iterable):
        raise TypeError("changed_paths must be an iterable of path strings")
    path_to_module = {path: module for module, path in modules.items()}
    matched: set[str] = set()
    for index, changed in enumerate(changed_paths):
        if not isinstance(changed, str):
            raise TypeError(f"changed path {index} must be str, not {type(changed).__name__}")
        cleaned = changed.strip()
        if not cleaned:
            raise ValueError(f"changed path {index} must not be blank")
        normalized = str(PurePosixPath(cleaned.replace("\\", "/")))
        if normalized in path_to_module:
            matched.add(path_to_module[normalized])
    return sorted(matched)


def _candidate_names(tree: ast.AST, module: str, is_package: bool) -> set[str]:
    """Collect absolute dotted names referenced by every import statement in ``tree``."""
    package = module.split(".") if is_package else module.split(".")[:-1]
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                drop = node.level - 1
                if drop > len(package):
                    continue
                prefix = package[: len(package) - drop]
            else:
                prefix = []
            if node.module:
                prefix = prefix + node.module.split(".")
            if not prefix:
                continue
            base = ".".join(prefix)
            names.add(base)
            for alias in node.names:
                if alias.name != "*":
                    names.add(f"{base}.{alias.name}")
    return names


def _resolve_internal(name: str, modules: Mapping[str, str]) -> str | None:
    """Return the longest prefix of dotted ``name`` that is an internal module."""
    parts = name.split(".")
    while parts:
        candidate = ".".join(parts)
        if candidate in modules:
            return candidate
        parts.pop()
    return None


def _python_files(source_root: Path) -> list[str]:
    """Return sorted POSIX paths, relative to ``source_root``, of regular ``*.py`` files."""
    found: list[str] = []
    for dirpath, dirnames, filenames in os.walk(source_root, followlinks=False):
        current = Path(dirpath)
        dirnames[:] = sorted(
            d
            for d in dirnames
            if d not in SKIPPED_DIRS and not d.startswith(".") and not (current / d).is_symlink()
        )
        for name in filenames:
            if not name.endswith(".py"):
                continue
            path = current / name
            if path.is_symlink() or not path.is_file():
                continue
            found.append(path.relative_to(source_root).as_posix())
    return sorted(found)


def _module_name(relpath: str) -> str | None:
    """Return the dotted module name for a relative ``*.py`` path, or ``None`` if not importable."""
    parts = PurePosixPath(relpath).parts
    if parts[-1] == "__init__.py":
        parts = parts[:-1]
    else:
        parts = parts[:-1] + (parts[-1][: -len(".py")],)
    if not parts or not all(part.isidentifier() for part in parts):
        return None
    return ".".join(parts)
