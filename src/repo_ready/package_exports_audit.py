"""Deterministic static audit of package ``__all__`` exports.

``audit_python_all_exports`` walks ``root / src_dir`` (``src`` by default)
without importing or executing the audited files: every regular, non-symlink
``__init__.py`` is parsed with :mod:`ast` and its module-level bindings are
compared with the string literals assigned to ``__all__``.  Non-package
``*.py`` files and directories without an ``__init__.py`` are ignored.  Directory symlinks are never followed and
hidden directories, ``__pycache__``, ``node_modules``, ``.git``, ``.venv`` and
``venv`` are pruned.  Traversal and all reported lists are sorted, so the
result depends only on the files on disk.

The returned dictionary has exactly these keys:

``packages``
    A path-sorted list with one entry per successfully parsed
    ``__init__.py``.  Each entry has exactly ``path`` (POSIX path relative to
    ``root``), ``has_all`` (whether a module-level ``__all__`` assignment or
    augmented assignment was seen), ``missing`` (sorted unique public
    module-level bindings not listed in the statically known ``__all__``)
    and ``undefined`` (sorted unique string-literal ``__all__`` entries with
    no module-level binding).
``parse_errors``
    Sorted ``root``-relative POSIX paths of ``__init__.py`` files that could
    not be read or parsed.
``ok``
    True exactly when ``parse_errors`` is empty and every package has an
    ``__all__`` with no ``missing`` or ``undefined`` names.

Bindings are collected from module-level function/async function/class
definitions, assignments with values, augmented assignments, imports and
statements inside ``if``/``try``/``with``/``for``/``while``/``match`` blocks.
Function, class and lambda bodies are never entered.  ``import a.b`` binds
``a``; ``import a.b as c`` binds ``c``; ``from x import y as z`` binds ``z``;
``from __future__ import ...`` binds nothing and star imports contribute no
statically known names.  Names starting with ``_`` are private and therefore
never required in ``__all__``, but a private name listed there must still be
bound.

``__all__`` is read only from direct ``Assign``, valued ``AnnAssign`` and
``AugAssign`` statements at module level (including control-flow blocks).
List/tuple literals of string literals and ``+=`` with such literals are
supported, as is literal concatenation with ``+``.  A direct assignment
replaces earlier exports and ``+=`` adds to them.  Dynamic or otherwise
non-literal expressions are never evaluated: they contribute only the string
literals that can be recovered structurally, and an assignment containing no
recoverable strings replaces the previous exports with an empty set.
"""

from __future__ import annotations

import ast
import os
import posixpath
import stat
from pathlib import Path, PurePosixPath

__all__ = ["audit_python_all_exports"]

SKIPPED_DIRS = frozenset({".git", ".venv", "venv", "node_modules", "__pycache__"})

_TRY_NODES = (ast.Try, ast.TryStar) if hasattr(ast, "TryStar") else (ast.Try,)


class _ModuleScan:
    """Mutable binding/export state for one package ``__init__.py``."""

    __slots__ = ("bindings", "exports", "has_all")

    def __init__(self) -> None:
        self.bindings: set[str] = set()
        self.exports: set[str] = set()
        self.has_all: bool = False


def audit_python_all_exports(
    root: str | os.PathLike[str], *, src_dir: str = "src"
) -> dict:
    """Audit package ``__init__.py`` files below ``root / src_dir``.

    ``root`` may be any path-like object and is resolved first;
    ``NotADirectoryError`` is raised when it is missing or is not a
    directory.  ``src_dir`` is keyword-only, has backslashes normalized to
    POSIX separators, and may not be absolute or escape ``root``.
    ``''`` and ``'.'`` both mean ``root`` itself.  A missing or symlinked
    source directory raises ``NotADirectoryError``.

    The result is a JSON-serializable dictionary with exactly these keys:

    * ``packages``: path-sorted ``{"path", "has_all", "missing",
      "undefined"}`` entries, one per parsed ``__init__.py``;
    * ``parse_errors``: sorted relative paths of unreadable or invalid files;
    * ``ok``: true only when there are no parse errors and every package has
      an ``__all__`` with empty ``missing`` and ``undefined`` lists.

    Unreadable or unparseable ``__init__.py`` files are reported by relative
    path only; their contents and exception details are never included.
    Dynamic ``__all__`` expressions are not evaluated: only string literals
    recoverable from list/tuple literals and ``+`` concatenation are used.
    """
    base = Path(root).resolve()
    if not base.is_dir():
        raise NotADirectoryError("root is not a directory")
    source_root = _source_root(base, src_dir)

    packages: list[dict] = []
    parse_errors: list[str] = []
    for relpath in _package_init_files(source_root):
        path = source_root / relpath
        repo_relpath = path.relative_to(base).as_posix()
        tree = _parse(path)
        if tree is None:
            parse_errors.append(repo_relpath)
            continue
        scan = _scan_module(tree)
        public = {name for name in scan.bindings if not name.startswith("_")}
        packages.append(
            {
                "path": repo_relpath,
                "has_all": scan.has_all,
                "missing": sorted(public - scan.exports),
                "undefined": sorted(scan.exports - scan.bindings),
            }
        )

    packages.sort(key=lambda entry: entry["path"])
    parse_errors.sort()
    ok = not parse_errors and all(
        entry["has_all"] and not entry["missing"] and not entry["undefined"]
        for entry in packages
    )
    return {"packages": packages, "parse_errors": parse_errors, "ok": ok}


def _source_root(base: Path, src_dir: str | os.PathLike[str]) -> Path:
    """Resolve ``src_dir`` below ``base`` or raise the documented error.

    Backslashes are treated as separators.  Parent components that collapse
    back inside the tree (``lib/../pkg``) are accepted, while absolute paths,
    paths whose normalized form still escapes ``base`` and paths ending in a
    parent reference are rejected.
    """
    raw = str(src_dir).replace("\\", "/")
    spelled = PurePosixPath(raw)
    if spelled.is_absolute():
        raise ValueError("src_dir must be a relative path inside root")
    if spelled.parts and spelled.parts[-1] == "..":
        raise ValueError("src_dir must be a relative path inside root")
    normalized = PurePosixPath(posixpath.normpath(raw))
    if normalized.is_absolute() or ".." in normalized.parts:
        raise ValueError("src_dir must be a relative path inside root")
    candidate = base / normalized
    if candidate.is_symlink() or not candidate.is_dir():
        raise NotADirectoryError("src_dir is not a directory inside root")
    return candidate


def _package_init_files(source_root: Path) -> list[str]:
    """Return sorted POSIX paths of regular ``__init__.py`` files."""
    found: list[str] = []
    for dirpath, dirnames, filenames in os.walk(source_root, followlinks=False):
        dirnames[:] = sorted(
            name
            for name in dirnames
            if name not in SKIPPED_DIRS and not name.startswith(".")
        )
        directory = Path(dirpath)
        for filename in sorted(filenames):
            if filename != "__init__.py":
                continue
            path = directory / filename
            try:
                info = path.lstat()
            except OSError:
                continue
            if stat.S_ISREG(info.st_mode):
                found.append(path.relative_to(source_root).as_posix())
    return sorted(found)


def _parse(path: Path) -> ast.Module | None:
    """Parse ``path`` without executing it, returning ``None`` on failure."""
    try:
        return ast.parse(path.read_bytes(), filename=path.name)
    except (OSError, SyntaxError, ValueError, RecursionError, MemoryError):
        return None


def _scan_module(tree: ast.Module) -> _ModuleScan:
    """Collect module-level bindings and statically known ``__all__`` names.

    Statements are visited in source order so a direct ``__all__`` assignment
    replaces earlier exports and ``+=`` extends them.  Control-flow bodies
    are pushed onto an explicit stack, which keeps deep nesting from hitting
    the interpreter recursion limit.
    """
    scan = _ModuleScan()
    stack: list[ast.stmt] = list(reversed(tree.body))
    while stack:
        node = stack.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            scan.bindings.add(node.name)
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                scan.bindings.update(_target_names(target))
            if any(_is_all_target(target) for target in node.targets):
                scan.has_all = True
                scan.exports = _static_export_strings(node.value)
        elif isinstance(node, ast.AnnAssign):
            if node.value is None:
                continue
            scan.bindings.update(_target_names(node.target))
            if _is_all_target(node.target):
                scan.has_all = True
                scan.exports = _static_export_strings(node.value)
        elif isinstance(node, ast.AugAssign):
            scan.bindings.update(_target_names(node.target))
            if _is_all_target(node.target):
                scan.has_all = True
                if isinstance(node.op, ast.Add):
                    scan.exports.update(_static_export_strings(node.value))
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.asname:
                    scan.bindings.add(alias.asname)
                else:
                    scan.bindings.add(alias.name.split(".", 1)[0])
        elif isinstance(node, ast.ImportFrom):
            if node.level == 0 and node.module == "__future__":
                continue
            for alias in node.names:
                if alias.name == "*":
                    continue
                scan.bindings.add(alias.asname or alias.name)
        elif isinstance(node, ast.If):
            _push_blocks(stack, node.body, node.orelse)
        elif isinstance(node, (ast.For, ast.AsyncFor)):
            scan.bindings.update(_target_names(node.target))
            _push_blocks(stack, node.body, node.orelse)
        elif isinstance(node, ast.While):
            _push_blocks(stack, node.body, node.orelse)
        elif isinstance(node, (ast.With, ast.AsyncWith)):
            for item in node.items:
                if item.optional_vars is not None:
                    scan.bindings.update(_target_names(item.optional_vars))
            _push_blocks(stack, node.body)
        elif isinstance(node, _TRY_NODES):
            _push_blocks(
                stack,
                node.body,
                *(handler.body for handler in node.handlers),
                node.orelse,
                node.finalbody,
            )
        elif isinstance(node, ast.Match):
            _push_blocks(stack, *(case.body for case in node.cases))
    return scan


def _push_blocks(stack: list[ast.stmt], *blocks: list[ast.stmt]) -> None:
    """Push ``blocks`` so the first block is processed first."""
    for block in reversed(blocks):
        stack.extend(reversed(block))


def _is_all_target(target: ast.expr) -> bool:
    return isinstance(target, ast.Name) and target.id == "__all__"


def _target_names(target: ast.expr) -> set[str]:
    """Return names bound by an assignment/for/with target."""
    if isinstance(target, ast.Name):
        return {target.id}
    if isinstance(target, (ast.Tuple, ast.List)):
        names: set[str] = set()
        for element in target.elts:
            names.update(_target_names(element))
        return names
    if isinstance(target, ast.Starred):
        return _target_names(target.value)
    return set()


def _static_export_strings(node: ast.AST) -> set[str]:
    """Return string literals structurally recoverable from ``node``.

    Only literal sequences, their starred elements and ``+`` concatenation
    are inspected; arbitrary expressions are never evaluated.  A dynamic part
    contributes nothing while literal siblings are still verified.
    """
    if isinstance(node, ast.Constant):
        return {node.value} if isinstance(node.value, str) else set()
    if isinstance(node, (ast.List, ast.Tuple)):
        names: set[str] = set()
        for element in node.elts:
            names.update(_static_export_strings(element))
        return names
    if isinstance(node, ast.Starred):
        return _static_export_strings(node.value)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        return _static_export_strings(node.left) | _static_export_strings(node.right)
    return set()