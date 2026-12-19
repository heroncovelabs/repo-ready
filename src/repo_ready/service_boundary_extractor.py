"""Scan a Python source tree for module-level imports that cross package roots.

``extract_service_boundaries(files, *, roots)`` parses every supplied Python
source file with :mod:`ast` (nothing is imported or executed) and returns one
:class:`BoundaryEdge` per file, source module and target module named by a
module-level ``import`` or ``from ... import`` statement.

Module names
    ``files`` are paths to ``*.py`` files.  A path maps to a dotted module
    name after splitting dotted names and folding ``-`` into ``_``:
    ``src/billing/api/routes.py`` is ``billing.api.routes`` and
    ``src/billing/api/__init__.py`` is the package ``billing.api``.  The
    leading directories dropped from the name are the directories the
    supplied files share, up to and including the first ``src`` or ``lib``
    one: reading a whole tree gives the same names as reading its files
    under that directory.  A single file loses its directory and is named
    by its file stem.  Every supplied file is read; nothing else is.

Package groups
    ``roots`` are the declared package roots, as dotted names (``"billing"``,
    ``"billing.api"``).  A module belongs to the longest root that equals it
    or that it is nested under, so nested roots shadow their parents.  A
    module under no root is grouped by its first name segment.  An edge
    crosses a boundary (``crosses_boundary=True``) exactly when its source
    and target modules belong to different groups.

Import edges
    Only module-level statements are read: imports inside function, class or
    lambda bodies are ignored, while ``if``/``try``/``with``/``match``
    statements at module scope are descended into.  ``import a.b`` yields the
    modules ``a`` and ``a.b``; ``from a import b`` yields ``a`` and ``a.b``
    when ``b`` is an identifier; ``from a import *`` yields only ``a``.
    Relative imports resolve against the importing package (``from . import
    x`` in package ``billing.api`` yields ``billing.api.x``; in a module,
    against the package that contains it), and imports climbing above the
    first package segment are ignored.  A module importing itself yields no
    edge, duplicates are collapsed, and edges are sorted by
    ``(source_path, source_module, target_module)``.

Errors
    Blank or non-text paths, missing or unreadable files, invalid syntax,
    blank or invalid roots, and paths that do not map to a valid dotted
    module name raise ``ValueError`` naming the offending path or root.  File
    contents never appear in the message.
"""

from __future__ import annotations

import ast
import os
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

__all__ = ["BoundaryEdge", "extract_service_boundaries"]

#: Directory names that mark the top of a Python source tree.
_SOURCE_DIRS = frozenset({"src", "lib"})


@dataclass(frozen=True)
class BoundaryEdge:
    """A module-level import from ``source_module`` to ``target_module``.

    ``source_path`` is the POSIX form of the path as supplied to
    :func:`extract_service_boundaries`.  ``source_group`` and ``target_group``
    are the package groups of the two modules, and ``crosses_boundary`` is
    ``True`` when those groups differ.
    """

    source_module: str
    target_module: str
    source_path: str
    source_group: str
    target_group: str
    crosses_boundary: bool


@dataclass(frozen=True)
class _Parsed:
    """One source file mapped to a module name."""

    path: str
    module: str
    is_package: bool
    tree: ast.Module


def extract_service_boundaries(
    files: Iterable[str | os.PathLike[str]], *, roots: Iterable[str] = ()
) -> list[BoundaryEdge]:
    """Return the sorted module-level import edges found in ``files``.

    See the module docstring for how paths become module names, how ``roots``
    group modules and how imports are read.
    """
    root_names = _normalize_roots(roots)
    items = list(files)
    displays = [_as_text(item, "file path") for item in items]
    contents = [_read(item, display) for item, display in zip(items, displays)]
    parts_list = [_path_parts(display) for display in displays]
    cut = _tree_cut(parts_list)

    edges: set[BoundaryEdge] = set()
    for display, data, parts in zip(displays, contents, parts_list):
        module = ".".join(_module_parts(parts, cut, display))
        source = _Parsed(
            path=display,
            module=module,
            is_package=PurePosixPath(display).name == "__init__.py",
            tree=_parse(data, display),
        )
        for target in _imports_of(source):
            if target == source.module:
                continue
            source_group = _group_of(source.module, root_names)
            target_group = _group_of(target, root_names)
            edges.add(
                BoundaryEdge(
                    source_module=source.module,
                    target_module=target,
                    source_path=source.path,
                    source_group=source_group,
                    target_group=target_group,
                    crosses_boundary=source_group != target_group,
                )
            )
    return sorted(
        edges,
        key=lambda edge: (edge.source_path, edge.source_module, edge.target_module),
    )


def _as_text(value: str | os.PathLike[str], what: str) -> str:
    """Return ``value`` as a stripped POSIX-style string or raise ``ValueError``."""
    raw = os.fspath(value)
    if isinstance(raw, bytes):
        raise ValueError(f"{what} must be text, not bytes")
    cleaned = raw.replace("\\", "/").strip()
    if not cleaned:
        raise ValueError(f"{what} must not be blank")
    return cleaned


def _normalize_roots(roots: Iterable[str]) -> tuple[str, ...]:
    """Validate ``roots`` and return them as sorted dotted identifiers."""
    if isinstance(roots, (str, bytes, os.PathLike)):
        raise ValueError("roots must be an iterable of dotted package names")
    names: set[str] = set()
    for root in roots:
        if not isinstance(root, str):
            raise ValueError("every root must be a dotted package name")
        cleaned = root.strip().replace("/", ".").strip(".")
        if not cleaned:
            raise ValueError("root must not be blank")
        parts = cleaned.split(".")
        if not all(part.isidentifier() for part in parts):
            raise ValueError(f"root is not a valid dotted package name: {root!r}")
        names.add(".".join(parts))
    return tuple(sorted(names))


def _read(item: str | os.PathLike[str], display: str) -> bytes:
    """Read one source file or raise ``ValueError`` naming its path only.

    The normalized POSIX form is used for reading, so backslash-separated
    paths work on every platform.
    """
    try:
        return Path(display).read_bytes()
    except (OSError, ValueError) as error:
        raise ValueError(f"cannot read source file: {display}") from error


def _parse(data: bytes, display: str) -> ast.Module:
    """Parse Python source bytes or raise ``ValueError`` naming its path only."""
    try:
        return ast.parse(data, filename=display)
    except (SyntaxError, UnicodeDecodeError, ValueError, RecursionError, MemoryError) as error:
        raise ValueError(f"cannot parse source file: {display}") from error


def _path_parts(display: str) -> list[str]:
    """Return a source file path as dotted-name components."""
    parts = [part for part in PurePosixPath(display).parts if part not in ("", "/", ".")]
    if ".." in parts:
        raise ValueError(f"path must not contain '..': {display}")
    if not parts or not parts[-1].endswith(".py") or parts[-1] == ".py":
        raise ValueError(f"not a Python source file: {display}")
    filename = parts[-1]
    components: list[str] = []
    for part in parts[:-1]:
        components.extend(_component_pieces(part, display))
    if filename != "__init__.py":
        components.extend(_component_pieces(filename[: -len(".py")], display))
    return components


def _component_pieces(text: str, display: str) -> list[str]:
    """Split one path component into module name pieces or raise ``ValueError``."""
    pieces = [piece.replace("-", "_") for piece in text.split(".")]
    if not all(piece.isidentifier() for piece in pieces):
        raise ValueError(f"path does not map to a Python module: {display}")
    return pieces


def _tree_cut(parts_list: list[list[str]]) -> int:
    """Return how many leading components name the shared source tree.

    The cut reaches the first shared ``src``/``lib`` component (that
    directory is the top of the tree), and never consumes the last component
    of a path, so every file keeps at least one name component.
    """
    if not parts_list:
        return 0
    limit = min(len(parts) for parts in parts_list)
    shared = 0
    while shared < limit and all(
        parts[shared] == parts_list[0][shared] for parts in parts_list[1:]
    ):
        shared += 1
    cut = shared
    for index in range(shared):
        if parts_list[0][index] in _SOURCE_DIRS:
            cut = index + 1
            break
    keep = min(len(parts) for parts in parts_list) - 1
    return min(cut, keep)


def _module_parts(parts: list[str], cut: int, display: str) -> list[str]:
    """Return the dotted name components of one module."""
    tail = parts[cut:]
    if len(tail) > 1 and tail[0] in _SOURCE_DIRS:
        tail = tail[1:]
    if not tail:
        raise ValueError(f"path does not map to a Python module: {display}")
    if not all(part.isidentifier() for part in tail):
        raise ValueError(f"path does not map to a Python module: {display}")
    return tail


def _imports_of(source: _Parsed) -> Iterator[str]:
    """Yield every absolute module name named by a module-level import."""
    package = source.module.split(".") if source.is_package else source.module.split(".")[:-1]
    for statement in _module_level_statements(source.tree.body):
        if isinstance(statement, ast.Import):
            for alias in statement.names:
                parts = alias.name.split(".")
                for end in range(1, len(parts) + 1):
                    yield ".".join(parts[:end])
        elif isinstance(statement, ast.ImportFrom):
            base = _resolve_from(statement, package)
            if base is None:
                continue
            if statement.module or statement.level == 0:
                yield base
            for alias in statement.names:
                if alias.name != "*" and alias.name.isidentifier():
                    yield f"{base}.{alias.name}" if base else alias.name


def _resolve_from(statement: ast.ImportFrom, package: list[str]) -> str | None:
    """Return the absolute dotted module a ``from`` statement anchors on.

    Relative imports that climb above the leading package resolve to ``None``
    and are ignored.  ``from . import x`` anchors on the importing package;
    ``from .. import x`` on its parent; a module (not a package) anchors on
    the package containing it.
    """
    if not statement.level:
        return statement.module or ""
    if not package:
        return None
    climb = statement.level - 1
    if climb >= len(package):
        return None
    anchor = package[: len(package) - climb]
    if statement.module:
        anchor = anchor + statement.module.split(".")
    return ".".join(anchor)


def _module_level_statements(body: list[ast.stmt]) -> Iterator[ast.stmt]:
    """Yield ``import`` / ``from ... import`` statements at module scope."""
    pending: list[ast.stmt] = list(reversed(body))
    while pending:
        statement = pending.pop()
        if isinstance(statement, (ast.Import, ast.ImportFrom)):
            yield statement
        elif isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        else:
            pending.extend(reversed(_child_statements(statement)))


def _child_statements(statement: ast.stmt) -> list[ast.stmt]:
    """Return statements directly nested in ``statement``'s compound blocks."""
    children: list[ast.stmt] = []
    for name in ("body", "orelse", "finalbody"):
        block = getattr(statement, name, None)
        if isinstance(block, list):
            children.extend(item for item in block if isinstance(item, ast.stmt))
    for handler in getattr(statement, "handlers", ()) or ():
        if isinstance(handler, ast.ExceptHandler):
            children.extend(item for item in handler.body if isinstance(item, ast.stmt))
    for case in getattr(statement, "cases", ()) or ():
        children.extend(item for item in case.body if isinstance(item, ast.stmt))
    return children


def _group_of(module: str, roots: tuple[str, ...]) -> str:
    """Return the longest declared root equal to or covering ``module``."""
    for root in sorted(roots, key=lambda name: (-len(name.split(".")), name)):
        if module == root or module.startswith(f"{root}."):
            return root
    return module.split(".")[0]
