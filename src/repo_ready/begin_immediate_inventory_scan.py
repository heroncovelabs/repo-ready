"""Discover executable ``BEGIN IMMEDIATE`` statements and audit them against an inventory.

Every ``.py`` file under a root directory is parsed with :mod:`ast`.  A
``BEGIN IMMEDIATE`` statement counts as *executable* when it is part of the
SQL argument of an ``execute``, ``executemany`` or ``executescript`` call
(positional, or the ``sql=`` keyword).  The SQL argument may be a string
literal or a name bound to a module-level string constant.  Comments,
docstrings, unused string literals and dynamically built SQL (f-strings,
``%``/``format`` interpolation, runtime concatenation) are never reported.

Within the SQL text, ``--`` and ``/* */`` comments are ignored, quoted
literals are respected when splitting on ``;``, and a statement matches when
it is exactly ``BEGIN IMMEDIATE`` or ``BEGIN IMMEDIATE TRANSACTION`` in any
letter case and whitespace layout.

Each occurrence is attributed to its enclosing scope: the dotted
class/function path (``Store.reserve``) or ``<module>``.  A declared
transaction inventory lists ``{"path", "scope"}`` entries; comparing it with
the scan yields matched, undeclared and stale entries.

Traversal skips ``.git``, ``__pycache__``, virtualenv and ``node_modules``
directories, never follows symlinks, and is deterministic.  Files that cannot
be decoded or parsed are listed under ``parse_errors`` instead of aborting
the scan.  Only the Python standard library is used.
"""

from __future__ import annotations

import ast
import os
import re
import stat
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import asdict, dataclass

__all__ = [
    "EXECUTE_METHODS",
    "MODULE_SCOPE",
    "Occurrence",
    "compare_inventory",
    "find_begin_immediate",
    "scan_begin_immediate",
    "scan_source",
]

EXECUTE_METHODS = frozenset({"execute", "executemany", "executescript"})
MODULE_SCOPE = "<module>"
SKIPPED_DIRS = frozenset(
    {".git", ".hg", ".tox", ".venv", "venv", "__pycache__", "node_modules"}
)
_INVENTORY_KEYS = frozenset({"path", "scope"})
_BEGIN_IMMEDIATE = re.compile(r"BEGIN\s+IMMEDIATE(?:\s+TRANSACTION)?", re.IGNORECASE)


@dataclass(frozen=True)
class Occurrence:
    """One executable ``BEGIN IMMEDIATE`` at a source location (1-based)."""

    path: str
    line: int
    column: int
    scope: str
    method: str

    @property
    def citation(self) -> str:
        return f"{self.path}:{self.line}"

    def to_dict(self) -> dict:
        return {**asdict(self), "citation": self.citation}


def _split_statements(sql: str) -> list[str]:
    """Split ``sql`` on top-level ``;`` with comments removed."""
    statements: list[str] = []
    current: list[str] = []
    i, length = 0, len(sql)
    while i < length:
        char = sql[i]
        if sql.startswith("--", i):
            end = sql.find("\n", i)
            i = length if end == -1 else end
            current.append(" ")
            continue
        if sql.startswith("/*", i):
            end = sql.find("*/", i + 2)
            i = length if end == -1 else end + 2
            current.append(" ")
            continue
        if char in "'\"`":
            end = sql.find(char, i + 1)
            end = length if end == -1 else end + 1
            current.append(sql[i:end])
            i = end
            continue
        if char == ";":
            statements.append("".join(current).strip())
            current = []
        else:
            current.append(char)
        i += 1
    statements.append("".join(current).strip())
    return [statement for statement in statements if statement]


def find_begin_immediate(sql: str) -> int:
    """Return how many statements in ``sql`` are ``BEGIN IMMEDIATE``.

    Raises ``TypeError`` when ``sql`` is not a string.
    """
    if not isinstance(sql, str):
        raise TypeError(f"sql must be a str, not {type(sql).__name__}")
    return sum(
        1 for statement in _split_statements(sql) if _BEGIN_IMMEDIATE.fullmatch(statement)
    )


def _module_constants(tree: ast.Module) -> dict[str, str]:
    """Map module-level names bound exactly once to a string constant."""
    bindings: dict[str, list[ast.expr | None]] = {}
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    bindings.setdefault(target.id, []).append(node.value)
        elif isinstance(node, (ast.AnnAssign, ast.AugAssign)):
            if isinstance(node.target, ast.Name):
                bindings.setdefault(node.target.id, []).append(
                    node.value if isinstance(node, ast.AnnAssign) else None
                )
    return {
        name: values[0].value
        for name, values in bindings.items()
        if len(values) == 1
        and isinstance(values[0], ast.Constant)
        and isinstance(values[0].value, str)
    }


class _Visitor(ast.NodeVisitor):
    def __init__(self, path: str, constants: dict[str, str]) -> None:
        self.path = path
        self.constants = constants
        self.scope: list[str] = []
        self.occurrences: list[Occurrence] = []

    def _visit_scope(self, node: ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        self.scope.append(node.name)
        self.generic_visit(node)
        self.scope.pop()

    visit_ClassDef = _visit_scope
    visit_FunctionDef = _visit_scope
    visit_AsyncFunctionDef = _visit_scope

    def _sql_text(self, node: ast.expr) -> str | None:
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            return node.value
        if isinstance(node, ast.Name):
            return self.constants.get(node.id)
        return None

    def visit_Call(self, node: ast.Call) -> None:
        func = node.func
        if isinstance(func, ast.Attribute) and func.attr in EXECUTE_METHODS:
            sql_arg = node.args[0] if node.args else next(
                (kw.value for kw in node.keywords if kw.arg == "sql"), None
            )
            sql = self._sql_text(sql_arg) if sql_arg is not None else None
            if sql is not None:
                scope = ".".join(self.scope) or MODULE_SCOPE
                for _ in range(find_begin_immediate(sql)):
                    self.occurrences.append(
                        Occurrence(self.path, node.lineno, node.col_offset + 1, scope, func.attr)
                    )
        self.generic_visit(node)


def _sort_key(occurrence: Occurrence) -> tuple:
    return (occurrence.path, occurrence.line, occurrence.column, occurrence.scope)


def scan_source(source: str, path: str = "<string>") -> list[Occurrence]:
    """Return executable ``BEGIN IMMEDIATE`` occurrences in ``source``.

    Raises ``TypeError`` when ``source`` is not a string, and ``SyntaxError``
    (or ``ValueError`` for null bytes) when it cannot be parsed.
    """
    if not isinstance(source, str):
        raise TypeError(f"source must be a str, not {type(source).__name__}")
    tree = ast.parse(source, filename=path)
    visitor = _Visitor(path, _module_constants(tree))
    visitor.visit(tree)
    return sorted(visitor.occurrences, key=_sort_key)


def _iter_python_files(root: str) -> Iterator[str]:
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        dirnames[:] = sorted(name for name in dirnames if name not in SKIPPED_DIRS)
        for filename in sorted(filenames):
            if not filename.endswith(".py"):
                continue
            path = os.path.join(dirpath, filename)
            try:
                mode = os.stat(path, follow_symlinks=False).st_mode
            except OSError:
                continue
            if stat.S_ISREG(mode):
                yield path


def _validate_inventory(inventory: Iterable[Mapping[str, str]]) -> list[tuple[str, str]]:
    """Return declared ``(path, scope)`` keys, rejecting malformed entries."""
    if isinstance(inventory, (str, bytes, Mapping)) or not isinstance(inventory, Iterable):
        raise TypeError("inventory must be an iterable of {'path', 'scope'} mappings")
    keys: list[tuple[str, str]] = []
    for index, entry in enumerate(inventory):
        if not isinstance(entry, Mapping):
            raise TypeError(f"inventory entry {index} must be a mapping")
        if set(entry) != _INVENTORY_KEYS:
            raise ValueError(
                f"inventory entry {index} must have exactly the keys 'path' and 'scope'"
            )
        path, scope = entry["path"], entry["scope"]
        for field, value in (("path", path), ("scope", scope)):
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"inventory entry {index} has an empty or non-string {field}")
        if "\\" in path or path.startswith("/"):
            raise ValueError(
                f"inventory entry {index} path must be relative and use '/' separators"
            )
        key = (path, scope)
        if key in keys:
            raise ValueError(f"inventory entry {index} duplicates {path}::{scope}")
        keys.append(key)
    return keys


def compare_inventory(
    occurrences: Iterable[Occurrence], inventory: Iterable[Mapping[str, str]]
) -> dict:
    """Compare scanned occurrences with a declared transaction inventory.

    Returns a dict with ``matched`` (declared entries with their sorted
    ``lines``), ``undeclared`` (occurrence dicts outside the inventory),
    ``stale`` (declared entries with no occurrence) and ``ok`` (true when
    nothing is undeclared or stale).  Raises ``TypeError``/``ValueError`` for a
    malformed or duplicated inventory.
    """
    declared = set(_validate_inventory(inventory))
    found: dict[tuple[str, str], list[int]] = {}
    undeclared: list[Occurrence] = []
    for occurrence in sorted(occurrences, key=_sort_key):
        key = (occurrence.path, occurrence.scope)
        if key in declared:
            found.setdefault(key, []).append(occurrence.line)
        else:
            undeclared.append(occurrence)
    stale = sorted(declared - found.keys())
    return {
        "matched": [
            {"path": path, "scope": scope, "lines": lines}
            for (path, scope), lines in sorted(found.items())
        ],
        "undeclared": [occurrence.to_dict() for occurrence in undeclared],
        "stale": [{"path": path, "scope": scope} for path, scope in stale],
        "ok": not undeclared and not stale,
    }


def scan_begin_immediate(
    root: str | os.PathLike[str], inventory: Iterable[Mapping[str, str]]
) -> dict:
    """Scan every Python file under ``root`` and audit it against ``inventory``.

    Args:
        root: Directory to scan recursively (string or path-like).  Raises
            ``NotADirectoryError`` when it is not an existing directory.
        inventory: Declared transactions as ``{"path", "scope"}`` mappings,
            with paths relative to ``root`` using ``/`` separators.

    Returns:
        The :func:`compare_inventory` result plus ``files_scanned``,
        ``total_statements``, ``statements`` (occurrence dicts sorted by path,
        line and column) and ``parse_errors`` (``{"path", "line",
        "message"}`` for files that could not be decoded or parsed).  ``ok``
        is also false when any file failed to parse.
    """
    root = os.fsdecode(os.fspath(root))
    if not os.path.isdir(root):
        raise NotADirectoryError(f"not a directory: {root}")
    declared = [{"path": path, "scope": scope} for path, scope in _validate_inventory(inventory)]

    occurrences: list[Occurrence] = []
    parse_errors: list[dict] = []
    files_scanned = 0
    for path in _iter_python_files(root):
        rel = os.path.relpath(path, root).replace(os.sep, "/")
        try:
            with open(path, "rb") as handle:
                source = handle.read().decode("utf-8")
            occurrences.extend(scan_source(source, rel))
        except OSError:
            continue
        except UnicodeDecodeError:
            parse_errors.append({"path": rel, "line": None, "message": "not valid UTF-8"})
            continue
        except SyntaxError as exc:
            parse_errors.append({"path": rel, "line": exc.lineno, "message": exc.msg})
            continue
        except ValueError as exc:
            parse_errors.append({"path": rel, "line": None, "message": str(exc)})
            continue
        files_scanned += 1

    occurrences.sort(key=_sort_key)
    comparison = compare_inventory(occurrences, declared)
    return {
        "files_scanned": files_scanned,
        "total_statements": len(occurrences),
        "statements": [occurrence.to_dict() for occurrence in occurrences],
        **comparison,
        "parse_errors": parse_errors,
        "ok": comparison["ok"] and not parse_errors,
    }
