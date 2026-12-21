"""Index Python class, function and constant definitions with line ranges.

``index_source`` analyses one piece of source text and
``index_repository`` analyses every ``*.py`` file of a checkout, public repo or
private repo alike.  Both rely only on :mod:`ast`: nothing is imported or
executed, and nothing is sent anywhere.

What is indexed
---------------
* Every ``class``, ``def`` and ``async def``, including methods and nested
  definitions, named by dotted qualified name.
* Constants: names bound in a module or class body by an assignment with a
  value, where the name is upper case (``MAX_SIZE``, ``_LIMIT``) or the
  annotation is ``Final``.  Function locals, attribute or subscript targets,
  augmented assignments and value-less annotations are not constants.

Definitions inside ``if``, ``try``, ``with``, loop and ``match`` blocks belong
to the enclosing scope.  Every occurrence of a conditionally repeated name is
reported.

Line ranges are 1-based and inclusive.  A class or function range starts at
its first decorator; a constant range covers its whole assignment statement.

Results are deterministic: symbols are ordered by ``(path, start_line,
end_line, qualname, kind)`` and paths are repository-relative POSIX paths.

Maintained by The Ormas team.
"""

from __future__ import annotations

import ast
import os
import re
import stat
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

__all__ = [
    "CLASS",
    "CONSTANT",
    "FUNCTION",
    "Symbol",
    "SymbolIndex",
    "index_repository",
    "index_source",
]

CLASS = "class"
FUNCTION = "function"
CONSTANT = "constant"

SKIPPED_DIRS = frozenset({"__pycache__", "node_modules"})
MAX_FILE_BYTES = 2_000_000

_CONSTANT_NAME = re.compile(r"_*[A-Z][A-Z0-9_]*")
_PARSE_ERRORS = (SyntaxError, ValueError, RecursionError, MemoryError)


@dataclass(frozen=True)
class Symbol:
    """One definition found in a Python source file."""

    path: str
    qualname: str
    kind: str
    start_line: int
    end_line: int

    @property
    def name(self) -> str:
        """The last segment of the qualified name."""
        return self.qualname.rpartition(".")[2]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class SymbolIndex:
    """Symbols of a repository plus the paths that could not be indexed."""

    symbols: tuple[Symbol, ...] = ()
    errors: tuple[str, ...] = ()

    def find(self, name: str) -> tuple[Symbol, ...]:
        """Return symbols whose qualified or unqualified name is ``name``."""
        return tuple(s for s in self.symbols if name in (s.qualname, s.name))

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable representation."""
        return {
            "symbols": [symbol.to_dict() for symbol in self.symbols],
            "errors": list(self.errors),
        }


def index_source(source: str | bytes, path: str = "<string>") -> tuple[Symbol, ...]:
    """Return the symbols defined in ``source``, labelled with ``path``.

    ``bytes`` are decoded as Python would, honouring a BOM or coding cookie.

    Raises:
        TypeError: ``source`` is not ``str``/``bytes`` or ``path`` not ``str``.
        ValueError: ``path`` is blank or ``source`` contains a null byte.
        SyntaxError: ``source`` is not valid Python.
    """
    if not isinstance(source, (str, bytes)):
        raise TypeError(f"source must be str or bytes, got {type(source).__name__}")
    if not isinstance(path, str):
        raise TypeError(f"path must be a string, got {type(path).__name__}")
    if not path.strip():
        raise ValueError("path must not be blank")
    tree = ast.parse(source)

    symbols: set[Symbol] = set()
    # An explicit stack copes with very long ``elif`` chains without recursion.
    # Entries are (node, qualified-name prefix, inside a function body).
    pending: list[tuple[ast.AST, str, bool]] = [(n, "", False) for n in tree.body]
    while pending:
        node, prefix, in_function = pending.pop()
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            is_class = isinstance(node, ast.ClassDef)
            qualname = prefix + node.name
            start = min([node.lineno, *(d.lineno for d in node.decorator_list)])
            kind = CLASS if is_class else FUNCTION
            symbols.add(Symbol(path, qualname, kind, start, node.end_lineno))
            pending.extend((n, f"{qualname}.", not is_class) for n in node.body)
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            if not in_function:
                symbols.update(
                    Symbol(path, prefix + name, CONSTANT, node.lineno, node.end_lineno)
                    for name in _constant_names(node)
                )
        else:
            # Compound statements, ``except`` handlers and ``match`` cases
            # keep their statements in the enclosing scope.
            pending.extend(
                (child, prefix, in_function)
                for child in ast.iter_child_nodes(node)
                if isinstance(child, (ast.stmt, ast.excepthandler, ast.match_case))
            )
    return tuple(sorted(symbols, key=_sort_key))


def index_repository(root: str | os.PathLike[str]) -> SymbolIndex:
    """Index every regular ``*.py`` file under ``root``.

    Symlinks, hidden directories, ``__pycache__`` and ``node_modules`` are
    skipped.  Unreadable, oversized or unparsable files, and unlistable
    directories, are reported in ``errors`` by relative path only.

    Raises:
        NotADirectoryError: ``root`` is not a directory.
    """
    base = Path(root).resolve()
    if not base.is_dir():
        raise NotADirectoryError("repository root is not a directory")

    symbols: list[Symbol] = []
    errors: list[str] = []

    def relative(path: str | os.PathLike[str]) -> str:
        return Path(path).relative_to(base).as_posix()

    def walk_error(error: OSError) -> None:
        errors.append(relative(error.filename))

    for directory, dirnames, filenames in os.walk(base, onerror=walk_error):
        dirnames[:] = [
            d for d in dirnames if d not in SKIPPED_DIRS and not d.startswith(".")
        ]
        for filename in filenames:
            if not filename.endswith(".py"):
                continue
            file = Path(directory, filename)
            relpath = relative(file)
            try:
                info = file.lstat()
                if not stat.S_ISREG(info.st_mode):
                    continue
                if info.st_size > MAX_FILE_BYTES:
                    errors.append(relpath)
                    continue
                symbols.extend(index_source(file.read_bytes(), relpath))
            except (OSError, *_PARSE_ERRORS):
                errors.append(relpath)

    return SymbolIndex(tuple(sorted(symbols, key=_sort_key)), tuple(sorted(errors)))


def _constant_names(node: ast.Assign | ast.AnnAssign) -> list[str]:
    """Return the constant names bound by an assignment statement."""
    if node.value is None:
        return []
    final = isinstance(node, ast.AnnAssign) and _is_final(node.annotation)
    pending = list(node.targets) if isinstance(node, ast.Assign) else [node.target]
    names: list[str] = []
    while pending:
        target = pending.pop()
        if isinstance(target, (ast.Tuple, ast.List)):
            pending.extend(target.elts)
        elif isinstance(target, ast.Starred):
            pending.append(target.value)
        elif isinstance(target, ast.Name) and (
            final or _CONSTANT_NAME.fullmatch(target.id)
        ):
            names.append(target.id)
    return names


def _is_final(annotation: ast.expr) -> bool:
    """Whether ``annotation`` is ``Final``, ``typing.Final`` or ``Final[...]``."""
    if isinstance(annotation, ast.Constant) and isinstance(annotation.value, str):
        head = annotation.value.partition("[")[0].strip()
        return head in ("Final", "typing.Final")
    if isinstance(annotation, ast.Subscript):
        annotation = annotation.value
    if isinstance(annotation, ast.Attribute):
        return annotation.attr == "Final"
    return isinstance(annotation, ast.Name) and annotation.id == "Final"


def _sort_key(symbol: Symbol) -> tuple[str, int, int, str, str]:
    return (
        symbol.path,
        symbol.start_line,
        symbol.end_line,
        symbol.qualname,
        symbol.kind,
    )
