"""Turn dotted JSON paths into safe PostgreSQL ``jsonb`` extraction chains.

A path is a sequence of object keys and array indexes, for example
``repo.owners[0].kind``:

- a key is made of ASCII letters, digits, ``_`` and ``-`` and does not start
  with ``-``; keys are case-sensitive;
- keys are separated by ``.``;
- ``[n]`` is an array index; a negative index counts from the end of the array;
- a leading ``$`` (the JSONPath root) is optional;
- whitespace around the whole path is ignored, but not inside it.

A dotted number such as ``a.0`` is the object key ``'0'``; only ``a[0]`` is an
array index. :func:`normalize_jsonb_path` returns the canonical spelling: no
``$``, no surrounding whitespace and no redundant zeros in indexes.

:func:`build_jsonb_extraction` renders the chain for a column, for use in
queries or expression indexes, for example in a public repo or private repo
migration::

    ("payload" -> 'repo' -> 'owners' -> 0 ->> 'kind')

Input is checked against an allowlist and anything else is rejected rather than
escaped, so no quote, backslash, space or statement separator from the caller
reaches the SQL. Only the Python standard library is used.
"""

from __future__ import annotations

import re

__all__ = [
    "MAX_DEPTH",
    "MAX_IDENTIFIER_LENGTH",
    "MAX_KEY_LENGTH",
    "MAX_PATH_LENGTH",
    "JsonbPathError",
    "build_jsonb_extraction",
    "normalize_jsonb_path",
    "parse_jsonb_path",
]

MAX_PATH_LENGTH = 1024
MAX_DEPTH = 32
MAX_KEY_LENGTH = 128
# PostgreSQL silently truncates longer identifiers (NAMEDATALEN - 1).
MAX_IDENTIFIER_LENGTH = 63

# PostgreSQL array subscripts for ``->`` are 32-bit integers.
_MIN_INDEX = -(2**31)
_MAX_INDEX = 2**31 - 1

_WHITESPACE = " \t\r\n"
_KEY = r"[A-Za-z0-9_][A-Za-z0-9_-]*"
_SEGMENT = re.compile(rf"(?P<dot>\.)?(?:(?P<key>{_KEY})|\[(?P<index>-?[0-9]+)\])")
_IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


class JsonbPathError(ValueError):
    """A path or column name that cannot be rendered safely."""


def parse_jsonb_path(path: str) -> tuple[str | int, ...]:
    """Split ``path`` into object keys (``str``) and array indexes (``int``).

    Raises:
        TypeError: When ``path`` is not a string.
        JsonbPathError: When ``path`` is empty, malformed or exceeds a limit.
    """
    if not isinstance(path, str):
        raise TypeError("path must be a string")
    if len(path) > MAX_PATH_LENGTH:
        raise JsonbPathError(f"path is longer than {MAX_PATH_LENGTH} characters")
    text = path.strip(_WHITESPACE)
    position = 0
    rooted = text.startswith("$")
    if rooted:
        position = 1
    if position == len(text):
        raise JsonbPathError("path has no segments")

    segments: list[str | int] = []
    while position < len(text):
        match = _SEGMENT.match(text, position)
        # A key needs a dot before it unless it starts an unrooted path; an
        # index never takes one.
        if match is None or (
            bool(match["dot"]) != (match["key"] is not None and (rooted or bool(segments)))
        ):
            raise JsonbPathError(f"malformed path at offset {position}")
        if match["key"] is not None:
            if len(match["key"]) > MAX_KEY_LENGTH:
                raise JsonbPathError(f"key at offset {position} is longer than {MAX_KEY_LENGTH} characters")
            segments.append(match["key"])
        else:
            index = int(match["index"])
            if not _MIN_INDEX <= index <= _MAX_INDEX:
                raise JsonbPathError(f"array index at offset {position} is out of range")
            segments.append(index)
        if len(segments) > MAX_DEPTH:
            raise JsonbPathError(f"path has more than {MAX_DEPTH} segments")
        position = match.end()
    return tuple(segments)


def normalize_jsonb_path(path: str) -> str:
    """Return the canonical spelling of ``path``.

    Raises the same errors as :func:`parse_jsonb_path`.
    """
    canonical = ""
    for segment in parse_jsonb_path(path):
        if isinstance(segment, int):
            canonical += f"[{segment}]"
        else:
            canonical += f".{segment}" if canonical else segment
    return canonical


def _quote_column(column: str) -> str:
    if not isinstance(column, str):
        raise TypeError("column must be a string")
    parts = column.split(".", 3)
    if len(parts) > 3 or not all(
        len(part) <= MAX_IDENTIFIER_LENGTH and _IDENTIFIER.fullmatch(part) for part in parts
    ):
        raise JsonbPathError("column must be a name, table.name or schema.table.name of plain identifiers")
    return ".".join(f'"{part}"' for part in parts)


def build_jsonb_extraction(column: str, path: str, *, as_text: bool = True) -> str:
    """Return a parenthesized SQL expression extracting ``path`` from ``column``.

    ``column`` may be qualified as ``table.name`` or ``schema.table.name``. Each
    part is double-quoted, so its case must match the catalog exactly (names
    created without quotes are lower case). With ``as_text`` the last operator
    is ``->>`` and the result is ``text``; otherwise it is ``->`` and the result
    stays ``jsonb``.

    Raises:
        TypeError: When ``column`` or ``path`` is not a string, or ``as_text``
            is not a bool.
        JsonbPathError: When ``column`` or ``path`` is rejected.
    """
    if not isinstance(as_text, bool):
        raise TypeError("as_text must be a bool")
    expression = _quote_column(column)
    segments = parse_jsonb_path(path)
    for position, segment in enumerate(segments, start=1):
        operator = "->>" if as_text and position == len(segments) else "->"
        operand = str(segment) if isinstance(segment, int) else f"'{segment}'"
        expression += f" {operator} {operand}"
    return f"({expression})"
