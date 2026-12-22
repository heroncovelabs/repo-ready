"""Classify PostgreSQL indexes by the overhead of their covering (``INCLUDE``) columns.

:func:`classifyIndexBloat` statically reads DDL text and reports every index
declared by ``CREATE INDEX`` or by a ``PRIMARY KEY`` / ``UNIQUE`` constraint.
Column types come from ``CREATE TABLE``, ``ALTER TABLE ... ADD [COLUMN]`` and
``ALTER TABLE ... ALTER [COLUMN] ... TYPE`` statements in the same text. Nothing
is executed and no database is contacted, so it behaves the same on a public
repo and a private repo.

Widths are estimates in bytes. Fixed-size types use their storage size;
``char(n)``, ``varchar(n)`` and ``bit(n)`` use the declared length (one byte per
character) plus a length header; ``numeric(p, s)`` is estimated from its
precision. Types with no declared bound (``text``, ``bytea``, ``json``,
``jsonb``, ``xml``, ``tsvector``, unsized ``varchar`` and ``numeric``, arrays)
are *unbounded*. Other types, undeclared columns and key expressions are
*unknown*.

Each index gets one Graded overhead class, the first that applies:

- ``none``: no ``INCLUDE`` columns;
- ``heavy``: an ``INCLUDE`` column is unbounded or wider than
  ``max_column_bytes``, or the known ``INCLUDE`` widths total more than
  ``max_include_bytes``;
- ``unknown``: an ``INCLUDE`` column has unknown width;
- ``moderate``: the ``INCLUDE`` widths total more than ``light_include_bytes``;
- ``light``: everything else.

Findings use these rules:

- ``oversized_include_column`` (warning): a non-key column is unbounded or wider
  than ``max_column_bytes``;
- ``include_bytes_exceeded`` (warning): the known non-key widths total more than
  ``max_include_bytes``;
- ``unknown_include_width`` (info): a non-key column cannot be sized.

``DROP`` and ``RENAME`` statements are not tracked. Only the Python standard
library is used and results are fully deterministic.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass

from repo_ready.sql_migration_auditor import _ident, _quoted_end, _split_statements, _split_top_level

__all__ = [
    "CLASSES",
    "RULES",
    "SEVERITIES",
    "IndexBloatFinding",
    "IndexColumn",
    "IndexProfile",
    "classifyIndexBloat",
    "renderIndexBloatReport",
]

WARNING = "warning"
INFO = "info"

SEVERITIES = (WARNING, INFO)
RULES = ("oversized_include_column", "include_bytes_exceeded", "unknown_include_width")
CLASSES = ("none", "light", "moderate", "heavy", "unknown")

_SEVERITY_ORDER = {severity: index for index, severity in enumerate(SEVERITIES)}
_RULE_ORDER = {rule: index for index, rule in enumerate(RULES)}

_NAME = r'(?:"(?:[^"]|"")+"|[\w$]+)'
_IDENT = rf"{_NAME}(?:\s*\.\s*{_NAME})*"
_FLAGS = re.IGNORECASE | re.DOTALL

_CREATE_INDEX = re.compile(
    rf"CREATE\s+(UNIQUE\s+)?INDEX\s+(?:CONCURRENTLY\s+)?(?:IF\s+NOT\s+EXISTS\s+)?"
    rf"(?:(?!ON\b)({_IDENT})\s+)?ON\s+(?:ONLY\s+)?({_IDENT})\s*(?:USING\s+(\w+)\s*)?(\(.*)",
    _FLAGS,
)
_CREATE_TABLE = re.compile(
    rf"CREATE\s+(?:(?:GLOBAL|LOCAL)\s+)?(?:(?:TEMP|TEMPORARY|UNLOGGED)\s+)?TABLE\s+"
    rf"(?:IF\s+NOT\s+EXISTS\s+)?({_IDENT})\s*(\(.*)",
    _FLAGS,
)
_ALTER_TABLE = re.compile(rf"ALTER\s+TABLE\s+(?:IF\s+EXISTS\s+)?(?:ONLY\s+)?({_IDENT})\s+(.*)", _FLAGS)
_CONSTRAINT = re.compile(
    rf"(?:CONSTRAINT\s+({_IDENT})\s+)?(PRIMARY\s+KEY|UNIQUE)(?:\s+NULLS(?:\s+NOT)?\s+DISTINCT)?\s*(\(.*)", _FLAGS
)
_OTHER_ELEMENT = re.compile(r"(?:CONSTRAINT|FOREIGN\s+KEY|CHECK|EXCLUDE|LIKE|INHERITS|PRIMARY\s+KEY)\b", _FLAGS)
_COLUMN = re.compile(rf"({_NAME})\s+(.*)", _FLAGS)
_ADD_COLUMN = re.compile(rf"ADD\s+(?:COLUMN\s+)?(?:IF\s+NOT\s+EXISTS\s+)?({_NAME})\s+(.*)", _FLAGS)
_ADD_CONSTRAINT = re.compile(r"ADD\s+((?:CONSTRAINT|PRIMARY\s+KEY|UNIQUE)\b.*)", _FLAGS)
_ALTER_TYPE = re.compile(rf"ALTER\s+(?:COLUMN\s+)?({_NAME})\s+(?:SET\s+DATA\s+)?TYPE\s+(.*)", _FLAGS)
_TYPE_END = re.compile(
    r"\b(?:CONSTRAINT|NOT|NULL|DEFAULT|PRIMARY|UNIQUE|REFERENCES|CHECK|COLLATE|GENERATED|STORAGE|COMPRESSION|USING)\b",
    _FLAGS,
)
_INCLUDE = re.compile(r"\s*(?:INCLUDE)\s*(\(.*)", _FLAGS)
_INLINE_KEY = re.compile(r"\b(PRIMARY\s+KEY|UNIQUE)\b", _FLAGS)

_FIXED_WIDTHS = {
    "bool": 1,
    "boolean": 1,
    "smallint": 2,
    "int2": 2,
    "smallserial": 2,
    "int": 4,
    "integer": 4,
    "int4": 4,
    "serial": 4,
    "serial4": 4,
    "oid": 4,
    "date": 4,
    "real": 4,
    "float4": 4,
    "bigint": 8,
    "int8": 8,
    "bigserial": 8,
    "serial8": 8,
    "double precision": 8,
    "float8": 8,
    "float": 8,
    "money": 8,
    "time": 8,
    "time without time zone": 8,
    "timestamp": 8,
    "timestamptz": 8,
    "timestamp without time zone": 8,
    "timestamp with time zone": 8,
    "timetz": 12,
    "time with time zone": 12,
    "interval": 16,
    "uuid": 16,
    "macaddr": 6,
    "macaddr8": 8,
    "inet": 19,
    "cidr": 19,
}
_CHAR_TYPES = ("char", "character", "bpchar", "varchar", "character varying")
_UNSIZED_ONE = ("char", "character")
_BIT_TYPES = ("bit", "varbit", "bit varying")
_UNBOUNDED_TYPES = ("text", "bytea", "json", "jsonb", "xml", "tsvector", "citext", "varchar", "character varying",
                    "bpchar", "varbit", "bit varying", "numeric", "decimal")


@dataclass(frozen=True)
class IndexColumn:
    """One indexed column: ``width`` is ``None`` when unbounded or unknown."""

    name: str
    type: str | None
    width: int | None
    unbounded: bool = False


@dataclass(frozen=True)
class IndexProfile:
    """One index with its Graded overhead class.

    ``key_bytes`` and ``include_bytes`` total the known widths only.
    ``line`` is the 1-based line the declaring statement starts on.
    """

    name: str
    table: str
    line: int
    method: str
    unique: bool
    key_columns: tuple[IndexColumn, ...]
    include_columns: tuple[IndexColumn, ...]
    key_bytes: int
    include_bytes: int
    overhead_class: str

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class IndexBloatFinding:
    """One problem with an index; ``column`` is ``None`` for whole-index rules."""

    index: str
    table: str
    line: int
    column: str | None
    rule: str
    severity: str
    message: str

    def to_dict(self) -> dict:
        return asdict(self)


def _group(text: str) -> tuple[str, str]:
    """Split ``text`` starting with ``(`` into the group's contents and the rest."""
    depth = 0
    i = 0
    while i < len(text):
        char = text[i]
        if char == '"':
            i = _quoted_end(text, i, char)
            continue
        if char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
            if depth == 0:
                return text[1:i], text[i + 1 :]
        i += 1
    return text[1:], ""


def _table_name(raw: str) -> str:
    return _ident(raw).removeprefix("public.")


def _column_type(definition: str) -> str:
    """Return the normalised type at the start of a column definition."""
    end = _TYPE_END.search(definition)
    text = definition[: end.start()] if end else definition
    text = " ".join(text.replace('"', "").lower().split()).removeprefix("pg_catalog.")
    return re.sub(r"\s*([(),\[\]])\s*", r"\1", text)


def _width(type_name: str) -> tuple[int | None, bool]:
    """Return ``(estimated_bytes, unbounded)`` for a normalised type."""
    if "[" in type_name or type_name.endswith(" array"):
        return None, True
    args = re.search(r"\(([^)]*)\)", type_name)
    base = " ".join(re.sub(r"\([^)]*\)", " ", type_name).split())
    size = args.group(1).split(",")[0] if args else ""
    length = int(size) if size.isdecimal() else None
    if length is None and base in _UNSIZED_ONE:
        length = 1
    if length is None and base == "bit":
        length = 1
    if length is not None:
        if base in _CHAR_TYPES:
            return length + (1 if length < 127 else 4), False
        if base in _BIT_TYPES:
            return (length + 7) // 8 + 5, False
        if base in ("numeric", "decimal"):
            return length // 2 + 8, False
    if base in _FIXED_WIDTHS:
        return _FIXED_WIDTHS[base], False
    return None, base in _UNBOUNDED_TYPES


class _Schema:
    """Column types and index declarations gathered from the DDL."""

    def __init__(self) -> None:
        self.types: dict[tuple[str, str], str] = {}
        self.indexes: list[tuple] = []

    def add_column(self, line: int, table: str, column: str, definition: str) -> None:
        self.types[table, column] = _column_type(definition)
        for match in _INLINE_KEY.finditer(definition):
            suffix = "pkey" if match.group(1).upper().startswith("PRIMARY") else f"{column}_key"
            self.indexes.append((f"{table}_{suffix}", table, line, "btree", True, [column], []))

    def add_constraint(self, line: int, table: str, text: str) -> bool:
        match = _CONSTRAINT.match(text)
        if not match:
            return False
        keys, rest = _group(match.group(3))
        included = _INCLUDE.match(rest)
        key_items = _split_top_level(keys)
        include_items = _split_top_level(_group(included.group(1))[0]) if included else []
        if match.group(1):
            name = _ident(match.group(1))
        elif match.group(2).upper().startswith("PRIMARY"):
            name = f"{table}_pkey"
        else:
            name = "_".join([table, *map(_ident, key_items), "key"])
        self.indexes.append((name, table, line, "btree", True, key_items, [_ident(c) for c in include_items]))
        return True

    def read(self, line: int, statement: str) -> None:
        if match := _CREATE_INDEX.match(statement):
            keys, rest = _group(match.group(5))
            included = _INCLUDE.match(rest)
            table = _table_name(match.group(3))
            key_items = _split_top_level(keys)
            include_items = _split_top_level(_group(included.group(1))[0]) if included else []
            name = _ident(match.group(2)) if match.group(2) else f"<unnamed on {table} line {line}>"
            method = (match.group(4) or "btree").lower()
            self.indexes.append(
                (name, table, line, method, bool(match.group(1)), key_items, [_ident(c) for c in include_items])
            )
        elif match := _CREATE_TABLE.match(statement):
            table = _table_name(match.group(1))
            for element in _split_top_level(_group(match.group(2))[0]):
                if self.add_constraint(line, table, element) or _OTHER_ELEMENT.match(element):
                    continue
                if column := _COLUMN.match(element):
                    self.add_column(line, table, _ident(column.group(1)), column.group(2))
        elif match := _ALTER_TABLE.match(statement):
            table = _table_name(match.group(1))
            for action in _split_top_level(match.group(2)):
                if added := _ADD_CONSTRAINT.match(action):
                    self.add_constraint(line, table, added.group(1))
                elif added := _ADD_COLUMN.match(action):
                    self.add_column(line, table, _ident(added.group(1)), added.group(2))
                elif altered := _ALTER_TYPE.match(action):
                    self.types[table, _ident(altered.group(1))] = _column_type(altered.group(2))

    def column(self, table: str, name: str) -> IndexColumn:
        type_name = self.types.get((table, name))
        width, unbounded = _width(type_name) if type_name else (None, False)
        return IndexColumn(name, type_name, width, unbounded)

    def key_column(self, table: str, item: str) -> IndexColumn:
        """Resolve a key item; anything but a plain column is an unsized expression."""
        match = re.match(rf"({_NAME})(?!\s*\()(?:\s|$)", item)
        if not match:
            return IndexColumn(item, None, None)
        return self.column(table, _ident(match.group(1)))


def _check_limits(max_column_bytes: object, max_include_bytes: object, light_include_bytes: object) -> None:
    limits = {
        "max_column_bytes": max_column_bytes,
        "max_include_bytes": max_include_bytes,
        "light_include_bytes": light_include_bytes,
    }
    for name, value in limits.items():
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"{name} must be a non-negative integer")
    if light_include_bytes > max_include_bytes:
        raise ValueError("light_include_bytes must not exceed max_include_bytes")


def classifyIndexBloat(
    sql_text: str,
    *,
    max_column_bytes: int = 64,
    max_include_bytes: int = 128,
    light_include_bytes: int = 32,
) -> dict:
    """Classify every index declared in ``sql_text``.

    Returns a dict with ``indexes`` (:class:`IndexProfile` records ordered by
    line, table and name), ``findings`` (:class:`IndexBloatFinding` records
    ordered by ``SEVERITIES``, line, index, ``RULES`` and column) and
    ``summary`` with ``indexes``, a count per class in ``CLASSES``,
    ``findings``, a count per severity and ``ok`` (true when there is no
    warning).

    Raises:
        TypeError: When ``sql_text`` is not a string.
        ValueError: When a limit is not a non-negative integer, or
            ``light_include_bytes`` exceeds ``max_include_bytes``.
    """
    if not isinstance(sql_text, str):
        raise TypeError("sql_text must be a string")
    _check_limits(max_column_bytes, max_include_bytes, light_include_bytes)
    schema = _Schema()
    for line, statement in _split_statements(sql_text):
        schema.read(line, statement)

    profiles: list[IndexProfile] = []
    findings: list[IndexBloatFinding] = []
    for name, table, line, method, unique, key_items, include_names in schema.indexes:
        keys = tuple(schema.key_column(table, item) for item in key_items)
        included = tuple(schema.column(table, column) for column in include_names)
        key_bytes = sum(column.width or 0 for column in keys)
        include_bytes = sum(column.width or 0 for column in included)

        def report(column: str | None, rule: str, severity: str, message: str) -> None:
            findings.append(IndexBloatFinding(name, table, line, column, rule, severity, message))

        oversized = unknown = False
        for column in included:
            label = f"index {name} on {table}: INCLUDE column {column.name}"
            if column.unbounded:
                oversized = True
                report(column.name, "oversized_include_column", WARNING, f"{label} ({column.type}) is unbounded")
            elif column.width is None:
                unknown = True
                report(column.name, "unknown_include_width", INFO, f"{label} has unknown width")
            elif column.width > max_column_bytes:
                oversized = True
                report(
                    column.name,
                    "oversized_include_column",
                    WARNING,
                    f"{label} ({column.type}) is about {column.width} bytes, over {max_column_bytes}",
                )
        if include_bytes > max_include_bytes:
            report(
                None,
                "include_bytes_exceeded",
                WARNING,
                f"index {name} on {table}: INCLUDE columns total about {include_bytes} bytes,"
                f" over {max_include_bytes}",
            )

        if not included:
            overhead = "none"
        elif oversized or include_bytes > max_include_bytes:
            overhead = "heavy"
        elif unknown:
            overhead = "unknown"
        elif include_bytes > light_include_bytes:
            overhead = "moderate"
        else:
            overhead = "light"
        profiles.append(
            IndexProfile(name, table, line, method, unique, keys, included, key_bytes, include_bytes, overhead)
        )

    profiles.sort(key=lambda p: (p.line, p.table, p.name))
    findings.sort(
        key=lambda f: (_SEVERITY_ORDER[f.severity], f.line, f.index, _RULE_ORDER[f.rule], f.column or "")
    )
    summary: dict[str, object] = {"indexes": len(profiles)}
    summary.update({cls: sum(p.overhead_class == cls for p in profiles) for cls in CLASSES})
    summary["findings"] = len(findings)
    summary.update({severity: sum(f.severity == severity for f in findings) for severity in SEVERITIES})
    summary["ok"] = summary[WARNING] == 0
    return {"indexes": profiles, "findings": findings, "summary": summary}


def renderIndexBloatReport(result: dict) -> str:
    """Render a :func:`classifyIndexBloat` result as plain text."""
    summary = result["summary"]
    lines = [f"Graded index overhead report: {summary['indexes']} index(es), {summary['findings']} finding(s)"]
    lines += [
        f"  [{p.overhead_class}] {p.name} on {p.table} (line {p.line}):"
        f" key ~{p.key_bytes} B, include ~{p.include_bytes} B"
        for p in result["indexes"]
    ]
    lines += [f"  {f.severity.upper()} {f.rule}: {f.message}" for f in result["findings"]]
    lines.append("The Ormas team")
    return "\n".join(lines) + "\n"
