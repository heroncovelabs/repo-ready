"""Structured DDL parser and normalized schema model.

``parse_schema`` reads a subset of SQL DDL (``CREATE TABLE`` statements with
column definitions, inline and table-level ``PRIMARY KEY``, ``UNIQUE``,
``FOREIGN KEY ... REFERENCES`` constraints, and ``CREATE [UNIQUE] INDEX``
statements) and returns a normalized :class:`Schema`.  Identifiers are
lower-cased and unquoted, types are upper-cased with whitespace collapsed,
and every collection is sorted so identical input always yields an identical
model.

Malformed DDL raises :class:`SchemaParseError`.  Duplicate table, column or
index names and foreign keys that point at unknown tables or columns raise
:class:`SchemaValidationError`.  Only the standard library is used.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

__all__ = [
    "Column",
    "ForeignKey",
    "Index",
    "Schema",
    "SchemaParseError",
    "SchemaValidationError",
    "Table",
    "parse_schema",
    "validate_schema",
]


class SchemaParseError(ValueError):
    """Raised when DDL text cannot be parsed."""


class SchemaValidationError(ValueError):
    """Raised when a parsed schema is structurally invalid."""


@dataclass(frozen=True)
class Column:
    """A normalized column definition."""

    name: str
    type: str
    nullable: bool = True
    default: str | None = None


@dataclass(frozen=True)
class ForeignKey:
    """A foreign-key constraint on ``columns`` referencing ``ref_table``."""

    name: str
    columns: tuple[str, ...]
    ref_table: str
    ref_columns: tuple[str, ...]


@dataclass(frozen=True)
class Index:
    """A named index (``unique`` marks UNIQUE constraints and indexes)."""

    name: str
    table: str
    columns: tuple[str, ...]
    unique: bool = False


@dataclass(frozen=True)
class Table:
    """A normalized table with columns, primary key, unique keys and foreign keys."""

    name: str
    columns: tuple[Column, ...]
    primary_key: tuple[str, ...] = ()
    unique_keys: tuple[tuple[str, ...], ...] = ()
    foreign_keys: tuple[ForeignKey, ...] = ()

    def column(self, name: str) -> Column | None:
        """Return the column named ``name`` or ``None``."""
        return next((col for col in self.columns if col.name == name), None)


@dataclass(frozen=True)
class Schema:
    """A normalized schema: tables and standalone indexes, sorted by name."""

    tables: tuple[Table, ...] = ()
    indexes: tuple[Index, ...] = ()

    def table(self, name: str) -> Table | None:
        """Return the table named ``name`` or ``None``."""
        return next((tbl for tbl in self.tables if tbl.name == name), None)


_IDENT = r'(?:"[^"]+"|`[^`]+`|\[[^\]]+\]|[A-Za-z_][A-Za-z0-9_$]*)'
_CREATE_TABLE_RE = re.compile(
    rf"^CREATE\s+TABLE\s+(?:IF\s+NOT\s+EXISTS\s+)?({_IDENT})\s*\((.*)\)$",
    re.IGNORECASE | re.DOTALL,
)
_CREATE_INDEX_RE = re.compile(
    rf"^CREATE\s+(UNIQUE\s+)?INDEX\s+(?:IF\s+NOT\s+EXISTS\s+)?({_IDENT})\s+ON\s+({_IDENT})\s*\((.*)\)$",
    re.IGNORECASE | re.DOTALL,
)
_REFERENCES_RE = re.compile(
    rf"REFERENCES\s+({_IDENT})\s*(?:\(([^)]*)\))?",
    re.IGNORECASE,
)
_TABLE_CONSTRAINT_RE = re.compile(r"^(CONSTRAINT\s+\S+\s+)?(PRIMARY\s+KEY|UNIQUE|FOREIGN\s+KEY|CHECK)\b", re.IGNORECASE)
_COLUMN_TYPE_STOP = re.compile(
    r"\s+(NOT\s+NULL|NULL|DEFAULT|PRIMARY\s+KEY|UNIQUE|REFERENCES|CHECK|CONSTRAINT|COLLATE)\b",
    re.IGNORECASE,
)


def _ident(raw: str) -> str:
    """Strip quoting from an identifier and lower-case it."""
    raw = raw.strip()
    if len(raw) >= 2 and raw[0] == raw[-1] and raw[0] in '"`':
        raw = raw[1:-1]
    elif len(raw) >= 2 and raw[0] == "[" and raw[-1] == "]":
        raw = raw[1:-1]
    return raw.lower()


def _ident_list(text: str) -> tuple[str, ...]:
    parts = [part.strip() for part in text.split(",")]
    if not parts or any(not part for part in parts):
        raise SchemaParseError(f"empty identifier in list: {text!r}")
    return tuple(_ident(part) for part in parts)


def _split_top_level(body: str) -> list[str]:
    """Split ``body`` on commas that are outside parentheses and quotes."""
    items: list[str] = []
    depth = 0
    quote: str | None = None
    current: list[str] = []
    for ch in body:
        if quote:
            current.append(ch)
            if ch == quote:
                quote = None
            continue
        if ch in "'\"`":
            quote = ch
        elif ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth < 0:
                raise SchemaParseError("unbalanced parentheses in table body")
        elif ch == "," and depth == 0:
            items.append("".join(current).strip())
            current = []
            continue
        current.append(ch)
    if depth != 0 or quote is not None:
        raise SchemaParseError("unbalanced parentheses or quotes in table body")
    last = "".join(current).strip()
    if last:
        items.append(last)
    elif items:
        raise SchemaParseError("empty table element")
    return items


def _normalize_type(raw: str) -> str:
    return re.sub(r"\s+", " ", raw.strip()).upper()


def _parse_column(item: str) -> tuple[Column, tuple[str, ...] | None, ForeignKey | None]:
    """Parse one column definition; return the column plus any inline key info."""
    match = re.match(rf"^({_IDENT})\s*(.*)$", item, re.DOTALL)
    if not match:
        raise SchemaParseError(f"invalid column definition: {item!r}")
    name = _ident(match.group(1))
    rest = match.group(2).strip()
    stop = _COLUMN_TYPE_STOP.search(" " + rest)
    type_text = rest[: max(stop.start() - 1, 0)] if stop else rest
    if not type_text.strip():
        raise SchemaParseError(f"column {name!r} has no type")
    upper = rest.upper()
    nullable = not re.search(r"\bNOT\s+NULL\b", upper) and not re.search(r"\bPRIMARY\s+KEY\b", upper)
    default_match = re.search(r"\bDEFAULT\s+(.+?)(?=\s+(?:NOT\s+NULL|NULL|PRIMARY\s+KEY|UNIQUE|REFERENCES|CHECK|CONSTRAINT)\b|$)", rest, re.IGNORECASE)
    default = default_match.group(1).strip() if default_match else None
    column = Column(name=name, type=_normalize_type(type_text), nullable=nullable, default=default)
    primary = (name,) if re.search(r"\bPRIMARY\s+KEY\b", upper) else None
    fk = None
    ref = _REFERENCES_RE.search(rest)
    if ref:
        ref_cols = (_ident(ref.group(2).split(",")[0]),) if ref.group(2) else ("id",)
        fk = ForeignKey(
            name=f"{name}_fkey",
            columns=(name,),
            ref_table=_ident(ref.group(1)),
            ref_columns=ref_cols,
        )
    return column, primary, fk


def _split_statements(text: str) -> list[str]:
    """Split DDL on semicolons outside quotes, parentheses and ``--`` comments."""
    lines = []
    for line in text.splitlines():
        code = line
        in_quote: str | None = None
        for idx, ch in enumerate(line):
            if in_quote:
                if ch == in_quote:
                    in_quote = None
            elif ch in "'\"`":
                in_quote = ch
            elif line.startswith("--", idx):
                code = line[:idx]
                break
        lines.append(code)
    statements: list[str] = []
    current: list[str] = []
    depth = 0
    quote: str | None = None
    for ch in "\n".join(lines):
        if quote:
            current.append(ch)
            if ch == quote:
                quote = None
            continue
        if ch in "'\"`":
            quote = ch
        elif ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        elif ch == ";" and depth == 0:
            statements.append("".join(current).strip())
            current = []
            continue
        current.append(ch)
    tail = "".join(current).strip()
    if tail:
        statements.append(tail)
    return [stmt for stmt in statements if stmt]


def _parse_table(name: str, body: str) -> Table:
    columns: list[Column] = []
    primary: tuple[str, ...] = ()
    uniques: list[tuple[str, ...]] = []
    foreign: list[ForeignKey] = []
    for item in _split_top_level(body):
        if not item:
            raise SchemaParseError(f"empty table element in {name!r}")
        constraint = _TABLE_CONSTRAINT_RE.match(item)
        if constraint:
            kind = re.sub(r"\s+", " ", constraint.group(2)).upper()
            rest = item[constraint.end():]
            if kind == "CHECK":
                continue
            paren = re.match(r"^\s*\(([^)]*)\)\s*(.*)$", rest, re.DOTALL)
            if not paren:
                raise SchemaParseError(f"malformed {kind} constraint in {name!r}: {item!r}")
            cols = _ident_list(paren.group(1))
            tail = paren.group(2)
            if kind == "PRIMARY KEY":
                primary = cols
            elif kind == "UNIQUE":
                uniques.append(cols)
            else:
                ref = _REFERENCES_RE.search(tail)
                if not ref or not ref.group(2):
                    raise SchemaParseError(f"FOREIGN KEY in {name!r} needs REFERENCES table(columns)")
                foreign.append(
                    ForeignKey(
                        name=f"{name}_{'_'.join(cols)}_fkey",
                        columns=cols,
                        ref_table=_ident(ref.group(1)),
                        ref_columns=_ident_list(ref.group(2)),
                    )
                )
            continue
        column, inline_pk, inline_fk = _parse_column(item)
        columns.append(column)
        if inline_pk:
            primary = inline_pk
        if re.search(r"\bUNIQUE\b", item, re.IGNORECASE) and not re.search(r"\bPRIMARY\s+KEY\b", item, re.IGNORECASE):
            uniques.append((column.name,))
        if inline_fk:
            foreign.append(inline_fk)
    if not columns:
        raise SchemaParseError(f"table {name!r} has no columns")
    return Table(
        name=name,
        columns=tuple(columns),
        primary_key=primary,
        unique_keys=tuple(sorted(set(uniques))),
        foreign_keys=tuple(sorted(foreign, key=lambda fk: fk.name)),
    )


def parse_schema(text: str) -> Schema:
    """Parse DDL ``text`` into a validated, normalized :class:`Schema`.

    Raises :class:`SchemaParseError` for unsupported or malformed statements
    and :class:`SchemaValidationError` for duplicate names or dangling keys.
    Empty input yields an empty schema.
    """
    if not isinstance(text, str):
        raise SchemaParseError("DDL must be a string")
    tables: list[Table] = []
    indexes: list[Index] = []
    for stmt in _split_statements(text):
        table_match = _CREATE_TABLE_RE.match(stmt)
        if table_match:
            tables.append(_parse_table(_ident(table_match.group(1)), table_match.group(2)))
            continue
        index_match = _CREATE_INDEX_RE.match(stmt)
        if index_match:
            cols = _ident_list(index_match.group(4))
            indexes.append(
                Index(
                    name=_ident(index_match.group(2)),
                    table=_ident(index_match.group(3)),
                    columns=cols,
                    unique=bool(index_match.group(1)),
                )
            )
            continue
        raise SchemaParseError(f"unsupported or malformed statement: {stmt[:60]!r}")
    schema = Schema(
        tables=tuple(sorted(tables, key=lambda tbl: tbl.name)),
        indexes=tuple(sorted(indexes, key=lambda idx: idx.name)),
    )
    validate_schema(schema)
    return schema


def validate_schema(schema: Schema) -> None:
    """Fail closed on duplicate names and dangling key references.

    Raises :class:`SchemaValidationError` naming the first problem found.
    """
    seen_tables: set[str] = set()
    for table in schema.tables:
        if table.name in seen_tables:
            raise SchemaValidationError(f"duplicate table name: {table.name!r}")
        seen_tables.add(table.name)
        seen_cols: set[str] = set()
        for col in table.columns:
            if col.name in seen_cols:
                raise SchemaValidationError(f"duplicate column {col.name!r} in table {table.name!r}")
            seen_cols.add(col.name)
        for key_cols in [table.primary_key, *table.unique_keys] + [fk.columns for fk in table.foreign_keys]:
            for col_name in key_cols:
                if col_name not in seen_cols:
                    raise SchemaValidationError(
                        f"key references unknown column {col_name!r} in table {table.name!r}"
                    )
    tables_by_name = {tbl.name: tbl for tbl in schema.tables}
    for table in schema.tables:
        for fk in table.foreign_keys:
            target = tables_by_name.get(fk.ref_table)
            if target is None:
                raise SchemaValidationError(
                    f"foreign key {fk.name!r} references unknown table {fk.ref_table!r}"
                )
            if len(fk.columns) != len(fk.ref_columns):
                raise SchemaValidationError(f"foreign key {fk.name!r} has mismatched column counts")
            for ref_col in fk.ref_columns:
                if target.column(ref_col) is None:
                    raise SchemaValidationError(
                        f"foreign key {fk.name!r} references unknown column {ref_col!r} "
                        f"in table {fk.ref_table!r}"
                    )
    seen_indexes: set[str] = set()
    for index in schema.indexes:
        if index.name in seen_indexes:
            raise SchemaValidationError(f"duplicate index name: {index.name!r}")
        seen_indexes.add(index.name)
        table = tables_by_name.get(index.table)
        if table is None:
            raise SchemaValidationError(f"index {index.name!r} references unknown table {index.table!r}")
        for col_name in index.columns:
            if table.column(col_name) is None:
                raise SchemaValidationError(
                    f"index {index.name!r} references unknown column {col_name!r}"
                )
