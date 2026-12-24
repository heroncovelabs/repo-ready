"""Structured DDL parser and normalized schema model (stdlib only).

``parse_schema(ddl)`` reads a subset of SQL DDL made of ``CREATE TABLE``
and ``CREATE [UNIQUE] INDEX`` statements and returns a :class:`Schema`.
Names are lower-cased and unquoted; column types are upper-cased with
whitespace collapsed.  Output ordering is deterministic (tables, columns,
indexes and constraints keep their sorted order).

Supported column clauses: ``NOT NULL``, ``NULL``, ``PRIMARY KEY``,
``UNIQUE``, ``DEFAULT <literal>`` and ``REFERENCES table (column)``.
Table-level clauses: ``PRIMARY KEY (cols)``, ``UNIQUE (cols)``,
``FOREIGN KEY (cols) REFERENCES table (cols)``, ``CONSTRAINT name ...``.

Malformed DDL raises :class:`SchemaParseError`.  Schema-level problems
(duplicate names, dangling foreign keys) raise :class:`SchemaValidationError`
via :func:`validate_schema`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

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
    """Raised when a parsed schema is inconsistent (fail closed)."""

    def __init__(self, problems: list[str]) -> None:
        self.problems = tuple(problems)
        super().__init__("; ".join(problems))


@dataclass(frozen=True)
class Column:
    name: str
    type: str
    nullable: bool = True
    default: str | None = None
    primary_key: bool = False
    unique: bool = False


@dataclass(frozen=True)
class ForeignKey:
    columns: tuple[str, ...]
    ref_table: str
    ref_columns: tuple[str, ...]


@dataclass(frozen=True)
class Index:
    name: str
    table: str
    columns: tuple[str, ...]
    unique: bool = False


@dataclass(frozen=True)
class Table:
    name: str
    columns: tuple[Column, ...]
    primary_key: tuple[str, ...] = ()
    unique_constraints: tuple[tuple[str, ...], ...] = ()
    foreign_keys: tuple[ForeignKey, ...] = ()

    def column(self, name: str) -> Column | None:
        for col in self.columns:
            if col.name == name:
                return col
        return None


@dataclass(frozen=True)
class Schema:
    tables: tuple[Table, ...] = ()
    indexes: tuple[Index, ...] = ()

    def table(self, name: str) -> Table | None:
        for tbl in self.tables:
            if tbl.name == name:
                return tbl
        return None


_IDENT = r'(?:"[^"]+"|`[^`]+`|\[[^\]]+\]|[A-Za-z_][A-Za-z0-9_]*)'
_CREATE_TABLE_RE = re.compile(
    rf"^CREATE\s+TABLE\s+(?:IF\s+NOT\s+EXISTS\s+)?({_IDENT})\s*\((.*)\)$",
    re.IGNORECASE | re.DOTALL,
)
_CREATE_INDEX_RE = re.compile(
    rf"^CREATE\s+(UNIQUE\s+)?INDEX\s+(?:IF\s+NOT\s+EXISTS\s+)?({_IDENT})\s+ON\s+({_IDENT})\s*\((.*)\)$",
    re.IGNORECASE | re.DOTALL,
)
_REFERENCES_RE = re.compile(
    rf"^REFERENCES\s+({_IDENT})\s*(?:\((.*)\))?$",
    re.IGNORECASE | re.DOTALL,
)
_FK_RE = re.compile(
    rf"^FOREIGN\s+KEY\s*\((.*?)\)\s*REFERENCES\s+({_IDENT})\s*(?:\((.*)\))?$",
    re.IGNORECASE | re.DOTALL,
)
_TYPE_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*(?:\s*\([^()]*\))?(?:\s+[A-Za-z_][A-Za-z0-9_]*(?:\s*\([^()]*\))?)*$")
_TABLE_CONSTRAINT_WORDS = ("PRIMARY", "UNIQUE", "FOREIGN", "CONSTRAINT", "CHECK")


def _unquote(ident: str) -> str:
    ident = ident.strip()
    if len(ident) >= 2 and (
        (ident[0] == '"' and ident[-1] == '"')
        or (ident[0] == "`" and ident[-1] == "`")
        or (ident[0] == "[" and ident[-1] == "]")
    ):
        ident = ident[1:-1]
    return ident.strip().lower()


def _split_top(text: str) -> list[str]:
    """Split ``text`` on commas that are outside parentheses and quotes."""
    parts: list[str] = []
    depth = 0
    quote: str | None = None
    current: list[str] = []
    for ch in text:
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
                raise SchemaParseError("unbalanced parentheses")
        elif ch == "," and depth == 0:
            parts.append("".join(current).strip())
            current = []
            continue
        current.append(ch)
    if depth != 0 or quote is not None:
        raise SchemaParseError("unbalanced parentheses or quotes")
    last = "".join(current).strip()
    if last:
        parts.append(last)
    elif parts:
        raise SchemaParseError("empty definition in list")
    return parts


def _ident_list(text: str) -> tuple[str, ...]:
    names = tuple(_unquote(p) for p in _split_top(text))
    if not names or any(not n for n in names):
        raise SchemaParseError(f"invalid column list: {text!r}")
    return names


def _norm_type(text: str) -> str:
    return " ".join(text.split()).upper()


def _split_statements(ddl: str) -> list[str]:
    statements: list[str] = []
    for raw in _split_top_semicolons(ddl):
        stmt = raw.strip()
        if stmt:
            statements.append(stmt)
    return statements


def _split_top_semicolons(ddl: str) -> list[str]:
    parts: list[str] = []
    depth = 0
    quote: str | None = None
    current: list[str] = []
    for ch in ddl:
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
            parts.append("".join(current))
            current = []
            continue
        current.append(ch)
    if depth != 0 or quote is not None:
        raise SchemaParseError("unbalanced parentheses or quotes")
    parts.append("".join(current))
    return parts



_COLUMN_KEYWORDS = re.compile(
    r"\b(NOT|NULL|PRIMARY|UNIQUE|DEFAULT|REFERENCES|CHECK|COLLATE|CONSTRAINT)\b",
    re.IGNORECASE,
)


def _split_column_type(rest: str) -> tuple[str, str]:
    """Split ``rest`` into (type text, constraint text) at the first constraint keyword."""
    match = _COLUMN_KEYWORDS.search(rest)
    if match is None:
        return rest.strip(), ""
    return rest[: match.start()].strip(), rest[match.start() :].strip()


def _parse_column(definition: str) -> tuple[Column, ForeignKey | None]:
    head = re.match(rf"^({_IDENT})\s*(.*)$", definition, re.DOTALL)
    if head is None:
        raise SchemaParseError(f"invalid column definition: {definition!r}")
    name = _unquote(head.group(1))
    type_text, constraints = _split_column_type(head.group(2))
    if not type_text or not _TYPE_RE.match(type_text):
        raise SchemaParseError(f"missing or invalid type for column {name!r}")

    nullable = True
    primary_key = False
    unique = False
    default: str | None = None
    fk: ForeignKey | None = None

    rest = constraints
    while rest:
        if re.match(r"NOT\s+NULL\b", rest, re.IGNORECASE):
            nullable = False
            rest = rest[re.match(r"NOT\s+NULL\b", rest, re.IGNORECASE).end() :].strip()
        elif re.match(r"NULL\b", rest, re.IGNORECASE):
            nullable = True
            rest = rest[4:].strip()
        elif re.match(r"PRIMARY\s+KEY\b", rest, re.IGNORECASE):
            primary_key = True
            nullable = False
            rest = re.sub(r"^PRIMARY\s+KEY\b", "", rest, flags=re.IGNORECASE).strip()
        elif re.match(r"UNIQUE\b", rest, re.IGNORECASE):
            unique = True
            rest = rest[6:].strip()
        elif re.match(r"DEFAULT\b", rest, re.IGNORECASE):
            m = re.match(
                r"DEFAULT\s+('(?:[^']|'')*'|\([^()]*\)|\S+)\s*",
                rest,
                re.IGNORECASE,
            )
            if m is None:
                raise SchemaParseError(f"invalid DEFAULT for column {name!r}")
            default = m.group(1)
            rest = rest[m.end() :]
        elif re.match(r"REFERENCES\b", rest, re.IGNORECASE):
            m = _REFERENCES_RE.match(rest)
            if m is None:
                raise SchemaParseError(f"invalid REFERENCES for column {name!r}")
            ref_cols = _ident_list(m.group(2)) if m.group(2) else ()
            fk = ForeignKey((name,), _unquote(m.group(1)), ref_cols)
            rest = ""
        elif re.match(r"CONSTRAINT\b", rest, re.IGNORECASE):
            m = re.match(rf"CONSTRAINT\s+{_IDENT}\s*", rest, re.IGNORECASE)
            if m is None:
                raise SchemaParseError(f"invalid CONSTRAINT for column {name!r}")
            rest = rest[m.end() :]
        else:
            # CHECK / COLLATE and unknown tails are not modelled; they are
            # consumed without being interpreted.
            rest = ""

    column = Column(
        name=name,
        type=_norm_type(type_text),
        nullable=nullable,
        default=default,
        primary_key=primary_key,
        unique=unique,
    )
    return column, fk


def _parse_table(name_token: str, body: str) -> Table:
    name = _unquote(name_token)
    columns: list[Column] = []
    primary_key: tuple[str, ...] = ()
    uniques: list[tuple[str, ...]] = []
    fks: list[ForeignKey] = []

    for item in _split_top(body):
        if not item:
            raise SchemaParseError(f"empty definition in table {name!r}")
        first = item.split(None, 1)[0].upper()
        if first in _TABLE_CONSTRAINT_WORDS:
            text = item
            if re.match(r"CONSTRAINT\b", text, re.IGNORECASE):
                text = re.sub(rf"^CONSTRAINT\s+{_IDENT}\s*", "", text, flags=re.IGNORECASE)
            pk = re.match(r"^PRIMARY\s+KEY\s*\((.*)\)$", text, re.IGNORECASE | re.DOTALL)
            uq = re.match(r"^UNIQUE\s*\((.*)\)$", text, re.IGNORECASE | re.DOTALL)
            fk = _FK_RE.match(text)
            if pk:
                if primary_key:
                    raise SchemaParseError(f"multiple primary keys in table {name!r}")
                primary_key = _ident_list(pk.group(1))
            elif uq:
                uniques.append(_ident_list(uq.group(1)))
            elif fk:
                ref_cols = _ident_list(fk.group(3)) if fk.group(3) else ()
                fks.append(ForeignKey(_ident_list(fk.group(1)), _unquote(fk.group(2)), ref_cols))
            elif first == "CHECK" or re.match(r"^CHECK\b", text, re.IGNORECASE):
                continue
            else:
                raise SchemaParseError(f"unsupported constraint in table {name!r}: {item!r}")
        else:
            column, fk = _parse_column(item)
            columns.append(column)
            if column.primary_key:
                if primary_key:
                    raise SchemaParseError(f"multiple primary keys in table {name!r}")
                primary_key = (column.name,)
            if fk is not None:
                fks.append(fk)

    if not columns:
        raise SchemaParseError(f"table {name!r} has no columns")
    return Table(
        name=name,
        columns=tuple(columns),
        primary_key=primary_key,
        unique_constraints=tuple(uniques),
        foreign_keys=tuple(fks),
    )


def parse_schema(ddl: str) -> Schema:
    """Parse DDL text into a normalized :class:`Schema`.

    Raises :class:`SchemaParseError` for empty input, unknown statements or
    malformed clauses.  Duplicate names are not rejected here; call
    :func:`validate_schema` on the result.
    """
    if not isinstance(ddl, str):
        raise SchemaParseError("DDL must be a string")
    statements = _split_statements(ddl)
    if not statements:
        raise SchemaParseError("no DDL statements found")

    tables: list[Table] = []
    indexes: list[Index] = []
    for stmt in statements:
        table_match = _CREATE_TABLE_RE.match(stmt)
        if table_match:
            tables.append(_parse_table(table_match.group(1), table_match.group(2)))
            continue
        index_match = _CREATE_INDEX_RE.match(stmt)
        if index_match:
            indexes.append(
                Index(
                    name=_unquote(index_match.group(2)),
                    table=_unquote(index_match.group(3)),
                    columns=_ident_list(index_match.group(4)),
                    unique=bool(index_match.group(1)),
                )
            )
            continue
        raise SchemaParseError(f"unsupported statement: {stmt[:60]!r}")

    return Schema(
        tables=tuple(sorted(tables, key=lambda t: t.name)),
        indexes=tuple(sorted(indexes, key=lambda i: (i.table, i.name))),
    )


def validate_schema(schema: Schema) -> Schema:
    """Return ``schema`` unchanged if consistent, else raise :class:`SchemaValidationError`.

    Checks: duplicate table names, duplicate column names within a table,
    duplicate index names, indexes on unknown tables or columns, and foreign
    keys whose target table, columns, or column count are invalid.  A foreign
    key without explicit target columns refers to the target's primary key.
    """
    problems: list[str] = []
    seen_tables: set[str] = set()
    for table in schema.tables:
        if table.name in seen_tables:
            problems.append(f"duplicate table name: {table.name}")
        seen_tables.add(table.name)

    by_name = {t.name: t for t in schema.tables}
    for table in schema.tables:
        seen_cols: set[str] = set()
        for col in table.columns:
            if col.name in seen_cols:
                problems.append(f"duplicate column name: {table.name}.{col.name}")
            seen_cols.add(col.name)
        for fk in table.foreign_keys:
            target = by_name.get(fk.ref_table)
            if target is None:
                problems.append(f"foreign key in {table.name} references unknown table: {fk.ref_table}")
                continue
            ref_cols = fk.ref_columns or target.primary_key
            if not ref_cols:
                problems.append(
                    f"foreign key in {table.name} to {fk.ref_table} has no target columns and no primary key"
                )
                continue
            if len(ref_cols) != len(fk.columns):
                problems.append(f"foreign key in {table.name} has mismatched column counts")
                continue
            for ref in ref_cols:
                if target.column(ref) is None:
                    problems.append(f"foreign key in {table.name} references unknown column: {fk.ref_table}.{ref}")
            for col_name in fk.columns:
                if table.column(col_name) is None:
                    problems.append(f"foreign key uses unknown column: {table.name}.{col_name}")

    seen_index: set[str] = set()
    for index in schema.indexes:
        if index.name in seen_index:
            problems.append(f"duplicate index name: {index.name}")
        seen_index.add(index.name)
        table = by_name.get(index.table)
        if table is None:
            problems.append(f"index {index.name} on unknown table: {index.table}")
            continue
        for col_name in index.columns:
            if table.column(col_name) is None:
                problems.append(f"index {index.name} uses unknown column: {index.table}.{col_name}")

    if problems:
        raise SchemaValidationError(problems)
    return schema
