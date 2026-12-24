"""Parse PostgreSQL-flavoured DDL into a normalised, validated schema model.

Pure standard library.  :func:`parse_ddl` accepts the text of one or more DDL
statements and returns an immutable :class:`Schema` made of :class:`Table`,
:class:`Column`, :class:`Index` and :class:`Constraint` values.  The supported
statements are::

    CREATE TABLE [IF NOT EXISTS] name (column definitions and table constraints);
    CREATE [UNIQUE] INDEX [IF NOT EXISTS] name ON table (column, ...);

Normalisation rules, applied so that equal schemas compare equal:

- unquoted identifiers are lower-cased; double-quoted identifiers keep their
  exact spelling (quotes removed), so ``"Users"`` and ``users`` differ;
- column types are upper-cased with whitespace collapsed;
- ``--`` and ``/* ... */`` comments are removed before parsing;
- columns keep declaration order, tables and indexes keep statement order.

Validation (fail closed with :class:`SchemaValidationError`, whose ``code`` is
one of :data:`ERROR_CODES`):

``duplicate_table`` / ``duplicate_column`` / ``duplicate_index``
    A name is declared twice (table names and index names are global, column
    names are unique within their table).
``invalid_foreign_key``
    A foreign key references a table that does not exist, a column that the
    referenced table does not have, or has a different number of columns.
``invalid_index``
    An index names a table or column that does not exist.
``invalid_constraint``
    A primary key or unique constraint names a column that does not exist.
``syntax_error``
    A statement cannot be parsed.
``unsupported_statement``
    A statement other than ``CREATE TABLE`` or ``CREATE INDEX`` appears.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

__all__ = [
    "ERROR_CODES",
    "Column",
    "Constraint",
    "Index",
    "Schema",
    "SchemaValidationError",
    "Table",
    "parse_ddl",
]

#: Every error code a :class:`SchemaValidationError` can carry.
ERROR_CODES: tuple[str, ...] = (
    "duplicate_table",
    "duplicate_column",
    "duplicate_index",
    "invalid_foreign_key",
    "invalid_index",
    "invalid_constraint",
    "syntax_error",
    "unsupported_statement",
)

_IDENT = r'(?:"(?:[^"]|"")+"|[A-Za-z_][A-Za-z0-9_$]*)'
_COLUMN_STOP = re.compile(
    r"\b(NOT\s+NULL|NULL|DEFAULT|PRIMARY\s+KEY|UNIQUE|REFERENCES|CHECK|CONSTRAINT)\b",
    re.IGNORECASE,
)
_DEFAULT = re.compile(
    r"\bDEFAULT\s+(.+?)(?=\s+(?:NOT\s+NULL|NULL|PRIMARY\s+KEY|UNIQUE|REFERENCES|CHECK|CONSTRAINT)\b|$)",
    re.IGNORECASE | re.DOTALL,
)
_CREATE_TABLE = re.compile(
    rf"^CREATE\s+TABLE\s+(?:IF\s+NOT\s+EXISTS\s+)?({_IDENT})\s*\((.*)\)$",
    re.IGNORECASE | re.DOTALL,
)
_CREATE_INDEX = re.compile(
    rf"^CREATE\s+(UNIQUE\s+)?INDEX\s+(?:IF\s+NOT\s+EXISTS\s+)?({_IDENT})\s+ON\s+({_IDENT})\s*\((.*)\)$",
    re.IGNORECASE | re.DOTALL,
)
_CONSTRAINT_HEAD = re.compile(
    rf"^(?:CONSTRAINT\s+({_IDENT})\s+)?(PRIMARY\s+KEY|UNIQUE|FOREIGN\s+KEY|CHECK)\b(.*)$",
    re.IGNORECASE | re.DOTALL,
)
_REFERENCES = re.compile(
    rf"REFERENCES\s+({_IDENT})\s*(?:\((.*?)\))?",
    re.IGNORECASE | re.DOTALL,
)
_FK_TABLE = re.compile(
    rf"FOREIGN\s+KEY\s*\((.*?)\)\s*REFERENCES\s+({_IDENT})\s*(?:\((.*?)\))?",
    re.IGNORECASE | re.DOTALL,
)


class SchemaValidationError(ValueError):
    """Raised for malformed DDL or an inconsistent schema.

    ``code`` is one of :data:`ERROR_CODES`; ``message`` is human readable.
    """

    def __init__(self, code: str, message: str) -> None:
        if code not in ERROR_CODES:
            raise ValueError(f"unknown schema error code: {code!r}")
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message


@dataclass(frozen=True)
class Column:
    """A column with its normalised type, nullability and optional default."""

    name: str
    type: str
    nullable: bool = True
    default: str | None = None


@dataclass(frozen=True)
class Constraint:
    """A primary key, unique or foreign key constraint.

    ``kind`` is ``"primary_key"``, ``"unique"`` or ``"foreign_key"``.  Only
    foreign keys set ``ref_table`` and ``ref_columns``.
    """

    kind: str
    columns: tuple[str, ...]
    name: str | None = None
    ref_table: str | None = None
    ref_columns: tuple[str, ...] = ()


@dataclass(frozen=True)
class Index:
    """A secondary index on one table."""

    name: str
    table: str
    columns: tuple[str, ...]
    unique: bool = False


@dataclass(frozen=True)
class Table:
    """A table with its columns and constraints in declaration order."""

    name: str
    columns: tuple[Column, ...]
    constraints: tuple[Constraint, ...] = ()

    def column(self, name: str) -> Column | None:
        """Return the column called ``name`` or ``None``."""
        for column in self.columns:
            if column.name == name:
                return column
        return None


@dataclass(frozen=True)
class Schema:
    """A validated set of tables and indexes."""

    tables: tuple[Table, ...] = ()
    indexes: tuple[Index, ...] = ()

    def table(self, name: str) -> Table | None:
        """Return the table called ``name`` or ``None``."""
        for table in self.tables:
            if table.name == name:
                return table
        return None

    def index(self, name: str) -> Index | None:
        """Return the index called ``name`` or ``None``."""
        for index in self.indexes:
            if index.name == name:
                return index
        return None


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


def _norm_ident(raw: str) -> str:
    raw = raw.strip()
    if len(raw) >= 2 and raw.startswith('"') and raw.endswith('"'):
        return raw[1:-1].replace('""', '"')
    return raw.lower()


def _split_top_level(body: str) -> list[str]:
    """Split ``body`` on commas that are not nested in parentheses or quotes."""
    parts: list[str] = []
    depth = 0
    quoted = False
    current: list[str] = []
    for char in body:
        if char == '"':
            quoted = not quoted
        elif not quoted and char == "(":
            depth += 1
        elif not quoted and char == ")":
            depth -= 1
            if depth < 0:
                raise SchemaValidationError("syntax_error", "unbalanced parentheses")
        elif not quoted and depth == 0 and char == ",":
            parts.append("".join(current).strip())
            current = []
            continue
        current.append(char)
    if depth != 0 or quoted:
        raise SchemaValidationError("syntax_error", "unbalanced parentheses or quotes")
    last = "".join(current).strip()
    if last:
        parts.append(last)
    return parts


def _ident_list(raw: str | None) -> tuple[str, ...]:
    if raw is None:
        return ()
    names = tuple(_norm_ident(part) for part in _split_top_level(raw))
    if not names or any(not name for name in names):
        raise SchemaValidationError("syntax_error", f"empty column list ({raw!r})")
    return names


def _strip_comments(text: str) -> str:
    text = re.sub(r"/\*.*?\*/", " ", text, flags=re.DOTALL)
    return re.sub(r"--[^\n]*", " ", text)


def _split_statements(text: str) -> list[str]:
    statements: list[str] = []
    current: list[str] = []
    quoted = False
    for char in text:
        if char == '"':
            quoted = not quoted
        if char == ";" and not quoted:
            statement = " ".join("".join(current).split())
            if statement:
                statements.append(statement)
            current = []
            continue
        current.append(char)
    statement = " ".join("".join(current).split())
    if statement:
        statements.append(statement)
    return statements


def _parse_column(definition: str) -> Column:
    match = re.match(rf"^({_IDENT})\s*(.*)$", definition, re.DOTALL)
    if not match:
        raise SchemaValidationError("syntax_error", f"cannot parse column definition {definition!r}")
    name = _norm_ident(match.group(1))
    rest = match.group(2)
    stop = _COLUMN_STOP.search(rest)
    type_text = rest[: stop.start()] if stop else rest
    type_text = " ".join(type_text.split()).upper()
    if not type_text:
        raise SchemaValidationError("syntax_error", f"column {name!r} has no type")
    nullable = not re.search(r"\bNOT\s+NULL\b|\bPRIMARY\s+KEY\b", rest, re.IGNORECASE)
    default_match = _DEFAULT.search(rest)
    default = " ".join(default_match.group(1).split()) if default_match else None
    return Column(name=name, type=type_text, nullable=nullable, default=default)


def _parse_constraint(definition: str) -> Constraint | None:
    """Return a table-level constraint, or ``None`` when ``definition`` is a column."""
    head = _CONSTRAINT_HEAD.match(definition)
    if not head:
        return None
    name = _norm_ident(head.group(1)) if head.group(1) else None
    keyword = " ".join(head.group(2).split()).upper()
    rest = head.group(3)
    if keyword == "CHECK":
        return Constraint(kind="check", columns=(), name=name)
    if keyword == "FOREIGN KEY":
        fk = _FK_TABLE.search(definition)
        if not fk:
            raise SchemaValidationError("syntax_error", f"cannot parse foreign key {definition!r}")
        columns = _ident_list(fk.group(1))
        ref_table = _norm_ident(fk.group(2))
        ref_columns = _ident_list(fk.group(3)) if fk.group(3) is not None else ()
        return Constraint(
            kind="foreign_key",
            columns=columns,
            name=name,
            ref_table=ref_table,
            ref_columns=ref_columns,
        )
    paren = re.match(r"^\s*\((.*)\)\s*$", rest, re.DOTALL)
    if not paren:
        raise SchemaValidationError("syntax_error", f"cannot parse constraint {definition!r}")
    kind = "primary_key" if keyword == "PRIMARY KEY" else "unique"
    return Constraint(kind=kind, columns=_ident_list(paren.group(1)), name=name)


def _parse_create_table(statement: str) -> Table:
    match = _CREATE_TABLE.match(statement)
    if not match:
        raise SchemaValidationError("syntax_error", f"cannot parse CREATE TABLE: {statement[:80]!r}")
    name = _norm_ident(match.group(1))
    items = _split_top_level(match.group(2))
    if not items:
        raise SchemaValidationError("syntax_error", f"table {name!r} declares no columns")
    columns: list[Column] = []
    constraints: list[Constraint] = []
    seen_columns: set[str] = set()
    for item in items:
        constraint = _parse_constraint(item)
        if constraint is not None:
            constraints.append(constraint)
            continue
        column = _parse_column(item)
        if column.name in seen_columns:
            raise SchemaValidationError("duplicate_column", f"column {column.name!r} repeated in table {name!r}")
        seen_columns.add(column.name)
        columns.append(column)
        inline = _REFERENCES.search(item)
        if inline:
            ref_columns = _ident_list(inline.group(2)) if inline.group(2) is not None else ()
            constraints.append(
                Constraint(
                    kind="foreign_key",
                    columns=(column.name,),
                    ref_table=_norm_ident(inline.group(1)),
                    ref_columns=ref_columns,
                )
            )
        if re.search(r"\bPRIMARY\s+KEY\b", item, re.IGNORECASE):
            constraints.append(Constraint(kind="primary_key", columns=(column.name,)))
        elif re.search(r"\bUNIQUE\b", item, re.IGNORECASE):
            constraints.append(Constraint(kind="unique", columns=(column.name,)))
    for constraint in constraints:
        if constraint.kind == "check":
            continue
        for column_name in constraint.columns:
            if column_name not in seen_columns:
                raise SchemaValidationError(
                    "invalid_constraint",
                    f"{constraint.kind} on table {name!r} names unknown column {column_name!r}",
                )
    return Table(name=name, columns=tuple(columns), constraints=tuple(constraints))


def _parse_create_index(statement: str) -> Index:
    match = _CREATE_INDEX.match(statement)
    if not match:
        raise SchemaValidationError("syntax_error", f"cannot parse CREATE INDEX: {statement[:80]!r}")
    return Index(
        name=_norm_ident(match.group(2)),
        table=_norm_ident(match.group(3)),
        columns=_ident_list(match.group(4)),
        unique=match.group(1) is not None,
    )


def parse_ddl(text: str) -> Schema:
    """Parse DDL ``text`` into a validated :class:`Schema`.

    Raises:
        TypeError: When ``text`` is not a string.
        SchemaValidationError: On malformed statements, duplicate names,
            invalid index or constraint targets, and invalid foreign keys.
    """
    if not isinstance(text, str):
        raise TypeError(f"DDL must be a string, got {type(text).__name__}")
    tables: list[Table] = []
    indexes: list[Index] = []
    table_names: set[str] = set()
    index_names: set[str] = set()
    for statement in _split_statements(_strip_comments(text)):
        upper = statement.upper()
        if upper.startswith("CREATE TABLE"):
            table = _parse_create_table(statement)
            if table.name in table_names:
                raise SchemaValidationError("duplicate_table", f"table {table.name!r} declared twice")
            table_names.add(table.name)
            tables.append(table)
        elif upper.startswith("CREATE INDEX") or upper.startswith("CREATE UNIQUE INDEX"):
            index = _parse_create_index(statement)
            if index.name in index_names:
                raise SchemaValidationError("duplicate_index", f"index {index.name!r} declared twice")
            index_names.add(index.name)
            indexes.append(index)
        else:
            raise SchemaValidationError("unsupported_statement", f"unsupported statement: {statement[:80]!r}")
    return _validate_schema(tables, indexes)


def _validate_schema(tables: list[Table], indexes: list[Index]) -> Schema:
    """Check cross-object references and return the frozen :class:`Schema`."""
    by_name = {table.name: table for table in tables}
    for table in tables:
        for constraint in table.constraints:
            if constraint.kind != "foreign_key":
                continue
            target = by_name.get(constraint.ref_table or "")
            if target is None:
                raise SchemaValidationError(
                    "invalid_foreign_key",
                    f"table {table.name!r} references unknown table {constraint.ref_table!r}",
                )
            ref_columns = constraint.ref_columns or _primary_key_columns(target)
            if not ref_columns:
                raise SchemaValidationError(
                    "invalid_foreign_key",
                    f"table {table.name!r} references {target.name!r} which has no primary key",
                )
            if len(ref_columns) != len(constraint.columns):
                raise SchemaValidationError(
                    "invalid_foreign_key",
                    f"foreign key on {table.name!r} has {len(constraint.columns)} column(s) "
                    f"but references {len(ref_columns)} column(s)",
                )
            for ref_column in ref_columns:
                if target.column(ref_column) is None:
                    raise SchemaValidationError(
                        "invalid_foreign_key",
                        f"table {table.name!r} references unknown column {target.name}.{ref_column}",
                    )
    for index in indexes:
        table = by_name.get(index.table)
        if table is None:
            raise SchemaValidationError(
                "invalid_index", f"index {index.name!r} is on unknown table {index.table!r}"
            )
        for column_name in index.columns:
            if table.column(column_name) is None:
                raise SchemaValidationError(
                    "invalid_index",
                    f"index {index.name!r} names unknown column {table.name}.{column_name}",
                )
    return Schema(tables=tuple(tables), indexes=tuple(indexes))


def _primary_key_columns(table: Table) -> tuple[str, ...]:
    for constraint in table.constraints:
        if constraint.kind == "primary_key":
            return constraint.columns
    return ()
