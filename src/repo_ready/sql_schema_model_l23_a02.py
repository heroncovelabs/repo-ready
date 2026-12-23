"""Structured DDL parser and normalised schema model (Python standard library only).

:func:`parse_schema` reads PostgreSQL-flavoured ``CREATE TABLE`` and
``CREATE [UNIQUE] INDEX`` statements and returns an immutable :class:`Schema`.
:func:`build_schema` validates a set of tables and indexes and fails closed
with :class:`SchemaValidationError` when:

- two tables share a name (``duplicate_table``);
- two columns of one table share a name (``duplicate_column``);
- two indexes share a name (``duplicate_index``);
- a constraint, index or foreign key names an unknown table or column, or a
  foreign key's column count does not match its target (``unknown_table``,
  ``unknown_column``, ``invalid_foreign_key``);
- a table has no columns, or a name is empty (``invalid_definition``).

Identifiers are normalised: surrounding double quotes are removed and the name
is lower-cased, so ``"Users"`` and ``users`` denote the same table.  Type
names are upper-cased with whitespace collapsed.  Table and index lists are
stored sorted by name, so results never depend on input order.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

__all__ = [
    "Column",
    "Constraint",
    "Index",
    "Schema",
    "SchemaValidationError",
    "Table",
    "build_schema",
    "normalize_identifier",
    "parse_schema",
]

_IDENT = r'"[^"]+"|[A-Za-z_][A-Za-z0-9_$]*'
_FLAGS = re.IGNORECASE | re.DOTALL

_CREATE_TABLE = re.compile(rf"CREATE\s+TABLE\s+(?:IF\s+NOT\s+EXISTS\s+)?({_IDENT})\s*\((.*)\)\s*$", _FLAGS)
_CREATE_INDEX = re.compile(
    rf"CREATE\s+(UNIQUE\s+)?INDEX\s+(?:IF\s+NOT\s+EXISTS\s+)?({_IDENT})\s+ON\s+({_IDENT})\s*\((.*)\)\s*$",
    _FLAGS,
)
_LEADING_IDENT = re.compile(rf"\s*({_IDENT})", _FLAGS)
_COLUMN_DEF = re.compile(rf"({_IDENT})\s+(.*)$", _FLAGS)
_CONSTRAINT_NAME = rf"(?:CONSTRAINT\s+({_IDENT})\s+)?"
_PK = re.compile(rf"^{_CONSTRAINT_NAME}PRIMARY\s+KEY\s*\((.*)\)$", _FLAGS)
_UNIQUE = re.compile(rf"^{_CONSTRAINT_NAME}UNIQUE\s*\((.*)\)$", _FLAGS)
_CHECK = re.compile(rf"^{_CONSTRAINT_NAME}CHECK\s*\((.*)\)$", _FLAGS)
_FK = re.compile(
    rf"^{_CONSTRAINT_NAME}FOREIGN\s+KEY\s*\((.*?)\)\s*REFERENCES\s+({_IDENT})\s*\((.*?)\)(.*)$",
    _FLAGS,
)
_INLINE_REFERENCES = re.compile(rf"REFERENCES\s+({_IDENT})\s*\((.*?)\)", _FLAGS)
_COLUMN_STOP = re.compile(
    r"\b(NOT\s+NULL|NULL|DEFAULT|PRIMARY\s+KEY|UNIQUE|REFERENCES|CHECK|CONSTRAINT)\b", _FLAGS
)
_DEFAULT = re.compile(
    r"\bDEFAULT\s+(.+?)(?=\s+(?:NOT\s+NULL|NULL|PRIMARY\s+KEY|UNIQUE|REFERENCES|CHECK|CONSTRAINT)\b|$)",
    _FLAGS,
)
_TABLE_CONSTRAINT_KINDS = ("primary_key", "unique", "foreign_key", "check")


class SchemaValidationError(ValueError):
    """Raised for malformed or inconsistent schema definitions.

    ``code`` is a stable machine-readable identifier; ``message`` is human text.
    """

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass(frozen=True)
class Column:
    """A table column: normalised ``name``, upper-case ``type``, nullability and raw default."""

    name: str
    type: str
    nullable: bool = True
    default: str | None = None


@dataclass(frozen=True)
class Constraint:
    """A table constraint.

    ``kind`` is one of ``primary_key``, ``unique``, ``foreign_key`` or ``check``.
    Foreign keys carry ``ref_table`` and ``ref_columns``; checks carry
    ``expression``.
    """

    kind: str
    columns: tuple[str, ...] = ()
    name: str | None = None
    ref_table: str | None = None
    ref_columns: tuple[str, ...] = ()
    expression: str | None = None


@dataclass(frozen=True)
class Index:
    """A secondary index on ``table`` over ``columns``."""

    name: str
    table: str
    columns: tuple[str, ...]
    unique: bool = False


@dataclass(frozen=True)
class Table:
    """A table with ordered ``columns`` and ``constraints``."""

    name: str
    columns: tuple[Column, ...]
    constraints: tuple[Constraint, ...] = ()

    def column(self, name: str) -> Column | None:
        """Return the column called ``name`` or ``None``."""
        for column in self.columns:
            if column.name == name:
                return column
        return None

    def to_sql(self) -> str:
        """Render this table as a ``CREATE TABLE`` statement (without the trailing semicolon)."""
        items = [_render_column(column) for column in self.columns]
        items.extend(_render_constraint(constraint) for constraint in self.constraints)
        body = ",\n".join(f"  {item}" for item in items)
        return f"CREATE TABLE {_quote(self.name)} (\n{body}\n)"


@dataclass(frozen=True)
class Schema:
    """A validated set of ``tables`` and ``indexes``, both sorted by name."""

    tables: tuple[Table, ...]
    indexes: tuple[Index, ...] = ()

    def table(self, name: str) -> Table | None:
        """Return the table called ``name`` or ``None``."""
        for table in self.tables:
            if table.name == name:
                return table
        return None


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


def normalize_identifier(raw: str) -> str:
    """Return the normalised form of a SQL identifier (quotes removed, lower-cased)."""
    text = raw.strip()
    if len(text) >= 2 and text.startswith('"') and text.endswith('"'):
        text = text[1:-1]
    return text.lower()


def _quote(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def _render_column(column: Column) -> str:
    parts = [_quote(column.name), column.type]
    if not column.nullable:
        parts.append("NOT NULL")
    if column.default is not None:
        parts.append(f"DEFAULT {column.default}")
    return " ".join(parts)


def _render_constraint(constraint: Constraint) -> str:
    prefix = f"CONSTRAINT {_quote(constraint.name)} " if constraint.name else ""
    cols = ", ".join(_quote(c) for c in constraint.columns)
    if constraint.kind == "primary_key":
        return f"{prefix}PRIMARY KEY ({cols})"
    if constraint.kind == "unique":
        return f"{prefix}UNIQUE ({cols})"
    if constraint.kind == "foreign_key":
        ref_cols = ", ".join(_quote(c) for c in constraint.ref_columns)
        return f"{prefix}FOREIGN KEY ({cols}) REFERENCES {_quote(constraint.ref_table or '')} ({ref_cols})"
    return f"{prefix}CHECK ({constraint.expression})"


def _split_top(text: str, separator: str) -> list[str]:
    """Split ``text`` on ``separator`` outside parentheses and quotes."""
    parts: list[str] = []
    depth = 0
    quote: str | None = None
    current: list[str] = []
    for char in text:
        if quote:
            current.append(char)
            if char == quote:
                quote = None
            continue
        if char in ("'", '"'):
            quote = char
        elif char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
        elif char == separator and depth == 0:
            parts.append("".join(current).strip())
            current = []
            continue
        current.append(char)
    if quote is not None or depth != 0:
        raise SchemaValidationError("parse_error", "unbalanced quotes or parentheses in DDL")
    parts.append("".join(current).strip())
    return parts


def _strip_comments(sql: str) -> str:
    """Remove ``--`` and ``/* */`` comments outside string literals."""
    out: list[str] = []
    i = 0
    n = len(sql)
    quote: str | None = None
    while i < n:
        char = sql[i]
        if quote:
            out.append(char)
            if char == quote:
                quote = None
            i += 1
        elif char in ("'", '"'):
            quote = char
            out.append(char)
            i += 1
        elif sql.startswith("--", i):
            end = sql.find("\n", i)
            i = n if end == -1 else end
        elif sql.startswith("/*", i):
            end = sql.find("*/", i + 2)
            if end == -1:
                raise SchemaValidationError("parse_error", "unterminated block comment in DDL")
            out.append(" ")
            i = end + 2
        else:
            out.append(char)
            i += 1
    return "".join(out)


def _ident_list(text: str) -> tuple[str, ...]:
    """Parse a comma-separated identifier list such as ``a, "B" DESC``."""
    names: list[str] = []
    for item in _split_top(text, ","):
        match = _LEADING_IDENT.match(item)
        if not match:
            raise SchemaValidationError("parse_error", f"expected a column name, got {item!r}")
        names.append(normalize_identifier(match.group(1)))
    if not names:
        raise SchemaValidationError("parse_error", "empty column list")
    return tuple(names)


def _type_name(raw: str) -> str:
    return " ".join(raw.split()).upper()


# --------------------------------------------------------------------------- #
# Parsing
# --------------------------------------------------------------------------- #


def _parse_column_or_constraint(item: str) -> tuple[str, object]:
    """Return ``("constraint", Constraint)`` or ``("column", Column)`` for one table item."""
    constraint = _parse_table_constraint(item)
    if constraint is not None:
        return "constraint", constraint
    match = _COLUMN_DEF.match(item)
    if not match:
        raise SchemaValidationError("parse_error", f"cannot parse column definition {item!r}")
    name = normalize_identifier(match.group(1))
    rest = match.group(2).strip()
    stop = _COLUMN_STOP.search(rest)
    type_text = rest[: stop.start()] if stop else rest
    if not type_text.strip():
        raise SchemaValidationError("parse_error", f"column {name!r} has no type")
    upper_rest = rest.upper()
    nullable = not re.search(r"\bNOT\s+NULL\b|\bPRIMARY\s+KEY\b", upper_rest)
    default_match = _DEFAULT.search(rest)
    default = default_match.group(1).strip() if default_match else None
    column = Column(name=name, type=_type_name(type_text), nullable=nullable, default=default)
    inline_ref = _INLINE_REFERENCES.search(rest)
    inline: Constraint | None = None
    if inline_ref:
        inline = Constraint(
            kind="foreign_key",
            columns=(name,),
            ref_table=normalize_identifier(inline_ref.group(1)),
            ref_columns=_ident_list(inline_ref.group(2)),
        )
    if re.search(r"\bPRIMARY\s+KEY\b", upper_rest):
        inline = Constraint(kind="primary_key", columns=(name,))
    return "column", (column, inline)


def _parse_table_constraint(item: str) -> Constraint | None:
    pk = _PK.match(item)
    if pk:
        return Constraint(kind="primary_key", columns=_ident_list(pk.group(2)), name=_opt_name(pk.group(1)))
    uq = _UNIQUE.match(item)
    if uq:
        return Constraint(kind="unique", columns=_ident_list(uq.group(2)), name=_opt_name(uq.group(1)))
    ck = _CHECK.match(item)
    if ck:
        return Constraint(kind="check", expression=ck.group(2).strip(), name=_opt_name(ck.group(1)))
    fk = _FK.match(item)
    if fk:
        return Constraint(
            kind="foreign_key",
            columns=_ident_list(fk.group(2)),
            name=_opt_name(fk.group(1)),
            ref_table=normalize_identifier(fk.group(3)),
            ref_columns=_ident_list(fk.group(4)),
        )
    return None


def _opt_name(raw: str | None) -> str | None:
    return normalize_identifier(raw) if raw else None


def _parse_create_table(name_raw: str, body: str) -> Table:
    name = normalize_identifier(name_raw)
    columns: list[Column] = []
    constraints: list[Constraint] = []
    for item in _split_top(body, ","):
        if not item:
            raise SchemaValidationError("parse_error", f"empty item in table {name!r}")
        kind, value = _parse_column_or_constraint(item)
        if kind == "constraint":
            constraints.append(value)  # type: ignore[arg-type]
        else:
            column, inline = value  # type: ignore[misc]
            columns.append(column)
            if inline is not None:
                constraints.append(inline)
    if not columns:
        raise SchemaValidationError("invalid_definition", f"table {name!r} has no columns")
    return Table(name=name, columns=tuple(columns), constraints=tuple(constraints))


def parse_schema(sql: str) -> Schema:
    """Parse DDL text into a validated :class:`Schema`.

    Accepts ``CREATE TABLE`` and ``CREATE [UNIQUE] INDEX`` statements separated
    by semicolons.  Comments are ignored.  Raises :class:`SchemaValidationError`
    for non-string input, unparseable statements or any consistency problem
    reported by :func:`build_schema`.
    """
    if not isinstance(sql, str):
        raise TypeError(f"sql must be str, got {type(sql).__name__}")
    cleaned = _strip_comments(sql)
    tables: list[Table] = []
    indexes: list[Index] = []
    for raw_statement in _split_top(cleaned, ";"):
        statement = raw_statement.strip()
        if not statement:
            continue
        table_match = _CREATE_TABLE.match(statement)
        if table_match:
            tables.append(_parse_create_table(table_match.group(1), table_match.group(2)))
            continue
        index_match = _CREATE_INDEX.match(statement)
        if index_match:
            indexes.append(
                Index(
                    name=normalize_identifier(index_match.group(2)),
                    table=normalize_identifier(index_match.group(3)),
                    columns=_ident_list(index_match.group(4)),
                    unique=bool(index_match.group(1)),
                )
            )
            continue
        raise SchemaValidationError("parse_error", f"unsupported statement: {statement[:80]!r}")
    return build_schema(tables, indexes)


# --------------------------------------------------------------------------- #
# Validation
# --------------------------------------------------------------------------- #


def build_schema(tables: list[Table] | tuple[Table, ...], indexes: list[Index] | tuple[Index, ...] = ()) -> Schema:
    """Validate ``tables`` and ``indexes`` and return a normalised :class:`Schema`.

    Raises :class:`SchemaValidationError` with a stable ``code``:
    ``invalid_definition`` (empty table or name), ``duplicate_table``,
    ``duplicate_column``, ``duplicate_index``, ``unknown_table``,
    ``unknown_column`` and ``invalid_foreign_key``.
    """
    by_name: dict[str, Table] = {}
    for table in tables:
        if not table.name:
            raise SchemaValidationError("invalid_definition", "table name must not be empty")
        if table.name in by_name:
            raise SchemaValidationError("duplicate_table", f"duplicate table name {table.name!r}")
        if not table.columns:
            raise SchemaValidationError("invalid_definition", f"table {table.name!r} has no columns")
        seen: set[str] = set()
        for column in table.columns:
            if not column.name:
                raise SchemaValidationError("invalid_definition", f"empty column name in {table.name!r}")
            if column.name in seen:
                raise SchemaValidationError(
                    "duplicate_column", f"duplicate column {column.name!r} in table {table.name!r}"
                )
            seen.add(column.name)
        by_name[table.name] = table

    for table in by_name.values():
        for constraint in table.constraints:
            for col in constraint.columns:
                if table.column(col) is None:
                    raise SchemaValidationError(
                        "unknown_column", f"constraint on unknown column {col!r} in table {table.name!r}"
                    )
            if constraint.kind == "foreign_key":
                target = by_name.get(constraint.ref_table or "")
                if target is None:
                    raise SchemaValidationError(
                        "invalid_foreign_key",
                        f"foreign key in {table.name!r} references unknown table {constraint.ref_table!r}",
                    )
                if len(constraint.ref_columns) != len(constraint.columns):
                    raise SchemaValidationError(
                        "invalid_foreign_key",
                        f"foreign key in {table.name!r} has {len(constraint.columns)} columns "
                        f"but references {len(constraint.ref_columns)}",
                    )
                for ref_col in constraint.ref_columns:
                    if target.column(ref_col) is None:
                        raise SchemaValidationError(
                            "invalid_foreign_key",
                            f"foreign key in {table.name!r} references unknown column "
                            f"{ref_col!r} of {target.name!r}",
                        )

    index_names: set[str] = set()
    for index in indexes:
        if index.name in index_names:
            raise SchemaValidationError("duplicate_index", f"duplicate index name {index.name!r}")
        index_names.add(index.name)
        table = by_name.get(index.table)
        if table is None:
            raise SchemaValidationError("unknown_table", f"index {index.name!r} on unknown table {index.table!r}")
        for col in index.columns:
            if table.column(col) is None:
                raise SchemaValidationError(
                    "unknown_column", f"index {index.name!r} on unknown column {col!r} of {table.name!r}"
                )

    return Schema(
        tables=tuple(sorted(by_name.values(), key=lambda t: t.name)),
        indexes=tuple(sorted(indexes, key=lambda i: i.name)),
    )
