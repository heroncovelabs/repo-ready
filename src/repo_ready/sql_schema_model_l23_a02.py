"""Structured DDL parser and normalized schema model.

``parse_schema`` reads a script of ``CREATE TABLE`` and ``CREATE [UNIQUE] INDEX``
statements (standard-SQL subset, stdlib only) and returns an immutable
:class:`Schema`.  Identifiers are lower-cased, type names are upper-cased with
collapsed whitespace, and tables, columns and indexes are kept in sorted order so
identical input always yields an identical model.

Validation fails closed with :class:`SchemaValidationError` when a table or column
name is duplicated, an index targets an unknown table or column, or a foreign key
points at an unknown table or column.  Malformed statements raise the same error.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

__all__ = [
    "Column",
    "ForeignKey",
    "Index",
    "Schema",
    "SchemaValidationError",
    "Table",
    "parse_schema",
]


class SchemaValidationError(ValueError):
    """Raised for malformed DDL, duplicate names or invalid foreign-key targets."""


@dataclass(frozen=True)
class Column:
    """A table column. ``type_name`` is normalized, e.g. ``VARCHAR(20)``."""

    name: str
    type_name: str
    nullable: bool = True
    default: str | None = None


@dataclass(frozen=True)
class ForeignKey:
    """A foreign key from ``columns`` of its table to ``ref_columns`` of ``ref_table``."""

    columns: tuple[str, ...]
    ref_table: str
    ref_columns: tuple[str, ...]


@dataclass(frozen=True)
class Index:
    """A named index on one table."""

    name: str
    table: str
    columns: tuple[str, ...]
    unique: bool = False


@dataclass(frozen=True)
class Table:
    """A normalized table: columns, primary key, foreign keys and indexes."""

    name: str
    columns: tuple[Column, ...]
    primary_key: tuple[str, ...] = ()
    foreign_keys: tuple[ForeignKey, ...] = ()
    unique_constraints: tuple[tuple[str, ...], ...] = ()
    indexes: tuple[Index, ...] = ()

    def column(self, name: str) -> Column | None:
        """Return the column called ``name`` or ``None``."""
        return next((col for col in self.columns if col.name == name), None)

    def index(self, name: str) -> Index | None:
        """Return the index called ``name`` or ``None``."""
        return next((idx for idx in self.indexes if idx.name == name), None)


@dataclass(frozen=True)
class Schema:
    """An immutable, validated set of tables sorted by name."""

    tables: tuple[Table, ...] = field(default_factory=tuple)

    def table(self, name: str) -> Table | None:
        """Return the table called ``name`` or ``None``."""
        return next((tbl for tbl in self.tables if tbl.name == name), None)


_IDENT = r'(?:"([^"]+)"|`([^`]+)`|\[([^\]]+)\]|([A-Za-z_][A-Za-z0-9_$]*))'
_CREATE_TABLE_RE = re.compile(
    r"^CREATE\s+TABLE\s+(?:IF\s+NOT\s+EXISTS\s+)?" + _IDENT + r"\s*\((.*)\)$",
    re.IGNORECASE | re.DOTALL,
)
_CREATE_INDEX_RE = re.compile(
    r"^CREATE\s+(UNIQUE\s+)?INDEX\s+(?:IF\s+NOT\s+EXISTS\s+)?" + _IDENT + r"\s+ON\s+"
    + _IDENT + r"\s*\((.*)\)$",
    re.IGNORECASE | re.DOTALL,
)
_REF_RE = re.compile(
    r"^REFERENCES\s+" + _IDENT + r"\s*(?:\((.*?)\))?",
    re.IGNORECASE | re.DOTALL,
)
_TABLE_CONSTRAINT_RE = re.compile(
    r"^(?:CONSTRAINT\s+\S+\s+)?(PRIMARY\s+KEY|UNIQUE|FOREIGN\s+KEY|CHECK)\b",
    re.IGNORECASE,
)
_COLUMN_RE = re.compile(
    r"^" + _IDENT + r"\s+(.+)$",
    re.IGNORECASE | re.DOTALL,
)


def _ident(match: re.Match[str], start: int) -> str:
    """Return the identifier from the four alternatives of ``_IDENT`` at ``start``."""
    for offset in range(4):
        value = match.group(start + offset)
        if value is not None:
            return value.lower()
    raise SchemaValidationError("missing identifier")


def _split_top(body: str) -> list[str]:
    """Split ``body`` on commas that are not nested in parentheses or quotes."""
    parts: list[str] = []
    depth = 0
    quote: str | None = None
    current: list[str] = []
    for char in body:
        if quote:
            if char == quote:
                quote = None
        elif char in "'\"`":
            quote = char
        elif char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
            if depth < 0:
                raise SchemaValidationError(f"unbalanced parentheses in: {body!r}")
        elif char == "," and depth == 0:
            parts.append("".join(current).strip())
            current = []
            continue
        current.append(char)
    if depth or quote:
        raise SchemaValidationError(f"unbalanced parentheses or quotes in: {body!r}")
    tail = "".join(current).strip()
    if tail or parts:
        parts.append(tail)
    return parts


def _names(text: str) -> tuple[str, ...]:
    """Parse a parenthesized identifier list such as ``a, "b"``."""
    names: list[str] = []
    for item in text.split(","):
        match = re.fullmatch(_IDENT, item.strip())
        if match is None:
            raise SchemaValidationError(f"invalid identifier list: {text!r}")
        names.append(_ident(match, 1))
    if not names:
        raise SchemaValidationError("empty identifier list")
    return tuple(names)


def _normalize_type(text: str) -> str:
    compact = re.sub(r"\s+", " ", text.strip()).upper()
    compact = re.sub(r"\s*\(\s*", "(", compact)
    compact = re.sub(r"\s*\)", ")", compact)
    compact = re.sub(r"\s*,\s*", ",", compact)
    return compact


_CONSTRAINT_WORDS = ("NOT", "NULL", "DEFAULT", "PRIMARY", "UNIQUE", "REFERENCES", "CHECK", "CONSTRAINT")
_TYPE_STOP_RE = re.compile(r"\s+(?=(?:%s)\b)" % "|".join(_CONSTRAINT_WORDS), re.IGNORECASE)


def _parse_column(item: str) -> tuple[Column, bool, ForeignKey | None]:
    """Return ``(column, is_primary_key, inline_foreign_key)`` for one column definition."""
    match = _COLUMN_RE.match(item)
    if match is None:
        raise SchemaValidationError(f"malformed column definition: {item!r}")
    name = _ident(match, 1)
    rest = match.group(5)
    stop = _TYPE_STOP_RE.search(rest)
    type_text = rest[: stop.start()] if stop else rest
    constraints = rest[stop.start():].strip() if stop else ""
    if not type_text.strip():
        raise SchemaValidationError(f"column {name!r} has no type")
    nullable = True
    default: str | None = None
    primary = False
    inline_fk: ForeignKey | None = None
    upper = constraints.upper()
    if re.search(r"\bNOT\s+NULL\b", upper) or re.search(r"\bPRIMARY\s+KEY\b", upper):
        nullable = False
    if re.search(r"\bPRIMARY\s+KEY\b", upper):
        primary = True
    default_match = re.search(r"\bDEFAULT\s+(.+?)(?=\s+(?:NOT\s+NULL|NULL|PRIMARY|UNIQUE|REFERENCES|CHECK|CONSTRAINT)\b|$)", constraints, re.IGNORECASE)
    if default_match:
        default = re.sub(r"\s+", " ", default_match.group(1).strip())
    ref = re.search(r"\bREFERENCES\s+.*$", constraints, re.IGNORECASE | re.DOTALL)
    if ref:
        inline_fk = _foreign_key((name,), ref.group(0))
    column = Column(name=name, type_name=_normalize_type(type_text), nullable=nullable, default=default)
    return column, primary, inline_fk


def _foreign_key(columns: tuple[str, ...], text: str) -> ForeignKey:
    match = _REF_RE.match(text.strip())
    if match is None:
        raise SchemaValidationError(f"malformed foreign key reference: {text!r}")
    ref_table = _ident(match, 1)
    ref_columns = _names(match.group(5)) if match.group(5) else ("id",)
    if len(ref_columns) != len(columns):
        raise SchemaValidationError(
            f"foreign key column count mismatch: {columns!r} -> {ref_columns!r}"
        )
    return ForeignKey(columns=columns, ref_table=ref_table, ref_columns=ref_columns)


def _parse_table(name: str, body: str) -> Table:
    columns: list[Column] = []
    primary_key: tuple[str, ...] = ()
    foreign_keys: list[ForeignKey] = []
    uniques: list[tuple[str, ...]] = []
    items = _split_top(body)
    if not items or not any(items):
        raise SchemaValidationError(f"table {name!r} has no columns")
    for item in items:
        if not item:
            raise SchemaValidationError(f"empty definition in table {name!r}")
        constraint = _TABLE_CONSTRAINT_RE.match(item)
        if constraint is None:
            column, is_primary, inline_fk = _parse_column(item)
            columns.append(column)
            if is_primary:
                if primary_key:
                    raise SchemaValidationError(f"table {name!r} has multiple primary keys")
                primary_key = (column.name,)
            if inline_fk is not None:
                foreign_keys.append(inline_fk)
            continue
        kind = re.sub(r"\s+", " ", constraint.group(1)).upper()
        rest = item[constraint.end(1):].strip()
        if kind == "CHECK":
            continue
        paren = re.match(r"^\((.*?)\)\s*(.*)$", rest, re.DOTALL)
        if paren is None:
            raise SchemaValidationError(f"malformed {kind} in table {name!r}: {item!r}")
        cols = _names(paren.group(1))
        tail = paren.group(2).strip()
        if kind == "PRIMARY KEY":
            if primary_key:
                raise SchemaValidationError(f"table {name!r} has multiple primary keys")
            primary_key = cols
        elif kind == "UNIQUE":
            uniques.append(cols)
        else:
            if not tail.upper().startswith("REFERENCES"):
                raise SchemaValidationError(f"malformed foreign key in table {name!r}: {item!r}")
            foreign_keys.append(_foreign_key(cols, tail))
    seen: set[str] = set()
    for column in columns:
        if column.name in seen:
            raise SchemaValidationError(f"duplicate column {column.name!r} in table {name!r}")
        seen.add(column.name)
    return Table(
        name=name,
        columns=tuple(sorted(columns, key=lambda col: col.name)),
        primary_key=primary_key,
        foreign_keys=tuple(sorted(foreign_keys, key=lambda fk: (fk.columns, fk.ref_table, fk.ref_columns))),
        unique_constraints=tuple(sorted(set(uniques))),
    )


def _split_statements(sql: str) -> list[str]:
    """Split a script on semicolons outside quotes and drop blank statements and ``--`` comments."""
    statements: list[str] = []
    current: list[str] = []
    quote: str | None = None
    for line in sql.splitlines():
        if quote is None and line.strip().startswith("--"):
            continue
        for char in line + "\n":
            if quote:
                if char == quote:
                    quote = None
                current.append(char)
            elif char in "'\"`":
                quote = char
                current.append(char)
            elif char == ";":
                statements.append("".join(current).strip())
                current = []
            else:
                current.append(char)
    if quote is not None:
        raise SchemaValidationError("unterminated quoted identifier or string")
    statements.append("".join(current).strip())
    return [statement for statement in statements if statement]


def parse_schema(sql: str) -> Schema:
    """Parse DDL text into a validated :class:`Schema`.

    Raises :class:`SchemaValidationError` for non-string or empty input (no
    statements), malformed statements, duplicate table, column or index names,
    indexes on unknown tables or columns, and foreign keys whose target table
    or columns do not exist.
    """
    if not isinstance(sql, str):
        raise SchemaValidationError("schema source must be a string")
    statements = _split_statements(sql)
    if not statements:
        raise SchemaValidationError("schema source contains no statements")

    tables: dict[str, Table] = {}
    index_defs: list[tuple[str, Index]] = []
    for statement in statements:
        if re.match(r"^CREATE\s+(UNIQUE\s+)?INDEX\b", statement, re.IGNORECASE):
            index_defs.append(_parse_index_statement(statement))
            continue
        match = _CREATE_TABLE_RE.match(statement)
        if match is None:
            raise SchemaValidationError(f"unsupported or malformed statement: {statement[:80]!r}")
        table_name = _ident(match, 1)
        if table_name in tables:
            raise SchemaValidationError(f"duplicate table {table_name!r}")
        tables[table_name] = _parse_table(table_name, match.group(5))

    indexes: dict[str, list[Index]] = {name: [] for name in tables}
    index_names: set[str] = set()
    for _, index in index_defs:
        if index.name in index_names:
            raise SchemaValidationError(f"duplicate index {index.name!r}")
        index_names.add(index.name)
        if index.table not in tables:
            raise SchemaValidationError(f"index {index.name!r} references unknown table {index.table!r}")
        for col in index.columns:
            if tables[index.table].column(col) is None:
                raise SchemaValidationError(
                    f"index {index.name!r} references unknown column {col!r} of {index.table!r}"
                )
        indexes[index.table].append(index)

    for table in tables.values():
        for fk in table.foreign_keys:
            target = tables.get(fk.ref_table)
            if target is None:
                raise SchemaValidationError(
                    f"foreign key in {table.name!r} references unknown table {fk.ref_table!r}"
                )
            for col in fk.ref_columns:
                if target.column(col) is None:
                    raise SchemaValidationError(
                        f"foreign key in {table.name!r} references unknown column "
                        f"{col!r} of {fk.ref_table!r}"
                    )
            for col in fk.columns:
                if table.column(col) is None:
                    raise SchemaValidationError(
                        f"foreign key in {table.name!r} uses unknown column {col!r}"
                    )

    ordered = []
    for name in sorted(tables):
        table = tables[name]
        ordered.append(
            Table(
                name=table.name,
                columns=table.columns,
                primary_key=table.primary_key,
                foreign_keys=table.foreign_keys,
                unique_constraints=table.unique_constraints,
                indexes=tuple(sorted(indexes[name], key=lambda idx: idx.name)),
            )
        )
    return Schema(tables=tuple(ordered))


def _parse_index_statement(statement: str) -> tuple[str, Index]:
    match = _CREATE_INDEX_RE.match(statement)
    if match is None:
        raise SchemaValidationError(f"malformed index statement: {statement[:80]!r}")
    unique = match.group(1) is not None
    index_name = _ident(match, 2)
    table_name = _ident(match, 6)
    columns = _names(match.group(10))
    return table_name, Index(name=index_name, table=table_name, columns=columns, unique=unique)
