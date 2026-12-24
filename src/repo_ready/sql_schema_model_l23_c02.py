"""Normalized SQL schema model and a small structured DDL parser (stdlib only).

Supported DDL (keywords are case-insensitive, statements end with ';'):

* ``CREATE TABLE name (...)`` containing column definitions
  ``name type [NOT NULL | NULL] [DEFAULT token] [PRIMARY KEY]`` and table
  constraints ``PRIMARY KEY (cols)`` and ``FOREIGN KEY (cols) REFERENCES t (cols)``,
  each optionally prefixed by ``CONSTRAINT name``.
* ``CREATE [UNIQUE] INDEX name ON table (cols)``.
* ``--`` line comments.

Identifiers are folded to lower case. Anything outside this subset is rejected
with :class:`SchemaValidationError` (fail closed), as are duplicate names and
foreign keys that point at unknown tables or columns.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Tuple

__all__ = [
    "SchemaValidationError",
    "Column",
    "ForeignKey",
    "Index",
    "Table",
    "Schema",
    "is_identifier",
    "normalize_type",
    "parse_ddl",
]

_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_TYPE_RE = re.compile(r"^[A-Z_][A-Z0-9_]*( [A-Z_][A-Z0-9_]*)*(\(\d+(,\d+)*\))?$")
_CREATE_TABLE_RE = re.compile(
    r"^CREATE\s+TABLE\s+(\w+)\s*\((.*)\)$", re.IGNORECASE | re.DOTALL
)
_CREATE_INDEX_RE = re.compile(
    r"^CREATE\s+(UNIQUE\s+)?INDEX\s+(\w+)\s+ON\s+(\w+)\s*\(([^()]*)\)$",
    re.IGNORECASE | re.DOTALL,
)
_PK_RE = re.compile(r"^PRIMARY\s+KEY\s*\(([^()]*)\)$", re.IGNORECASE)
_FK_RE = re.compile(
    r"^FOREIGN\s+KEY\s*\(([^()]*)\)\s*REFERENCES\s+(\w+)\s*\(([^()]*)\)$",
    re.IGNORECASE,
)
_CONSTRAINT_PREFIX_RE = re.compile(r"^CONSTRAINT\s+\w+\s+(.*)$", re.IGNORECASE | re.DOTALL)
_UNSUPPORTED_CONSTRAINT_RE = re.compile(
    r"^(CONSTRAINT|PRIMARY|FOREIGN|UNIQUE|CHECK|INDEX|KEY)\b", re.IGNORECASE
)
_COLUMN_RE = re.compile(r"^(\w+)\s+(\w+(?:\s*\([^()]*\))?)(.*)$", re.DOTALL)


class SchemaValidationError(ValueError):
    """Raised when DDL or a schema model is malformed or internally inconsistent."""


def is_identifier(value: object) -> bool:
    """Return True when ``value`` is a plain SQL identifier (letters, digits, underscore)."""
    return isinstance(value, str) and _IDENT_RE.match(value) is not None


def _ident(value: object, what: str) -> str:
    if not is_identifier(value):
        raise SchemaValidationError(f"invalid {what} identifier: {value!r}")
    return str(value).lower()


def _ident_tuple(values: object, what: str, allow_empty: bool = False) -> Tuple[str, ...]:
    if isinstance(values, str) or not isinstance(values, (list, tuple)):
        raise SchemaValidationError(f"{what} list must be a list or tuple of identifiers")
    result = tuple(_ident(v, what) for v in values)
    if not result and not allow_empty:
        raise SchemaValidationError(f"{what} list must not be empty")
    _check_unique(result, what, "definition")
    return result


def _check_unique(names: Iterable[str], what: str, owner: str) -> None:
    seen = set()
    for name in names:
        if name in seen:
            raise SchemaValidationError(f"duplicate {what} name {name!r} in {owner}")
        seen.add(name)


def normalize_type(value: object) -> str:
    """Return the canonical upper-case form of a SQL type, e.g. ``numeric (10, 2)`` -> ``NUMERIC(10,2)``."""
    if not isinstance(value, str) or not value.strip():
        raise SchemaValidationError("column type must be a non-empty string")
    text = re.sub(r"\s*([(),])\s*", r"\1", value.strip().upper())
    text = re.sub(r"\s+", " ", text)
    if _TYPE_RE.match(text) is None:
        raise SchemaValidationError(f"malformed column type: {value!r}")
    return text


@dataclass(frozen=True)
class Column:
    """A column with its SQL type, nullability and optional default token."""

    name: str
    type: str
    nullable: bool = True
    default: Optional[str] = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "name", _ident(self.name, "column"))
        object.__setattr__(self, "type", normalize_type(self.type))
        if not isinstance(self.nullable, bool):
            raise SchemaValidationError(f"column {self.name!r}: nullable must be a bool")
        if self.default is not None:
            if not isinstance(self.default, str):
                raise SchemaValidationError(f"column {self.name!r}: default must be a string")
            token = self.default.strip()
            if not token or any(ch.isspace() for ch in token):
                raise SchemaValidationError(
                    f"column {self.name!r}: default must be a single non-empty token"
                )
            object.__setattr__(self, "default", token)


@dataclass(frozen=True)
class ForeignKey:
    """A foreign key from ``columns`` of the owning table to ``ref_columns`` of ``ref_table``."""

    columns: Tuple[str, ...]
    ref_table: str
    ref_columns: Tuple[str, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "columns", _ident_tuple(self.columns, "foreign key column"))
        object.__setattr__(self, "ref_table", _ident(self.ref_table, "referenced table"))
        object.__setattr__(
            self, "ref_columns", _ident_tuple(self.ref_columns, "referenced column")
        )
        if len(self.columns) != len(self.ref_columns):
            raise SchemaValidationError(
                f"foreign key to {self.ref_table!r} has {len(self.columns)} columns "
                f"but {len(self.ref_columns)} referenced columns"
            )


@dataclass(frozen=True)
class Index:
    """A (optionally unique) index over ``columns`` of ``table``."""

    name: str
    table: str
    columns: Tuple[str, ...]
    unique: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "name", _ident(self.name, "index"))
        object.__setattr__(self, "table", _ident(self.table, "indexed table"))
        object.__setattr__(self, "columns", _ident_tuple(self.columns, "index column"))
        if not isinstance(self.unique, bool):
            raise SchemaValidationError(f"index {self.name!r}: unique must be a bool")


@dataclass(frozen=True)
class Table:
    """A table with ordered columns, an optional primary key and foreign keys."""

    name: str
    columns: Tuple[Column, ...]
    primary_key: Tuple[str, ...] = ()
    foreign_keys: Tuple[ForeignKey, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "name", _ident(self.name, "table"))
        cols = tuple(self.columns)
        if not cols:
            raise SchemaValidationError(f"table {self.name!r} must have at least one column")
        for col in cols:
            if not isinstance(col, Column):
                raise SchemaValidationError(f"table {self.name!r}: columns must be Column objects")
        _check_unique([c.name for c in cols], "column", f"table {self.name!r}")
        object.__setattr__(self, "columns", cols)
        pk = _ident_tuple(self.primary_key, "primary key column", allow_empty=True)
        names = {c.name for c in cols}
        for col_name in pk:
            if col_name not in names:
                raise SchemaValidationError(
                    f"table {self.name!r}: primary key column {col_name!r} does not exist"
                )
        object.__setattr__(self, "primary_key", pk)
        fks = tuple(self.foreign_keys)
        for fk in fks:
            if not isinstance(fk, ForeignKey):
                raise SchemaValidationError(f"table {self.name!r}: foreign_keys must be ForeignKey objects")
            for col_name in fk.columns:
                if col_name not in names:
                    raise SchemaValidationError(
                        f"table {self.name!r}: foreign key column {col_name!r} does not exist"
                    )
        object.__setattr__(self, "foreign_keys", fks)

    def column_map(self) -> Dict[str, Column]:
        """Return a mapping of column name to :class:`Column`."""
        return {c.name: c for c in self.columns}


@dataclass(frozen=True)
class Schema:
    """A complete schema: tables keyed by name plus indexes keyed by name."""

    tables: Tuple[Table, ...] = ()
    indexes: Tuple[Index, ...] = ()

    def __post_init__(self) -> None:
        tables = tuple(self.tables)
        indexes = tuple(self.indexes)
        for t in tables:
            if not isinstance(t, Table):
                raise SchemaValidationError("schema tables must be Table objects")
        for ix in indexes:
            if not isinstance(ix, Index):
                raise SchemaValidationError("schema indexes must be Index objects")
        _check_unique([t.name for t in tables], "table", "schema")
        _check_unique([ix.name for ix in indexes], "index", "schema")
        table_map = {t.name: t for t in tables}
        for t in tables:
            for fk in t.foreign_keys:
                target = table_map.get(fk.ref_table)
                if target is None:
                    raise SchemaValidationError(
                        f"table {t.name!r}: foreign key references unknown table {fk.ref_table!r}"
                    )
                tcols = target.column_map()
                for ref in fk.ref_columns:
                    if ref not in tcols:
                        raise SchemaValidationError(
                            f"table {t.name!r}: foreign key references unknown column "
                            f"{fk.ref_table!r}.{ref!r}"
                        )
        for ix in indexes:
            if ix.table not in table_map:
                raise SchemaValidationError(f"index {ix.name!r} targets unknown table {ix.table!r}")
            tcols = table_map[ix.table].column_map()
            for col_name in ix.columns:
                if col_name not in tcols:
                    raise SchemaValidationError(
                        f"index {ix.name!r} references unknown column {ix.table!r}.{col_name!r}"
                    )
        object.__setattr__(self, "tables", tables)
        object.__setattr__(self, "indexes", indexes)

    def table_map(self) -> Dict[str, Table]:
        """Return a mapping of table name to :class:`Table`."""
        return {t.name: t for t in self.tables}

    def index_map(self) -> Dict[str, Index]:
        """Return a mapping of index name to :class:`Index`."""
        return {ix.name: ix for ix in self.indexes}


# ---------------------------------------------------------------------------
# DDL parser
# ---------------------------------------------------------------------------


def _strip_comments(text: str) -> str:
    return "\n".join(line.split("--", 1)[0] for line in text.splitlines())


def _split_statements(text: str) -> List[str]:
    statements = []
    for raw in _strip_comments(text).split(";"):
        stmt = " ".join(raw.split())
        if stmt:
            statements.append(stmt)
    return statements


def _split_top_level(body: str) -> List[str]:
    parts: List[str] = []
    depth = 0
    current = []
    for ch in body:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth < 0:
                raise SchemaValidationError("unbalanced parentheses in table body")
        if ch == "," and depth == 0:
            parts.append("".join(current).strip())
            current = []
        else:
            current.append(ch)
    if depth != 0:
        raise SchemaValidationError("unbalanced parentheses in table body")
    last = "".join(current).strip()
    parts.append(last)
    return parts


def _parse_name_list(text: str, what: str) -> Tuple[str, ...]:
    items = [item.strip() for item in text.split(",")]
    if any(not item for item in items):
        raise SchemaValidationError(f"empty entry in {what} list")
    return _ident_tuple(items, what)


def _parse_column(definition: str, table: str) -> Tuple[Column, bool]:
    match = _COLUMN_RE.match(definition)
    if match is None:
        raise SchemaValidationError(f"table {table!r}: malformed column definition {definition!r}")
    name, type_text, rest = match.group(1), match.group(2), match.group(3).strip()
    nullable = True
    default: Optional[str] = None
    is_pk = False
    tokens = rest.split()
    i = 0
    while i < len(tokens):
        word = tokens[i].upper()
        if word == "NOT" and i + 1 < len(tokens) and tokens[i + 1].upper() == "NULL":
            nullable = False
            i += 2
        elif word == "NULL":
            nullable = True
            i += 1
        elif word == "PRIMARY" and i + 1 < len(tokens) and tokens[i + 1].upper() == "KEY":
            is_pk = True
            nullable = False
            i += 2
        elif word == "DEFAULT" and i + 1 < len(tokens):
            default = tokens[i + 1]
            i += 2
        else:
            raise SchemaValidationError(
                f"table {table!r}: unsupported column clause {' '.join(tokens[i:])!r} in {name!r}"
            )
    column = Column(name=name, type=type_text, nullable=nullable, default=default)
    return column, is_pk


def _parse_create_table(stmt: str) -> Table:
    match = _CREATE_TABLE_RE.match(stmt)
    if match is None:
        raise SchemaValidationError(f"malformed CREATE TABLE statement: {stmt!r}")
    table_name = _ident(match.group(1), "table")
    parts = _split_top_level(match.group(2))
    columns: List[Column] = []
    primary_key: Optional[Tuple[str, ...]] = None
    fks: List[ForeignKey] = []
    for part in parts:
        if not part:
            raise SchemaValidationError(f"table {table_name!r}: empty definition")
        body = part
        constraint = _CONSTRAINT_PREFIX_RE.match(part)
        if constraint is not None:
            body = constraint.group(1).strip()
        pk_match = _PK_RE.match(body)
        fk_match = _FK_RE.match(body)
        if pk_match is not None:
            if primary_key is not None:
                raise SchemaValidationError(f"table {table_name!r}: multiple primary keys")
            primary_key = _parse_name_list(pk_match.group(1), "primary key column")
        elif fk_match is not None:
            fks.append(
                ForeignKey(
                    columns=_parse_name_list(fk_match.group(1), "foreign key column"),
                    ref_table=fk_match.group(2),
                    ref_columns=_parse_name_list(fk_match.group(3), "referenced column"),
                )
            )
        elif _UNSUPPORTED_CONSTRAINT_RE.match(body):
            raise SchemaValidationError(
                f"table {table_name!r}: unsupported constraint {part!r}"
            )
        else:
            column, is_pk = _parse_column(part, table_name)
            columns.append(column)
            if is_pk:
                if primary_key is not None:
                    raise SchemaValidationError(f"table {table_name!r}: multiple primary keys")
                primary_key = (column.name,)
    if not columns:
        raise SchemaValidationError(f"table {table_name!r} must have at least one column")
    return Table(
        name=table_name,
        columns=tuple(columns),
        primary_key=primary_key or (),
        foreign_keys=tuple(fks),
    )


def _parse_create_index(stmt: str) -> Index:
    match = _CREATE_INDEX_RE.match(stmt)
    if match is None:
        raise SchemaValidationError(f"malformed CREATE INDEX statement: {stmt!r}")
    cols = _parse_name_list(match.group(4), "index column")
    return Index(
        name=match.group(2),
        table=match.group(3),
        columns=cols,
        unique=match.group(1) is not None,
    )


def parse_ddl(text: str) -> Schema:
    """Parse DDL text into a validated :class:`Schema`.

    Raises :class:`SchemaValidationError` for any unsupported, malformed,
    duplicate or dangling-reference input. Empty input yields an empty schema.
    """
    if not isinstance(text, str):
        raise SchemaValidationError("DDL input must be a string")
    tables: List[Table] = []
    indexes: List[Index] = []
    for stmt in _split_statements(text):
        head = stmt.split(" ", 1)[0].upper()
        if head != "CREATE":
            raise SchemaValidationError(f"unsupported statement: {stmt!r}")
        upper = stmt.upper()
        if upper.startswith("CREATE TABLE"):
            tables.append(_parse_create_table(stmt))
        elif upper.startswith("CREATE INDEX") or upper.startswith("CREATE UNIQUE INDEX"):
            indexes.append(_parse_create_index(stmt))
        else:
            raise SchemaValidationError(f"unsupported CREATE statement: {stmt!r}")
    return Schema(tables=tuple(tables), indexes=tuple(indexes))
