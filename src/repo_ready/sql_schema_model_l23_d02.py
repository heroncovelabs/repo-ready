"""Structured DDL parser and normalized schema model (stdlib only).

``parse_schema(sql)`` reads a deterministic subset of ``CREATE TABLE`` and
``CREATE [UNIQUE] INDEX`` statements and returns a :class:`Schema` holding
:class:`Table` objects.  Each table holds :class:`Column`, :class:`Index` and
:class:`Constraint` objects.  Identifiers are lower-cased and unquoted, types
are upper-cased with whitespace collapsed, and every collection is sorted so
identical input always yields an identical model.

Supported column constraints: ``NOT NULL``, ``NULL``, ``PRIMARY KEY``,
``UNIQUE`` and ``REFERENCES table(col)``.  Supported table constraints:
``PRIMARY KEY (cols)``, ``UNIQUE (cols)``, ``FOREIGN KEY (cols) REFERENCES
table(cols)`` and ``CONSTRAINT name ...`` prefixes for those.

Malformed or unsupported DDL raises :class:`SchemaParseError`.  Duplicate table
or column names raise :class:`SchemaValidationError`, as do foreign keys that
point at an unknown table or column.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

__all__ = [
    "Column",
    "Constraint",
    "Index",
    "Schema",
    "SchemaParseError",
    "SchemaValidationError",
    "Table",
    "parse_schema",
]


class SchemaParseError(ValueError):
    """Raised when DDL text cannot be parsed."""


class SchemaValidationError(ValueError):
    """Raised when a parsed schema is internally inconsistent."""


@dataclass(frozen=True)
class Column:
    name: str
    type: str
    nullable: bool = True
    primary_key: bool = False
    unique: bool = False
    default: str | None = None


@dataclass(frozen=True)
class Index:
    name: str
    table: str
    columns: tuple[str, ...]
    unique: bool = False


@dataclass(frozen=True)
class Constraint:
    """A table-level constraint.

    ``kind`` is ``primary_key``, ``unique`` or ``foreign_key``.  Foreign keys
    also carry ``ref_table`` and ``ref_columns``.
    """

    name: str
    kind: str
    columns: tuple[str, ...]
    ref_table: str | None = None
    ref_columns: tuple[str, ...] = ()


@dataclass(frozen=True)
class Table:
    name: str
    columns: tuple[Column, ...]
    indexes: tuple[Index, ...] = ()
    constraints: tuple[Constraint, ...] = ()

    def column(self, name: str) -> Column | None:
        for col in self.columns:
            if col.name == name:
                return col
        return None


@dataclass(frozen=True)
class Schema:
    tables: tuple[Table, ...] = field(default_factory=tuple)

    def table(self, name: str) -> Table | None:
        for tbl in self.tables:
            if tbl.name == name:
                return tbl
        return None


_IDENT = r'(?:"[^"]+"|`[^`]+`|\[[^\]]+\]|[A-Za-z_][A-Za-z0-9_$]*)'
_CREATE_TABLE_RE = re.compile(
    r"^CREATE\s+TABLE\s+(?:IF\s+NOT\s+EXISTS\s+)?(" + _IDENT + r")\s*\((.*)\)$",
    re.IGNORECASE | re.DOTALL,
)
_CREATE_INDEX_RE = re.compile(
    r"^CREATE\s+(UNIQUE\s+)?INDEX\s+(?:IF\s+NOT\s+EXISTS\s+)?(" + _IDENT
    + r")\s+ON\s+(" + _IDENT + r")\s*\((.*)\)$",
    re.IGNORECASE | re.DOTALL,
)
_REFERENCES_RE = re.compile(
    r"^REFERENCES\s+(" + _IDENT + r")\s*(?:\((.*)\))?$", re.IGNORECASE | re.DOTALL
)
_TABLE_FK_RE = re.compile(
    r"^FOREIGN\s+KEY\s*\((.*?)\)\s*REFERENCES\s+(" + _IDENT + r")\s*\((.*)\)$",
    re.IGNORECASE | re.DOTALL,
)
_TABLE_PK_RE = re.compile(r"^PRIMARY\s+KEY\s*\((.*)\)$", re.IGNORECASE | re.DOTALL)
_TABLE_UNIQUE_RE = re.compile(r"^UNIQUE\s*\((.*)\)$", re.IGNORECASE | re.DOTALL)
_CONSTRAINT_PREFIX_RE = re.compile(r"^CONSTRAINT\s+(" + _IDENT + r")\s+(.*)$", re.IGNORECASE | re.DOTALL)
_TYPE_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*(\s*\(\s*\d+(\s*,\s*\d+)?\s*\))?(\s+[A-Za-z_][A-Za-z0-9_]*)*$")

# Parser continues in the next part.


def _lower_ident(raw: str) -> str:
    """Return the normalized (unquoted, lower-cased) identifier."""
    raw = raw.strip()
    if len(raw) >= 2 and raw[0] == raw[-1] and raw[0] in '"`':
        raw = raw[1:-1]
    elif len(raw) >= 2 and raw[0] == "[" and raw[-1] == "]":
        raw = raw[1:-1]
    return raw.lower()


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
        if ch in "\"`'":
            quote = ch
        elif ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth < 0:
                raise SchemaParseError(f"unbalanced parentheses in: {text!r}")
        elif ch == "," and depth == 0:
            parts.append("".join(current).strip())
            current = []
            continue
        current.append(ch)
    if depth != 0 or quote is not None:
        raise SchemaParseError(f"unbalanced parentheses or quotes in: {text!r}")
    tail = "".join(current).strip()
    if tail or parts:
        parts.append(tail)
    return parts


def _ident_list(text: str) -> tuple[str, ...]:
    """Parse ``a, b, c`` into normalized identifiers; reject empty lists."""
    items = [item for item in _split_top(text)]
    if not items or any(not item for item in items):
        raise SchemaParseError(f"empty column list: {text!r}")
    names = []
    for item in items:
        if not re.fullmatch(_IDENT, item):
            raise SchemaParseError(f"invalid identifier: {item!r}")
        names.append(_lower_ident(item))
    return tuple(names)


def _check_type(type_text: str) -> str:
    if not _TYPE_RE.match(type_text):
        raise SchemaParseError(f"unsupported column type: {type_text!r}")
    return " ".join(type_text.upper().split()).replace(" (", "(").replace("( ", "(").replace(" )", ")")


_COLUMN_RE = re.compile(r"^(" + _IDENT + r")\s+(.*)$", re.IGNORECASE | re.DOTALL)
_TYPE_PART_RE = re.compile(
    r"^((?:[A-Za-z_][A-Za-z0-9_]*)(?:\s*\(\s*\d+(?:\s*,\s*\d+)?\s*\))?(?:\s+[A-Za-z_][A-Za-z0-9_]*)*?)"
    r"(?=\s+(?:NOT\s+NULL|NULL|PRIMARY\s+KEY|UNIQUE|REFERENCES|DEFAULT|CHECK|COLLATE)\b|\s*$)",
    re.IGNORECASE,
)


def _parse_column(item: str) -> tuple[Column, Constraint | None]:
    """Parse one column definition; return it with an optional inline FK."""
    match = _COLUMN_RE.match(item)
    if not match:
        raise SchemaParseError(f"invalid column definition: {item!r}")
    name = _lower_ident(match.group(1))
    rest = match.group(2).strip()
    type_match = _TYPE_PART_RE.match(rest)
    if not type_match:
        raise SchemaParseError(f"missing or invalid type for column {name!r}")
    col_type = _check_type(type_match.group(1))
    tail = rest[type_match.end():].strip()

    nullable = True
    primary_key = False
    unique = False
    default: str | None = None
    fk: Constraint | None = None
    words = tail
    while words:
        if re.match(r"NOT\s+NULL\b", words, re.IGNORECASE):
            nullable = False
            words = words[re.match(r"NOT\s+NULL\b", words, re.IGNORECASE).end():]
        elif re.match(r"NULL\b", words, re.IGNORECASE):
            nullable = True
            words = words[re.match(r"NULL\b", words, re.IGNORECASE).end():]
        elif re.match(r"PRIMARY\s+KEY\b", words, re.IGNORECASE):
            primary_key = True
            nullable = False
            words = words[re.match(r"PRIMARY\s+KEY\b", words, re.IGNORECASE).end():]
        elif re.match(r"UNIQUE\b", words, re.IGNORECASE):
            unique = True
            words = words[re.match(r"UNIQUE\b", words, re.IGNORECASE).end():]
        elif re.match(r"REFERENCES\b", words, re.IGNORECASE):
            ref = _REFERENCES_RE.match(words.strip())
            if not ref or not ref.group(2):
                raise SchemaParseError(f"REFERENCES needs a target column in {item!r}")
            fk = Constraint(
                name=f"fk_{name}_{_lower_ident(ref.group(1))}",
                kind="foreign_key",
                columns=(name,),
                ref_table=_lower_ident(ref.group(1)),
                ref_columns=_ident_list(ref.group(2)),
            )
            words = ""
        elif re.match(r"DEFAULT\s+", words, re.IGNORECASE):
            m = re.match(r"DEFAULT\s+('(?:[^']|'')*'|[^\s]+)", words, re.IGNORECASE)
            if not m:
                raise SchemaParseError(f"DEFAULT needs a value in {item!r}")
            default = m.group(1)
            words = words[m.end():].lstrip()
        else:
            raise SchemaParseError(f"unsupported column clause {words!r} in {item!r}")
        words = words.lstrip()

    column = Column(
        name=name,
        type=col_type,
        nullable=nullable,
        primary_key=primary_key,
        unique=unique,
        default=default,
    )
    return column, fk


def _parse_table_constraint(item: str, table: str) -> Constraint:
    """Parse a table-level PRIMARY KEY / UNIQUE / FOREIGN KEY clause."""
    name: str | None = None
    body = item
    prefix = _CONSTRAINT_PREFIX_RE.match(item)
    if prefix:
        name = _lower_ident(prefix.group(1))
        body = prefix.group(2).strip()

    fk = _TABLE_FK_RE.match(body)
    if fk:
        ref_table = _lower_ident(fk.group(2))
        columns = _ident_list(fk.group(1))
        return Constraint(
            name=name or f"fk_{table}_{'_'.join(columns)}",
            kind="foreign_key",
            columns=columns,
            ref_table=ref_table,
            ref_columns=_ident_list(fk.group(3)),
        )
    pk = _TABLE_PK_RE.match(body)
    if pk:
        columns = _ident_list(pk.group(1))
        return Constraint(name=name or f"pk_{table}", kind="primary_key", columns=columns)
    uq = _TABLE_UNIQUE_RE.match(body)
    if uq:
        columns = _ident_list(uq.group(1))
        return Constraint(
            name=name or f"uq_{table}_{'_'.join(columns)}", kind="unique", columns=columns
        )
    raise SchemaParseError(f"unsupported table constraint: {item!r}")


def _statements(sql: str) -> list[str]:
    """Split ``sql`` on top-level semicolons, dropping ``--`` comments and blanks."""
    cleaned = "\n".join(line.split("--", 1)[0] for line in sql.splitlines())
    out: list[str] = []
    current: list[str] = []
    quote: str | None = None
    for ch in cleaned:
        if quote:
            current.append(ch)
            if ch == quote:
                quote = None
            continue
        if ch in "\"`'":
            quote = ch
        if ch == ";":
            stmt = "".join(current).strip()
            if stmt:
                out.append(stmt)
            current = []
            continue
        current.append(ch)
    if quote is not None:
        raise SchemaParseError("unterminated quoted identifier or string")
    stmt = "".join(current).strip()
    if stmt:
        out.append(stmt)
    return out


def _parse_create_table(stmt: str) -> Table:
    match = _CREATE_TABLE_RE.match(stmt)
    if not match:
        raise SchemaParseError(f"unsupported statement: {stmt[:60]!r}")
    name = _lower_ident(match.group(1))
    items = _split_top(match.group(2))
    if not items or any(not item for item in items):
        raise SchemaParseError(f"table {name!r} has an empty definition")

    columns: list[Column] = []
    constraints: list[Constraint] = []
    for item in items:
        head = item.split(None, 1)[0].upper() if item.split() else ""
        if head in ("PRIMARY", "UNIQUE", "FOREIGN", "CONSTRAINT"):
            constraints.append(_parse_table_constraint(item, name))
        else:
            column, fk = _parse_column(item)
            columns.append(column)
            if fk is not None:
                constraints.append(fk)
    if not columns:
        raise SchemaParseError(f"table {name!r} has no columns")

    # Column-level PRIMARY KEY / UNIQUE become table constraints too, so the
    # diff sees them uniformly.
    for col in columns:
        if col.primary_key:
            constraints.append(Constraint(name=f"pk_{name}", kind="primary_key", columns=(col.name,)))
        if col.unique:
            constraints.append(
                Constraint(name=f"uq_{name}_{col.name}", kind="unique", columns=(col.name,))
            )
    return Table(
        name=name,
        columns=tuple(sorted(columns, key=lambda c: c.name)),
        constraints=tuple(sorted(constraints, key=lambda c: (c.kind, c.name))),
    )


def _parse_create_index(stmt: str) -> Index:
    match = _CREATE_INDEX_RE.match(stmt)
    if not match:
        raise SchemaParseError(f"unsupported statement: {stmt[:60]!r}")
    return Index(
        name=_lower_ident(match.group(2)),
        table=_lower_ident(match.group(3)),
        columns=_ident_list(match.group(4)),
        unique=bool(match.group(1)),
    )


def validate_schema(schema: Schema) -> None:
    """Fail closed on duplicate names and dangling foreign-key targets.

    Raises :class:`SchemaValidationError` for duplicate table names, duplicate
    column names within a table, indexes on unknown tables or columns, and
    foreign keys whose referenced table or columns do not exist.
    """
    names = [tbl.name for tbl in schema.tables]
    dupes = sorted({n for n in names if names.count(n) > 1})
    if dupes:
        raise SchemaValidationError(f"duplicate table names: {', '.join(dupes)}")
    for tbl in schema.tables:
        cols = [c.name for c in tbl.columns]
        dupes = sorted({c for c in cols if cols.count(c) > 1})
        if dupes:
            raise SchemaValidationError(
                f"duplicate column names in table {tbl.name!r}: {', '.join(dupes)}"
            )
        for idx in tbl.indexes:
            missing = [c for c in idx.columns if c not in cols]
            if missing:
                raise SchemaValidationError(
                    f"index {idx.name!r} references unknown columns: {', '.join(missing)}"
                )
        for con in tbl.constraints:
            if con.kind != "foreign_key":
                continue
            target = schema.table(con.ref_table or "")
            if target is None:
                raise SchemaValidationError(
                    f"foreign key {con.name!r} in {tbl.name!r} references unknown table "
                    f"{con.ref_table!r}"
                )
            target_cols = {c.name for c in target.columns}
            missing = [c for c in con.ref_columns if c not in target_cols]
            if missing or len(con.ref_columns) != len(con.columns):
                raise SchemaValidationError(
                    f"foreign key {con.name!r} in {tbl.name!r} has invalid target columns "
                    f"{', '.join(con.ref_columns)!r} on {target.name!r}"
                )
            if any(c not in cols for c in con.columns):
                raise SchemaValidationError(
                    f"foreign key {con.name!r} uses unknown local columns in {tbl.name!r}"
                )


def parse_schema(sql: str) -> Schema:
    """Parse DDL text into a validated, normalized :class:`Schema`.

    Indexes are attached to the table they reference.  Raises
    :class:`SchemaParseError` for malformed or unsupported DDL and
    :class:`SchemaValidationError` for duplicate or dangling names.
    """
    if not isinstance(sql, str):
        raise SchemaParseError("sql must be a string")
    tables: dict[str, Table] = {}
    indexes: list[Index] = []
    for stmt in _statements(sql):
        head = stmt.split(None, 2)
        keyword = " ".join(head[:2]).upper() if head else ""
        if keyword.startswith("CREATE TABLE"):
            table = _parse_create_table(stmt)
            if table.name in tables:
                raise SchemaValidationError(f"duplicate table names: {table.name}")
            tables[table.name] = table
        elif keyword.startswith("CREATE INDEX") or keyword.startswith("CREATE UNIQUE"):
            indexes.append(_parse_create_index(stmt))
        else:
            raise SchemaParseError(f"unsupported statement: {stmt[:60]!r}")

    for idx in indexes:
        if idx.table not in tables:
            raise SchemaValidationError(f"index {idx.name!r} on unknown table {idx.table!r}")
        table = tables[idx.table]
        tables[idx.table] = Table(
            name=table.name,
            columns=table.columns,
            indexes=tuple(sorted((*table.indexes, idx), key=lambda i: i.name)),
            constraints=table.constraints,
        )

    schema = Schema(tables=tuple(sorted(tables.values(), key=lambda t: t.name)))
    validate_schema(schema)
    return schema
