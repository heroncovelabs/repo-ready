"""Structured DDL parser and normalized schema model (standard library only).

:func:`parse_schema` takes SQL DDL text (``CREATE TABLE`` and ``CREATE [UNIQUE]
INDEX`` statements) and returns a :class:`Schema` of normalized
:class:`Table` objects.  Names are lower-cased unless double-quoted, types are
upper-cased with whitespace collapsed, and all collections are sorted so the
result is deterministic.

Validation fails closed with :class:`SchemaValidationError` when a table or
column name is duplicated, when an index names an unknown table or column, or
when a foreign key targets an unknown table or column.  Malformed statements
raise :class:`SchemaParseError` (a subclass of :class:`SchemaValidationError`).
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
]


class SchemaValidationError(ValueError):
    """Raised when a parsed schema is structurally invalid."""


class SchemaParseError(SchemaValidationError):
    """Raised when a DDL statement cannot be parsed."""


@dataclass(frozen=True)
class Column:
    name: str
    type: str
    nullable: bool = True
    default: str | None = None
    primary_key: bool = False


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
    indexes: tuple[Index, ...] = ()

    def column(self, name: str) -> Column | None:
        for col in self.columns:
            if col.name == name:
                return col
        return None


@dataclass(frozen=True)
class Schema:
    tables: tuple[Table, ...] = ()

    def table(self, name: str) -> Table | None:
        for tbl in self.tables:
            if tbl.name == name:
                return tbl
        return None

    @property
    def indexes(self) -> tuple[Index, ...]:
        return tuple(sorted((ix for t in self.tables for ix in t.indexes), key=lambda i: i.name))


_IDENT_RE = re.compile(r'"((?:[^"]|"")+)"|([A-Za-z_][A-Za-z0-9_$]*)')
_CREATE_TABLE_RE = re.compile(r"^CREATE\s+(?:TEMP\s+|TEMPORARY\s+)?TABLE\s+(?:IF\s+NOT\s+EXISTS\s+)?", re.I)
_CREATE_INDEX_RE = re.compile(
    r"^CREATE\s+(UNIQUE\s+)?INDEX\s+(?:CONCURRENTLY\s+)?(?:IF\s+NOT\s+EXISTS\s+)?", re.I
)
_CONSTRAINT_START_RE = re.compile(
    r"^(CONSTRAINT\b|PRIMARY\s+KEY\b|UNIQUE\b|FOREIGN\s+KEY\b|CHECK\b)", re.I
)


def _strip_comments(sql: str) -> str:
    """Remove ``--`` and ``/* */`` comments while keeping quoted text intact."""
    out: list[str] = []
    i, n = 0, len(sql)
    while i < n:
        ch = sql[i]
        if ch in ("'", '"'):
            j = i + 1
            while j < n:
                if sql[j] == ch:
                    if j + 1 < n and sql[j + 1] == ch:
                        j += 2
                        continue
                    break
                j += 1
            out.append(sql[i : j + 1])
            i = j + 1
        elif sql.startswith("--", i):
            j = sql.find("\n", i)
            i = n if j < 0 else j
        elif sql.startswith("/*", i):
            j = sql.find("*/", i + 2)
            if j < 0:
                raise SchemaParseError("unterminated block comment")
            out.append(" ")
            i = j + 2
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def _split_statements(sql: str) -> list[str]:
    """Split on top-level semicolons, respecting quotes and parentheses."""
    parts: list[str] = []
    depth = 0
    buf: list[str] = []
    quote: str | None = None
    for ch in sql:
        if quote:
            buf.append(ch)
            if ch == quote:
                quote = None
            continue
        if ch in ("'", '"'):
            quote = ch
        elif ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth < 0:
                raise SchemaParseError("unbalanced parenthesis")
        elif ch == ";" and depth == 0:
            parts.append("".join(buf).strip())
            buf = []
            continue
        buf.append(ch)
    if quote:
        raise SchemaParseError("unterminated quoted identifier or string")
    if depth != 0:
        raise SchemaParseError("unbalanced parenthesis")
    tail = "".join(buf).strip()
    if tail:
        parts.append(tail)
    return [p for p in parts if p]


def _split_top_level(body: str) -> list[str]:
    """Split a column/constraint list on commas outside parentheses and quotes."""
    items: list[str] = []
    depth = 0
    quote: str | None = None
    buf: list[str] = []
    for ch in body:
        if quote:
            buf.append(ch)
            if ch == quote:
                quote = None
            continue
        if ch in ("'", '"'):
            quote = ch
        elif ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        elif ch == "," and depth == 0:
            items.append("".join(buf).strip())
            buf = []
            continue
        buf.append(ch)
    last = "".join(buf).strip()
    if last:
        items.append(last)
    return items


def _norm_ident(token: str) -> str:
    """Normalise one identifier: quoted names keep case, bare names fold to lower."""
    m = _IDENT_RE.fullmatch(token.strip())
    if not m:
        raise SchemaParseError(f"invalid identifier: {token!r}")
    if m.group(1) is not None:
        return m.group(1).replace('""', '"')
    return m.group(2).lower()


def _ident_list(text: str) -> tuple[str, ...]:
    """Parse ``(a, "B", c)`` or ``a, b`` into normalised identifiers."""
    inner = text.strip()
    if inner.startswith("(") and inner.endswith(")"):
        inner = inner[1:-1]
    names = [_norm_ident(p) for p in _split_top_level(inner)]
    if not names:
        raise SchemaParseError("empty identifier list")
    return tuple(names)


def _leading_ident(text: str) -> tuple[str, str]:
    """Return ``(identifier, rest)`` for the identifier at the start of ``text``."""
    text = text.lstrip()
    m = _IDENT_RE.match(text)
    if not m:
        raise SchemaParseError(f"expected identifier at: {text[:40]!r}")
    return _norm_ident(m.group(0)), text[m.end() :].lstrip()


def _norm_type(raw: str) -> str:
    return " ".join(raw.split()).upper()


_COLUMN_STOP_WORDS = (
    "NOT",
    "NULL",
    "DEFAULT",
    "PRIMARY",
    "UNIQUE",
    "REFERENCES",
    "CHECK",
    "CONSTRAINT",
    "COLLATE",
    "GENERATED",
)
_COLUMN_STOP_RE = re.compile(r"\b(" + "|".join(_COLUMN_STOP_WORDS) + r")\b", re.I)


def _parse_column(item: str) -> tuple[Column, tuple[str, ...] | None, ForeignKey | None]:
    """Parse one column definition.

    Returns the column plus optional inline primary-key/foreign-key info.
    """
    name, rest = _leading_ident(item)
    stop = _COLUMN_STOP_RE.search(rest)
    raw_type = rest[: stop.start()] if stop else rest
    tail = rest[stop.start() :] if stop else ""
    if not raw_type.strip():
        raise SchemaParseError(f"column {name!r} has no type")
    col_type = _norm_type(raw_type)
    nullable = True
    default: str | None = None
    primary = False
    fk: ForeignKey | None = None
    if re.search(r"\bNOT\s+NULL\b", tail, re.I) or re.search(r"\bPRIMARY\s+KEY\b", tail, re.I):
        nullable = False
    if re.search(r"\bPRIMARY\s+KEY\b", tail, re.I):
        primary = True
    m = re.search(r"\bDEFAULT\s+(.+?)(?=\s+(?:NOT\s+NULL|NULL|PRIMARY|UNIQUE|REFERENCES|CHECK|CONSTRAINT)\b|$)", tail, re.I)
    if m:
        default = " ".join(m.group(1).split())
    ref = re.search(r"\bREFERENCES\s+(.+)$", tail, re.I)
    if ref:
        ref_table, ref_rest = _leading_ident(ref.group(1))
        ref_cols: tuple[str, ...] = (name,)
        if ref_rest.startswith("("):
            ref_cols = _ident_list(ref_rest.split(")")[0] + ")")
        fk = ForeignKey((name,), ref_table, ref_cols)
    column = Column(name=name, type=col_type, nullable=nullable, default=default, primary_key=primary)
    return column, ((name,) if primary else None), fk


def _parse_create_table(stmt: str) -> Table:
    m = _CREATE_TABLE_RE.match(stmt)
    if not m:
        raise SchemaParseError(f"not a CREATE TABLE statement: {stmt[:60]!r}")
    name, rest = _leading_ident(stmt[m.end() :])
    if not rest.startswith("("):
        raise SchemaParseError(f"expected '(' after table {name!r}")
    if not rest.endswith(")"):
        raise SchemaParseError(f"expected ')' closing table {name!r}")
    body = rest[1:-1]
    items = _split_top_level(body)
    if not items:
        raise SchemaParseError(f"table {name!r} has no columns")

    columns: list[Column] = []
    primary_key: tuple[str, ...] = ()
    uniques: list[tuple[str, ...]] = []
    fks: list[ForeignKey] = []
    for item in items:
        if _CONSTRAINT_START_RE.match(item):
            cname_match = re.match(r"^CONSTRAINT\s+", item, re.I)
            body_item = item
            if cname_match:
                _, body_item = _leading_ident(item[cname_match.end() :])
            pk = re.match(r"^PRIMARY\s+KEY\s*(\(.*\))", body_item, re.I | re.S)
            uq = re.match(r"^UNIQUE\s*(\(.*\))", body_item, re.I | re.S)
            fk = re.match(
                r"^FOREIGN\s+KEY\s*(\(.*?\))\s*REFERENCES\s+(.+?)\s*(\(.*\))?\s*$", body_item, re.I | re.S
            )
            if pk:
                if primary_key:
                    raise SchemaParseError(f"table {name!r} declares more than one primary key")
                primary_key = _ident_list(pk.group(1))
            elif uq:
                uniques.append(_ident_list(uq.group(1)))
            elif fk:
                ref_table, _ = _leading_ident(fk.group(2))
                ref_cols = _ident_list(fk.group(3)) if fk.group(3) else ()
                fks.append(ForeignKey(_ident_list(fk.group(1)), ref_table, ref_cols))
            elif re.match(r"^CHECK\b", body_item, re.I) or re.match(r"^CONSTRAINT\b", body_item, re.I):
                continue
            else:
                raise SchemaParseError(f"unsupported table constraint in {name!r}: {item[:60]!r}")
            continue
        col, col_pk, col_fk = _parse_column(item)
        columns.append(col)
        if col_pk:
            if primary_key:
                raise SchemaParseError(f"table {name!r} declares more than one primary key")
            primary_key = col_pk
        if col_fk:
            fks.append(col_fk)
    if not columns:
        raise SchemaParseError(f"table {name!r} has no columns")
    if primary_key:
        columns = [
            Column(c.name, c.type, False if c.name in primary_key else c.nullable, c.default, c.name in primary_key)
            for c in columns
        ]
    return Table(
        name=name,
        columns=tuple(columns),
        primary_key=primary_key,
        unique_constraints=tuple(sorted(set(uniques))),
        foreign_keys=tuple(sorted(fks, key=lambda f: (f.columns, f.ref_table, f.ref_columns))),
    )


def _parse_create_index(stmt: str) -> tuple[str, str, tuple[str, ...], bool]:
    m = _CREATE_INDEX_RE.match(stmt)
    if not m:
        raise SchemaParseError(f"not a CREATE INDEX statement: {stmt[:60]!r}")
    unique = m.group(1) is not None
    name, rest = _leading_ident(stmt[m.end() :])
    on = re.match(r"^ON\s+(?:ONLY\s+)?", rest, re.I)
    if not on:
        raise SchemaParseError(f"expected ON in index {name!r}")
    table, rest = _leading_ident(rest[on.end() :])
    if not rest.startswith("("):
        raise SchemaParseError(f"expected '(' in index {name!r}")
    close = rest.rfind(")")
    if close < 0 or rest[close + 1 :].strip():
        raise SchemaParseError(f"malformed column list in index {name!r}")
    columns = []
    for part in _split_top_level(rest[1:close]):
        col_name = re.split(r"\s+", part.strip(), maxsplit=1)[0]
        columns.append(_norm_ident(col_name))
    if not columns:
        raise SchemaParseError(f"index {name!r} has no columns")
    return name, table, tuple(columns), unique


def parse_schema(sql: str) -> Schema:
    """Parse DDL text into a normalized :class:`Schema`.

    Raises:
        TypeError: When ``sql`` is not a string.
        SchemaParseError: When a statement is malformed or unsupported.
        SchemaValidationError: On duplicate table/column/index names, indexes
            on unknown tables or columns, or foreign keys to unknown targets.
    """
    if not isinstance(sql, str):
        raise TypeError(f"sql must be a str, got {type(sql).__name__}")
    statements = _split_statements(_strip_comments(sql))
    tables: dict[str, Table] = {}
    indexes: list[Index] = []
    index_names: set[str] = set()
    for stmt in statements:
        if _CREATE_TABLE_RE.match(stmt):
            table = _parse_create_table(stmt)
            if table.name in tables:
                raise SchemaValidationError(f"duplicate table name: {table.name!r}")
            seen: set[str] = set()
            for col in table.columns:
                if col.name in seen:
                    raise SchemaValidationError(f"duplicate column name {col.name!r} in table {table.name!r}")
                seen.add(col.name)
            tables[table.name] = table
        elif _CREATE_INDEX_RE.match(stmt):
            iname, itable, icols, unique = _parse_create_index(stmt)
            if iname in index_names:
                raise SchemaValidationError(f"duplicate index name: {iname!r}")
            index_names.add(iname)
            indexes.append(Index(iname, itable, icols, unique))
        else:
            raise SchemaParseError(f"unsupported statement: {stmt[:60]!r}")

    for ix in indexes:
        if ix.table not in tables:
            raise SchemaValidationError(f"index {ix.name!r} references unknown table {ix.table!r}")
        for col in ix.columns:
            if tables[ix.table].column(col) is None:
                raise SchemaValidationError(f"index {ix.name!r} references unknown column {col!r}")

    for tbl in tables.values():
        for fk in tbl.foreign_keys:
            target = tables.get(fk.ref_table)
            if target is None:
                raise SchemaValidationError(
                    f"foreign key on {tbl.name!r} references unknown table {fk.ref_table!r}"
                )
            for col in fk.columns:
                if tbl.column(col) is None:
                    raise SchemaValidationError(f"foreign key on {tbl.name!r} uses unknown column {col!r}")
            for col in fk.ref_columns:
                if target.column(col) is None:
                    raise SchemaValidationError(
                        f"foreign key on {tbl.name!r} references unknown column {fk.ref_table}.{col!r}"
                    )

    by_table: dict[str, list[Index]] = {}
    for ix in indexes:
        by_table.setdefault(ix.table, []).append(ix)
    final = []
    for name in sorted(tables):
        tbl = tables[name]
        final.append(
            Table(
                name=tbl.name,
                columns=tbl.columns,
                primary_key=tbl.primary_key,
                unique_constraints=tbl.unique_constraints,
                foreign_keys=tbl.foreign_keys,
                indexes=tuple(sorted(by_table.get(name, []), key=lambda i: i.name)),
            )
        )
    return Schema(tables=tuple(final))
