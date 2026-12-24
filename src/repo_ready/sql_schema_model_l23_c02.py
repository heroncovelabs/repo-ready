"""Parse SQL DDL into a normalized, validated table/column/index/constraint model.

``parse_schema`` reads ``CREATE TABLE`` and ``CREATE [UNIQUE] INDEX``
statements (standard library only) and returns a :class:`Schema`:

- identifiers are case-folded (unquoted names become lower case, quoted names
  keep their spelling), qualified names keep their ``schema.`` prefix;
- column types are upper-cased with whitespace collapsed and common aliases
  folded (``INT`` -> ``INTEGER``, ``BOOL`` -> ``BOOLEAN``, ...);
- inline column constraints (``PRIMARY KEY``, ``UNIQUE``, ``REFERENCES``,
  ``CHECK``) become table constraints, and unnamed constraints receive
  deterministic generated names (``<table>_pkey``, ``<table>_<cols>_key``,
  ``<table>_<cols>_fkey``, ``<table>_check``);
- primary-key columns are always ``NOT NULL``;
- tables, indexes and constraints are sorted by name, columns keep their
  declared order, so the model depends only on the DDL's meaning.

The model fails closed: anything the parser does not understand raises
:class:`DDLParseError`, and :func:`build_schema` raises
:class:`SchemaValidationError` (with a machine-readable ``code``) for
duplicate table, column, index or constraint names, indexes or constraints
over unknown columns, and foreign keys whose target table or columns do not
exist.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, replace

PRIMARY_KEY = "primary_key"
UNIQUE = "unique"
FOREIGN_KEY = "foreign_key"
CHECK = "check"
CONSTRAINT_KINDS = (PRIMARY_KEY, UNIQUE, FOREIGN_KEY, CHECK)

# Validation error codes.
PARSE_ERROR = "parse_error"
DUPLICATE_TABLE = "duplicate_table"
DUPLICATE_COLUMN = "duplicate_column"
DUPLICATE_INDEX = "duplicate_index"
DUPLICATE_CONSTRAINT = "duplicate_constraint"
DUPLICATE_PRIMARY_KEY = "duplicate_primary_key"
UNKNOWN_TABLE = "unknown_table"
UNKNOWN_COLUMN = "unknown_column"
INVALID_FOREIGN_KEY = "invalid_foreign_key"
EMPTY_TABLE = "empty_table"


class SchemaValidationError(ValueError):
    """A schema definition is malformed or inconsistent.

    ``code`` is one of the module's error-code constants, ``table`` the table
    concerned (if any) and ``detail`` a human-readable explanation.
    """

    def __init__(self, code: str, detail: str, table: str | None = None) -> None:
        self.code = code
        self.detail = detail
        self.table = table
        prefix = f"{code}: "
        where = f" (table {table})" if table else ""
        super().__init__(f"{prefix}{detail}{where}")


class DDLParseError(SchemaValidationError):
    """The DDL text could not be parsed."""

    def __init__(self, detail: str, table: str | None = None) -> None:
        super().__init__(PARSE_ERROR, detail, table)


@dataclass(frozen=True)
class Column:
    """One table column; ``default`` is the normalized default expression."""

    name: str
    data_type: str
    nullable: bool = True
    default: str | None = None

    def to_sql(self) -> str:
        parts = [quote_ident(self.name), self.data_type]
        if self.default is not None:
            parts.append(f"DEFAULT {self.default}")
        if not self.nullable:
            parts.append("NOT NULL")
        return " ".join(parts)


@dataclass(frozen=True)
class Constraint:
    """A table-level constraint (primary key, unique, foreign key or check)."""

    name: str
    kind: str
    columns: tuple[str, ...] = ()
    ref_table: str | None = None
    ref_columns: tuple[str, ...] = ()
    expression: str | None = None
    on_delete: str | None = None
    on_update: str | None = None

    def definition_sql(self) -> str:
        """The constraint body, without the ``CONSTRAINT name`` prefix."""
        cols = ", ".join(quote_ident(c) for c in self.columns)
        if self.kind == PRIMARY_KEY:
            return f"PRIMARY KEY ({cols})"
        if self.kind == UNIQUE:
            return f"UNIQUE ({cols})"
        if self.kind == CHECK:
            return f"CHECK ({self.expression})"
        refs = ", ".join(quote_ident(c) for c in self.ref_columns)
        sql = f"FOREIGN KEY ({cols}) REFERENCES {quote_ident(self.ref_table or '')} ({refs})"
        if self.on_delete:
            sql += f" ON DELETE {self.on_delete}"
        if self.on_update:
            sql += f" ON UPDATE {self.on_update}"
        return sql

    def to_sql(self) -> str:
        return f"CONSTRAINT {quote_ident(self.name)} {self.definition_sql()}"


@dataclass(frozen=True)
class Index:
    """A ``CREATE INDEX``; ``columns`` entries may carry a ``DESC`` suffix."""

    name: str
    table: str
    columns: tuple[str, ...]
    unique: bool = False
    method: str | None = None
    where: str | None = None

    @property
    def column_names(self) -> tuple[str, ...]:
        return tuple(_index_column_name(c) for c in self.columns)

    def to_sql(self) -> str:
        unique = "UNIQUE " if self.unique else ""
        using = f" USING {self.method}" if self.method else ""
        cols = ", ".join(_render_index_column(c) for c in self.columns)
        where = f" WHERE {self.where}" if self.where else ""
        return (
            f"CREATE {unique}INDEX {quote_ident(self.name)} ON "
            f"{quote_ident(self.table)}{using} ({cols}){where};"
        )


@dataclass(frozen=True)
class Table:
    """A table: columns in declared order, constraints sorted by name."""

    name: str
    columns: tuple[Column, ...]
    constraints: tuple[Constraint, ...] = ()

    @property
    def column_names(self) -> tuple[str, ...]:
        return tuple(c.name for c in self.columns)

    def column(self, name: str) -> Column | None:
        for col in self.columns:
            if col.name == name:
                return col
        return None

    def constraint(self, name: str) -> Constraint | None:
        for con in self.constraints:
            if con.name == name:
                return con
        return None

    @property
    def primary_key(self) -> Constraint | None:
        for con in self.constraints:
            if con.kind == PRIMARY_KEY:
                return con
        return None

    @property
    def foreign_keys(self) -> tuple[Constraint, ...]:
        return tuple(c for c in self.constraints if c.kind == FOREIGN_KEY)

    def to_sql(self, include_foreign_keys: bool = True) -> str:
        parts = [c.to_sql() for c in self.columns]
        parts.extend(
            c.to_sql()
            for c in self.constraints
            if include_foreign_keys or c.kind != FOREIGN_KEY
        )
        return f"CREATE TABLE {quote_ident(self.name)} ({', '.join(parts)});"


@dataclass(frozen=True)
class Schema:
    """A validated set of tables and indexes, both sorted by name."""

    tables: tuple[Table, ...] = ()
    indexes: tuple[Index, ...] = ()

    @property
    def table_names(self) -> tuple[str, ...]:
        return tuple(t.name for t in self.tables)

    def table(self, name: str) -> Table | None:
        for tbl in self.tables:
            if tbl.name == name:
                return tbl
        return None

    def index(self, name: str) -> Index | None:
        for idx in self.indexes:
            if idx.name == name:
                return idx
        return None

    def indexes_for(self, table: str) -> tuple[Index, ...]:
        return tuple(i for i in self.indexes if i.table == table)

    def to_sql(self) -> str:
        """Canonical DDL for the schema (re-parses to an equal ``Schema``)."""
        lines = [t.to_sql() for t in self.tables]
        lines.extend(i.to_sql() for i in self.indexes)
        return "\n".join(lines)


# --------------------------------------------------------------------------
# Identifier helpers

_PLAIN_IDENT = re.compile(r"^[a-z_][a-z0-9_$]*$")


def quote_ident(name: str) -> str:
    """Render a normalized (possibly qualified) name, quoting where needed."""
    return ".".join(
        part if _PLAIN_IDENT.match(part) else '"' + part.replace('"', '""') + '"'
        for part in name.split(".")
    )


def _index_column_name(entry: str) -> str:
    return entry[:-5] if entry.endswith(" DESC") else entry


def _render_index_column(entry: str) -> str:
    if entry.endswith(" DESC"):
        return f"{quote_ident(entry[:-5])} DESC"
    return quote_ident(entry)


# --------------------------------------------------------------------------
# Tokenizer

_TOKEN_RE = re.compile(
    r"""
    (?P<ws>\s+)
  | (?P<line_comment>--[^\n]*)
  | (?P<block_comment>/\*.*?\*/)
  | (?P<string>'(?:[^']|'')*')
  | (?P<qident>"(?:[^"]|"")+"|`[^`]+`|\[[^\]]+\])
  | (?P<number>\d+(?:\.\d+)?)
  | (?P<ident>[A-Za-z_][A-Za-z0-9_$]*)
  | (?P<punct>[(),;.])
  | (?P<op>::|<=|>=|<>|!=|\|\||[<>=+\-*/%])
    """,
    re.VERBOSE | re.DOTALL,
)


@dataclass(frozen=True)
class _Token:
    kind: str
    value: str

    @property
    def upper(self) -> str:
        return self.value.upper() if self.kind == "ident" else ""

    def is_punct(self, value: str) -> bool:
        return self.kind == "punct" and self.value == value


def _tokenize(text: str) -> list[_Token]:
    tokens: list[_Token] = []
    pos = 0
    while pos < len(text):
        match = _TOKEN_RE.match(text, pos)
        if match is None:
            snippet = text[pos : pos + 20]
            raise DDLParseError(f"unexpected character at offset {pos}: {snippet!r}")
        kind = match.lastgroup or ""
        pos = match.end()
        if kind in ("ws", "line_comment", "block_comment"):
            continue
        tokens.append(_Token(kind, match.group()))
    return tokens


def _split_statements(tokens: list[_Token]) -> list[list[_Token]]:
    statements: list[list[_Token]] = []
    current: list[_Token] = []
    for tok in tokens:
        if tok.is_punct(";"):
            if current:
                statements.append(current)
            current = []
        else:
            current.append(tok)
    if current:
        statements.append(current)
    return statements


_EXPR_KEYWORDS = frozenset(
    {
        "AND", "OR", "NOT", "IN", "IS", "NULL", "TRUE", "FALSE", "BETWEEN",
        "LIKE", "ILIKE", "CASE", "WHEN", "THEN", "ELSE", "END", "CURRENT_TIMESTAMP",
        "CURRENT_DATE", "CURRENT_TIME", "LOCALTIMESTAMP", "ANY", "ALL", "EXISTS",
    }
)


def _render_tokens(tokens: list[_Token]) -> str:
    """Join expression tokens into a canonical, whitespace-normalized string."""
    out = ""
    prev: _Token | None = None
    for tok in tokens:
        if tok.kind == "ident":
            text = tok.upper if tok.upper in _EXPR_KEYWORDS else tok.value.lower()
        elif tok.kind == "qident":
            text = quote_ident(_unquote(tok.value))
        else:
            text = tok.value
        if prev is None:
            out = text
        else:
            no_space = (
                tok.is_punct(")")
                or tok.is_punct(",")
                or tok.is_punct(".")
                or prev.is_punct("(")
                or prev.is_punct(".")
                or (tok.value == "::" or prev.value == "::")
                or (
                    tok.is_punct("(")
                    and prev.kind in ("ident", "qident")
                    and prev.upper not in _EXPR_KEYWORDS
                )
            )
            out += text if no_space else " " + text
        prev = tok
    return out


def _unquote(raw: str) -> str:
    if raw.startswith('"'):
        return raw[1:-1].replace('""', '"')
    return raw[1:-1]


# --------------------------------------------------------------------------
# Type normalization

_TYPE_ALIASES = {
    "INT": "INTEGER",
    "INT4": "INTEGER",
    "INT8": "BIGINT",
    "INT2": "SMALLINT",
    "SERIAL4": "SERIAL",
    "SERIAL8": "BIGSERIAL",
    "BOOL": "BOOLEAN",
    "FLOAT4": "REAL",
    "FLOAT8": "DOUBLE PRECISION",
    "CHARACTER VARYING": "VARCHAR",
    "CHARACTER": "CHAR",
    "DECIMAL": "NUMERIC",
    "TIMESTAMP WITHOUT TIME ZONE": "TIMESTAMP",
    "TIMESTAMP WITH TIME ZONE": "TIMESTAMPTZ",
}


def normalize_type(text: str) -> str:
    """Canonical spelling of a SQL type: ``varchar ( 255 )`` -> ``VARCHAR(255)``."""
    collapsed = re.sub(r"\s+", " ", text.strip()).upper()
    collapsed = re.sub(r"\s*\(\s*", "(", collapsed)
    collapsed = re.sub(r"\s*\)", ")", collapsed)
    collapsed = re.sub(r"\s*,\s*", ",", collapsed)
    match = re.match(r"^([A-Z_][A-Z0-9_ ]*?)(\(.*\))?(\[\])?$", collapsed)
    if not match:
        return collapsed
    base, args, array = match.group(1).strip(), match.group(2) or "", match.group(3) or ""
    base = _TYPE_ALIASES.get(base, base)
    return f"{base}{args}{array}"


# --------------------------------------------------------------------------
# Parser

_COLUMN_CONSTRAINT_STARTS = frozenset(
    {"CONSTRAINT", "NOT", "NULL", "PRIMARY", "UNIQUE", "DEFAULT", "REFERENCES", "CHECK"}
)
# Column options the parser does not model: they end the type and are rejected.
_UNSUPPORTED_COLUMN_OPTIONS = frozenset(
    {"COLLATE", "GENERATED", "AS", "IDENTITY", "AUTO_INCREMENT", "ON", "COMMENT"}
)
_FK_ACTIONS = ("CASCADE", "RESTRICT", "SET NULL", "SET DEFAULT", "NO ACTION")


@dataclass
class _RawConstraint:
    name: str | None
    kind: str
    columns: tuple[str, ...] = ()
    ref_table: str | None = None
    ref_columns: tuple[str, ...] = ()
    expression: str | None = None
    on_delete: str | None = None
    on_update: str | None = None


class _Parser:
    def __init__(self, tokens: list[_Token], table: str | None = None) -> None:
        self.tokens = tokens
        self.pos = 0
        self.table = table

    # -- primitives
    def error(self, detail: str) -> DDLParseError:
        return DDLParseError(detail, self.table)

    def peek(self, offset: int = 0) -> _Token | None:
        idx = self.pos + offset
        return self.tokens[idx] if idx < len(self.tokens) else None

    def at_end(self) -> bool:
        return self.pos >= len(self.tokens)

    def next(self) -> _Token:
        tok = self.peek()
        if tok is None:
            raise self.error("unexpected end of statement")
        self.pos += 1
        return tok

    def peek_kw(self, *words: str) -> bool:
        for offset, word in enumerate(words):
            tok = self.peek(offset)
            if tok is None or tok.upper != word:
                return False
        return True

    def accept_kw(self, *words: str) -> bool:
        if self.peek_kw(*words):
            self.pos += len(words)
            return True
        return False

    def expect_kw(self, *words: str) -> None:
        if not self.accept_kw(*words):
            found = self.peek()
            raise self.error(f"expected {' '.join(words)}, found {found.value if found else 'end'!r}")

    def accept_punct(self, value: str) -> bool:
        tok = self.peek()
        if tok is not None and tok.is_punct(value):
            self.pos += 1
            return True
        return False

    def expect_punct(self, value: str) -> None:
        if not self.accept_punct(value):
            found = self.peek()
            raise self.error(f"expected {value!r}, found {found.value if found else 'end'!r}")

    def expect_end(self) -> None:
        if not self.at_end():
            raise self.error(f"unexpected trailing token {self.next().value!r}")

    def ident(self) -> str:
        tok = self.next()
        if tok.kind == "ident":
            return tok.value.lower()
        if tok.kind == "qident":
            name = _unquote(tok.value)
            return name
        raise self.error(f"expected identifier, found {tok.value!r}")

    def qualified_name(self) -> str:
        parts = [self.ident()]
        while self.accept_punct("."):
            parts.append(self.ident())
        return ".".join(parts)

    def ident_list(self) -> tuple[str, ...]:
        self.expect_punct("(")
        names = [self.ident()]
        while self.accept_punct(","):
            names.append(self.ident())
        self.expect_punct(")")
        return tuple(names)

    def balanced(self) -> list[_Token]:
        """Consume ``( ... )`` and return the inner tokens."""
        self.expect_punct("(")
        depth = 1
        inner: list[_Token] = []
        while True:
            tok = self.next()
            if tok.is_punct("("):
                depth += 1
            elif tok.is_punct(")"):
                depth -= 1
                if depth == 0:
                    return inner
            inner.append(tok)

    # -- statements
    def statement(self, schema: "_Builder") -> None:
        self.expect_kw("CREATE")
        if self.accept_kw("TABLE"):
            schema.add_table(self.create_table())
        elif self.peek_kw("UNIQUE", "INDEX") or self.peek_kw("INDEX"):
            schema.add_index(self.create_index())
        else:
            found = self.peek()
            raise self.error(f"unsupported statement: CREATE {found.value if found else ''}".strip())

    def create_table(self) -> tuple[str, list[Column], list[_RawConstraint]]:
        self.accept_kw("IF", "NOT", "EXISTS")
        name = self.qualified_name()
        self.table = name
        body = self.balanced()
        self.expect_end()
        columns: list[Column] = []
        constraints: list[_RawConstraint] = []
        for element in _split_top_level(body):
            if not element:
                raise self.error("empty table element")
            sub = _Parser(element, name)
            first = element[0].upper
            if first in ("CONSTRAINT", "PRIMARY", "UNIQUE", "FOREIGN", "CHECK"):
                constraints.append(sub.table_constraint())
            else:
                column, inline = sub.column_definition()
                columns.append(column)
                constraints.extend(inline)
            sub.expect_end()
        return name, columns, constraints

    def table_constraint(self) -> _RawConstraint:
        name = self.ident() if self.accept_kw("CONSTRAINT") else None
        if self.accept_kw("PRIMARY", "KEY"):
            return _RawConstraint(name, PRIMARY_KEY, self.ident_list())
        if self.accept_kw("UNIQUE"):
            return _RawConstraint(name, UNIQUE, self.ident_list())
        if self.accept_kw("CHECK"):
            return _RawConstraint(name, CHECK, expression=self.check_expression())
        if self.accept_kw("FOREIGN", "KEY"):
            columns = self.ident_list()
            return self.references(name, columns)
        found = self.peek()
        raise self.error(f"unsupported table constraint near {found.value if found else 'end'!r}")

    def check_expression(self) -> str:
        inner = self.balanced()
        if not inner:
            raise self.error("empty CHECK expression")
        return _render_tokens(inner)

    def references(self, name: str | None, columns: tuple[str, ...]) -> _RawConstraint:
        self.expect_kw("REFERENCES")
        ref_table = self.qualified_name()
        ref_columns: tuple[str, ...] = ()
        tok = self.peek()
        if tok is not None and tok.is_punct("("):
            ref_columns = self.ident_list()
        on_delete = on_update = None
        while self.accept_kw("ON"):
            if self.accept_kw("DELETE"):
                on_delete = self.fk_action()
            elif self.accept_kw("UPDATE"):
                on_update = self.fk_action()
            else:
                raise self.error("expected DELETE or UPDATE after ON")
        return _RawConstraint(
            name, FOREIGN_KEY, columns, ref_table, ref_columns,
            on_delete=on_delete, on_update=on_update,
        )

    def fk_action(self) -> str:
        for action in _FK_ACTIONS:
            if self.accept_kw(*action.split()):
                return action
        raise self.error("unsupported foreign key action")

    def column_definition(self) -> tuple[Column, list[_RawConstraint]]:
        name = self.ident()
        type_tokens: list[_Token] = []
        depth = 0
        while not self.at_end():
            tok = self.peek()
            assert tok is not None
            if depth == 0 and (
                tok.upper in _COLUMN_CONSTRAINT_STARTS
                or tok.upper in _UNSUPPORTED_COLUMN_OPTIONS
                or tok.upper == "AUTOINCREMENT"
            ):
                break
            if tok.is_punct("("):
                depth += 1
            elif tok.is_punct(")"):
                depth -= 1
            elif depth == 0 and tok.kind != "ident":
                raise self.error(f"unexpected {tok.value!r} in type of column {name!r}")
            type_tokens.append(self.next())
        if not type_tokens:
            raise self.error(f"column {name!r} has no type")
        data_type = normalize_type(" ".join(t.value for t in type_tokens))

        nullable = True
        default: str | None = None
        inline: list[_RawConstraint] = []
        con_name: str | None = None
        while not self.at_end():
            if self.accept_kw("CONSTRAINT"):
                con_name = self.ident()
                continue
            if self.accept_kw("NOT", "NULL"):
                nullable = False
            elif self.accept_kw("NULL"):
                nullable = True
            elif self.accept_kw("PRIMARY", "KEY"):
                self.accept_kw("ASC") or self.accept_kw("DESC")
                inline.append(_RawConstraint(con_name, PRIMARY_KEY, (name,)))
                nullable = False
            elif self.accept_kw("AUTOINCREMENT"):
                pass
            elif self.accept_kw("UNIQUE"):
                inline.append(_RawConstraint(con_name, UNIQUE, (name,)))
            elif self.accept_kw("CHECK"):
                inline.append(_RawConstraint(con_name, CHECK, expression=self.check_expression()))
            elif self.peek_kw("REFERENCES"):
                inline.append(self.references(con_name, (name,)))
            elif self.accept_kw("DEFAULT"):
                default = self.default_expression()
            else:
                raise self.error(f"unsupported column option {self.next().value!r} on {name!r}")
            con_name = None
        if con_name is not None:
            raise self.error(f"CONSTRAINT {con_name!r} without a definition")
        return Column(name, data_type, nullable, default), inline

    def default_expression(self) -> str:
        tokens: list[_Token] = []
        depth = 0
        while not self.at_end():
            tok = self.peek()
            assert tok is not None
            stops = _COLUMN_CONSTRAINT_STARTS | _UNSUPPORTED_COLUMN_OPTIONS | {"AUTOINCREMENT"}
            if depth == 0 and tok.upper in stops:
                if not (tok.upper == "NULL" and not tokens):
                    break
            if tok.is_punct("("):
                depth += 1
            elif tok.is_punct(")"):
                depth -= 1
            tokens.append(self.next())
        if not tokens:
            raise self.error("DEFAULT without an expression")
        return _render_tokens(tokens)

    def create_index(self) -> Index:
        unique = self.accept_kw("UNIQUE")
        self.expect_kw("INDEX")
        self.accept_kw("CONCURRENTLY")
        self.accept_kw("IF", "NOT", "EXISTS")
        tok = self.peek()
        if tok is None or tok.upper == "ON":
            raise self.error("CREATE INDEX requires an index name")
        name = self.qualified_name()
        self.expect_kw("ON")
        table = self.qualified_name()
        self.table = table
        method = self.ident() if self.accept_kw("USING") else None
        self.expect_punct("(")
        columns: list[str] = []
        while True:
            col = self.ident()
            if self.accept_kw("DESC"):
                col += " DESC"
            else:
                self.accept_kw("ASC")
            columns.append(col)
            if self.accept_punct(")"):
                break
            self.expect_punct(",")
        where = None
        if self.accept_kw("WHERE"):
            rest = self.tokens[self.pos :]
            if not rest:
                raise self.error("WHERE without a predicate")
            where = _render_tokens(rest)
            self.pos = len(self.tokens)
        self.expect_end()
        return Index(name, table, tuple(columns), unique, method, where)


def _split_top_level(tokens: list[_Token]) -> list[list[_Token]]:
    parts: list[list[_Token]] = [[]]
    depth = 0
    for tok in tokens:
        if tok.is_punct("("):
            depth += 1
        elif tok.is_punct(")"):
            depth -= 1
        if depth == 0 and tok.is_punct(","):
            parts.append([])
        else:
            parts[-1].append(tok)
    return parts


class _Builder:
    def __init__(self) -> None:
        self.tables: list[tuple[str, list[Column], list[_RawConstraint]]] = []
        self.indexes: list[Index] = []

    def add_table(self, table: tuple[str, list[Column], list[_RawConstraint]]) -> None:
        self.tables.append(table)

    def add_index(self, index: Index) -> None:
        self.indexes.append(index)


# --------------------------------------------------------------------------
# Construction and validation


def _generated_name(table: str, raw: _RawConstraint, taken: set[str]) -> str:
    base = table.replace(".", "_")
    cols = "_".join(raw.columns)
    if raw.kind == PRIMARY_KEY:
        candidate = f"{base}_pkey"
    elif raw.kind == UNIQUE:
        candidate = f"{base}_{cols}_key"
    elif raw.kind == FOREIGN_KEY:
        candidate = f"{base}_{cols}_fkey"
    else:
        candidate = f"{base}_check"
    name, n = candidate, 1
    while name in taken:
        name = f"{candidate}{n}"
        n += 1
    return name


def _make_table(
    name: str, columns: Iterable[Column], raw_constraints: Iterable[_RawConstraint]
) -> Table:
    columns = list(columns)
    raws = list(raw_constraints)
    if not columns:
        raise SchemaValidationError(EMPTY_TABLE, "table has no columns", name)
    seen: set[str] = set()
    for col in columns:
        if col.name in seen:
            raise SchemaValidationError(DUPLICATE_COLUMN, f"column {col.name!r} defined twice", name)
        seen.add(col.name)

    taken = {r.name for r in raws if r.name}
    constraints: list[Constraint] = []
    names: set[str] = set()
    pk_count = 0
    for raw in raws:
        if raw.kind == PRIMARY_KEY:
            pk_count += 1
        cname = raw.name or _generated_name(name, raw, taken | names)
        if cname in names:
            raise SchemaValidationError(DUPLICATE_CONSTRAINT, f"constraint {cname!r} defined twice", name)
        names.add(cname)
        constraints.append(
            Constraint(
                cname, raw.kind, raw.columns, raw.ref_table, raw.ref_columns,
                raw.expression, raw.on_delete, raw.on_update,
            )
        )
    if pk_count > 1:
        raise SchemaValidationError(DUPLICATE_PRIMARY_KEY, "more than one primary key", name)

    for con in constraints:
        if len(set(con.columns)) != len(con.columns):
            raise SchemaValidationError(
                DUPLICATE_COLUMN, f"constraint {con.name!r} repeats a column", name
            )
        for col in con.columns:
            if col not in seen:
                raise SchemaValidationError(
                    UNKNOWN_COLUMN, f"constraint {con.name!r} references unknown column {col!r}", name
                )
    pk = next((c for c in constraints if c.kind == PRIMARY_KEY), None)
    if pk is not None:
        columns = [replace(c, nullable=False) if c.name in pk.columns else c for c in columns]
    return Table(name, tuple(columns), tuple(sorted(constraints, key=lambda c: c.name)))


def build_schema(tables: Iterable[Table], indexes: Iterable[Index] = ()) -> Schema:
    """Validate ``tables`` and ``indexes`` and return a normalized :class:`Schema`.

    Foreign keys without explicit target columns are resolved to the target
    table's primary key.  Raises :class:`SchemaValidationError` on any
    inconsistency.
    """
    by_name: dict[str, Table] = {}
    for tbl in tables:
        if tbl.name in by_name:
            raise SchemaValidationError(DUPLICATE_TABLE, f"table {tbl.name!r} defined twice", tbl.name)
        # Re-run table-level validation for hand-built tables.
        raws = [
            _RawConstraint(c.name, c.kind, c.columns, c.ref_table, c.ref_columns,
                           c.expression, c.on_delete, c.on_update)
            for c in tbl.constraints
        ]
        by_name[tbl.name] = _make_table(tbl.name, tbl.columns, raws)

    for name in list(by_name):
        tbl = by_name[name]
        resolved: list[Constraint] = []
        for con in tbl.constraints:
            if con.kind == FOREIGN_KEY:
                con = _resolve_foreign_key(tbl, con, by_name)
            resolved.append(con)
        by_name[name] = replace(tbl, constraints=tuple(resolved))

    index_names: set[str] = set()
    checked: list[Index] = []
    for idx in indexes:
        if idx.name in index_names:
            raise SchemaValidationError(DUPLICATE_INDEX, f"index {idx.name!r} defined twice", idx.table)
        index_names.add(idx.name)
        target = by_name.get(idx.table)
        if target is None:
            raise SchemaValidationError(
                UNKNOWN_TABLE, f"index {idx.name!r} is on unknown table {idx.table!r}", idx.table
            )
        cols = idx.column_names
        if not cols:
            raise SchemaValidationError(UNKNOWN_COLUMN, f"index {idx.name!r} has no columns", idx.table)
        if len(set(cols)) != len(cols):
            raise SchemaValidationError(
                DUPLICATE_COLUMN, f"index {idx.name!r} repeats a column", idx.table
            )
        for col in cols:
            if target.column(col) is None:
                raise SchemaValidationError(
                    UNKNOWN_COLUMN, f"index {idx.name!r} references unknown column {col!r}", idx.table
                )
        checked.append(idx)

    return Schema(
        tuple(by_name[n] for n in sorted(by_name)),
        tuple(sorted(checked, key=lambda i: i.name)),
    )


def _resolve_foreign_key(table: Table, con: Constraint, tables: dict[str, Table]) -> Constraint:
    target = tables.get(con.ref_table or "")
    if target is None:
        raise SchemaValidationError(
            INVALID_FOREIGN_KEY,
            f"foreign key {con.name!r} references unknown table {con.ref_table!r}",
            table.name,
        )
    ref_columns = con.ref_columns
    if not ref_columns:
        pk = target.primary_key
        if pk is None:
            raise SchemaValidationError(
                INVALID_FOREIGN_KEY,
                f"foreign key {con.name!r} omits target columns but {target.name!r} has no primary key",
                table.name,
            )
        ref_columns = pk.columns
    for col in ref_columns:
        if target.column(col) is None:
            raise SchemaValidationError(
                INVALID_FOREIGN_KEY,
                f"foreign key {con.name!r} references unknown column {target.name}.{col}",
                table.name,
            )
    if len(ref_columns) != len(con.columns):
        raise SchemaValidationError(
            INVALID_FOREIGN_KEY,
            f"foreign key {con.name!r} has {len(con.columns)} column(s) but references {len(ref_columns)}",
            table.name,
        )
    return replace(con, ref_columns=tuple(ref_columns))


def parse_schema(ddl: str) -> Schema:
    """Parse DDL text into a validated :class:`Schema`.

    Raises :class:`DDLParseError` for unparseable or unsupported SQL and
    :class:`SchemaValidationError` for inconsistent definitions.
    """
    if not isinstance(ddl, str):
        raise TypeError("ddl must be a string")
    builder = _Builder()
    for statement in _split_statements(_tokenize(ddl)):
        _Parser(statement).statement(builder)
    tables: list[Table] = []
    seen: set[str] = set()
    for name, columns, raws in builder.tables:
        if name in seen:
            raise SchemaValidationError(DUPLICATE_TABLE, f"table {name!r} defined twice", name)
        seen.add(name)
        tables.append(_make_table(name, columns, raws))
    return build_schema(tables, builder.indexes)


def validate_schema(schema: Schema) -> Schema:
    """Re-validate a (possibly hand-built) schema; returns the normalized schema."""
    return build_schema(schema.tables, schema.indexes)
