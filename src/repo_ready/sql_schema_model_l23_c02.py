"""Structured DDL parser and normalized SQL schema model.

Pure standard library and purely static: SQL text is tokenised and parsed,
never executed.

:func:`parse_schema` turns PostgreSQL-flavoured ``CREATE TABLE`` and
``CREATE [UNIQUE] INDEX`` statements into an immutable, normalized
:class:`Schema` made of :class:`Table`, :class:`Column`, :class:`Constraint`
and :class:`Index` records.  Normalization makes two spellings of the same
schema compare equal:

- bare identifiers are lower-cased, quoted identifiers keep their case;
- data types are upper-cased, whitespace-collapsed and common aliases are
  folded (``INT`` -> ``INTEGER``, ``CHARACTER VARYING`` -> ``VARCHAR``,
  ``BOOL`` -> ``BOOLEAN`` ...);
- column-level ``PRIMARY KEY``, ``UNIQUE``, ``REFERENCES`` and ``CHECK``
  become table constraints, and unnamed constraints get deterministic
  PostgreSQL-style names (``users_pkey``, ``orders_user_id_fkey`` ...);
- primary-key columns are always ``NOT NULL``;
- tables, indexes and constraints are sorted by name, columns keep their
  declared order.

Anything the parser does not understand fails closed with a
:class:`DdlParseError`; a structurally invalid schema (duplicate tables,
columns, indexes or constraints, unknown columns, foreign keys that point at a
missing table/column or at columns that are not a primary key or unique
constraint) raises :class:`SchemaValidationError`.  Both carry a stable
:attr:`SchemaValidationError.code` from :data:`ERROR_CODES`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field, replace
from typing import Any

__all__ = [
    "CHECK",
    "CONSTRAINT_KINDS",
    "ERROR_CODES",
    "FOREIGN_KEY",
    "PRIMARY_KEY",
    "UNIQUE",
    "Column",
    "Constraint",
    "DdlParseError",
    "Index",
    "Schema",
    "SchemaValidationError",
    "Table",
    "normalize_type",
    "parse_schema",
    "quote_ident",
    "validate_schema",
]

PRIMARY_KEY = "primary_key"
UNIQUE = "unique"
FOREIGN_KEY = "foreign_key"
CHECK = "check"

#: Constraint kinds, in the order constraints of one table are reported.
CONSTRAINT_KINDS: tuple[str, ...] = (PRIMARY_KEY, UNIQUE, CHECK, FOREIGN_KEY)

#: Stable error codes carried by :class:`SchemaValidationError`.
ERROR_CODES: tuple[str, ...] = (
    "parse_error",
    "unsupported_statement",
    "duplicate_table",
    "duplicate_column",
    "duplicate_index",
    "duplicate_constraint",
    "duplicate_primary_key",
    "unknown_table",
    "unknown_column",
    "invalid_foreign_key",
)


class SchemaValidationError(ValueError):
    """A schema failed validation; ``code`` is one of :data:`ERROR_CODES`."""

    def __init__(self, code: str, message: str, *, table: str | None = None, column: str | None = None) -> None:
        if code not in ERROR_CODES:
            raise ValueError(f"unknown schema error code: {code!r}")
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message
        self.table = table
        self.column = column


class DdlParseError(SchemaValidationError):
    """The DDL text could not be parsed (code ``parse_error`` or ``unsupported_statement``)."""

    def __init__(self, message: str, *, code: str = "parse_error", table: str | None = None) -> None:
        super().__init__(code, message, table=table)


# --------------------------------------------------------------------------- model

_SIMPLE_IDENT = re.compile(r"[a-z_][a-z0-9_$]*\Z")


def quote_ident(name: str) -> str:
    """Render an identifier, double-quoting it only when it is not a plain lower-case name."""
    if "." in name:
        return ".".join(quote_ident(part) for part in name.split("."))
    if _SIMPLE_IDENT.match(name) and name.upper() not in _RESERVED:
        return name
    return '"' + name.replace('"', '""') + '"'


@dataclass(frozen=True)
class Column:
    name: str
    data_type: str
    nullable: bool = True
    default: str | None = None

    def to_sql(self) -> str:
        parts = [quote_ident(self.name), self.data_type]
        if not self.nullable:
            parts.append("NOT NULL")
        if self.default is not None:
            parts.append(f"DEFAULT {self.default}")
        return " ".join(parts)

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "data_type": self.data_type, "nullable": self.nullable, "default": self.default}


@dataclass(frozen=True)
class Constraint:
    kind: str
    name: str
    columns: tuple[str, ...] = ()
    ref_table: str | None = None
    ref_columns: tuple[str, ...] = ()
    on_delete: str | None = None
    on_update: str | None = None
    expression: str | None = None

    def definition_sql(self) -> str:
        """The constraint body, without ``CONSTRAINT name``."""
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

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "name": self.name,
            "columns": list(self.columns),
            "ref_table": self.ref_table,
            "ref_columns": list(self.ref_columns),
            "on_delete": self.on_delete,
            "on_update": self.on_update,
            "expression": self.expression,
        }


@dataclass(frozen=True)
class Index:
    name: str
    table: str
    columns: tuple[str, ...]
    unique: bool = False
    method: str | None = None
    where: str | None = None

    @property
    def column_names(self) -> tuple[str, ...]:
        """Indexed column names, without ``ASC``/``DESC`` ordering suffixes."""
        return tuple(_index_column_name(c) for c in self.columns)

    def to_sql(self) -> str:
        unique = "UNIQUE " if self.unique else ""
        using = f" USING {self.method}" if self.method else ""
        cols = ", ".join(_render_index_column(c) for c in self.columns)
        where = f" WHERE {self.where}" if self.where else ""
        return f"CREATE {unique}INDEX {quote_ident(self.name)} ON {quote_ident(self.table)}{using} ({cols}){where}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "table": self.table,
            "columns": list(self.columns),
            "unique": self.unique,
            "method": self.method,
            "where": self.where,
        }


def _index_column_name(entry: str) -> str:
    for suffix in (" DESC", " ASC"):
        if entry.endswith(suffix):
            return entry[: -len(suffix)]
    return entry


def _render_index_column(entry: str) -> str:
    name = _index_column_name(entry)
    return quote_ident(name) + entry[len(name):]


@dataclass(frozen=True)
class Table:
    name: str
    columns: tuple[Column, ...]
    constraints: tuple[Constraint, ...] = ()

    def column(self, name: str) -> Column | None:
        for col in self.columns:
            if col.name == name:
                return col
        return None

    @property
    def column_names(self) -> tuple[str, ...]:
        return tuple(c.name for c in self.columns)

    @property
    def primary_key(self) -> Constraint | None:
        for con in self.constraints:
            if con.kind == PRIMARY_KEY:
                return con
        return None

    @property
    def foreign_keys(self) -> tuple[Constraint, ...]:
        return tuple(c for c in self.constraints if c.kind == FOREIGN_KEY)

    def constraint(self, name: str) -> Constraint | None:
        for con in self.constraints:
            if con.name == name:
                return con
        return None

    def to_sql(self, *, include_foreign_keys: bool = True) -> str:
        items = [col.to_sql() for col in self.columns]
        items += [
            con.to_sql() for con in self.constraints if include_foreign_keys or con.kind != FOREIGN_KEY
        ]
        body = ",\n  ".join(items)
        return f"CREATE TABLE {quote_ident(self.name)} (\n  {body}\n)"

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "columns": [c.to_dict() for c in self.columns],
            "constraints": [c.to_dict() for c in self.constraints],
        }


@dataclass(frozen=True)
class Schema:
    tables: tuple[Table, ...] = ()
    indexes: tuple[Index, ...] = ()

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

    @property
    def table_names(self) -> tuple[str, ...]:
        return tuple(t.name for t in self.tables)

    def indexes_for(self, table: str) -> tuple[Index, ...]:
        return tuple(i for i in self.indexes if i.table == table)

    def to_dict(self) -> dict[str, Any]:
        return {"tables": [t.to_dict() for t in self.tables], "indexes": [i.to_dict() for i in self.indexes]}

    def to_sql(self) -> str:
        stmts = [t.to_sql() + ";" for t in self.tables] + [i.to_sql() + ";" for i in self.indexes]
        return "\n\n".join(stmts) + ("\n" if stmts else "")


# --------------------------------------------------------------------------- types

_TYPE_ALIASES: dict[str, str] = {
    "INT": "INTEGER",
    "INT4": "INTEGER",
    "INT8": "BIGINT",
    "INT2": "SMALLINT",
    "SERIAL4": "SERIAL",
    "SERIAL8": "BIGSERIAL",
    "BOOL": "BOOLEAN",
    "FLOAT4": "REAL",
    "FLOAT8": "DOUBLE PRECISION",
    "FLOAT": "DOUBLE PRECISION",
    "DECIMAL": "NUMERIC",
    "CHARACTER VARYING": "VARCHAR",
    "CHARACTER": "CHAR",
    "TIMESTAMPTZ": "TIMESTAMP WITH TIME ZONE",
    "TIMESTAMP WITHOUT TIME ZONE": "TIMESTAMP",
    "TIMETZ": "TIME WITH TIME ZONE",
    "TIME WITHOUT TIME ZONE": "TIME",
}


#: Data types spelled with more than one word (after alias folding).
_MULTIWORD_TYPES = frozenset({"DOUBLE PRECISION", "BIT VARYING", "TIMESTAMP WITH TIME ZONE", "TIME WITH TIME ZONE"})


def normalize_type(text: str) -> str:
    """Normalize a data type spelling: upper-case, collapse whitespace, fold aliases."""
    raw = re.sub(r"\s+", " ", text.strip()).upper()
    raw = re.sub(r"\s*\(\s*", "(", raw)
    raw = re.sub(r"\s*\)", ")", raw)
    raw = re.sub(r"\s*,\s*", ",", raw)
    raw = re.sub(r"\s*\[\s*\]", "[]", raw)
    cut = len(raw)
    for marker in ("(", "["):
        pos = raw.find(marker)
        if pos != -1:
            cut = min(cut, pos)
    base, rest = raw[:cut].strip(), raw[cut:]
    if not rest:
        return _TYPE_ALIASES.get(base, base)
    tail = rest.split(")", 1)[1].strip() if ")" in rest else ""
    tz = tail.replace("[]", "").strip()
    if tz:
        merged = _TYPE_ALIASES.get(f"{base} {tz}", f"{base} {tz}")
        args = rest[: len(rest) - len(tail)].rstrip() if tail else rest
        array = "[]" * tail.count("[]")
        if merged.startswith(base):
            return base + args + merged[len(base):] + array
        return merged + array
    return _TYPE_ALIASES.get(base, base) + rest


# --------------------------------------------------------------------------- tokenizer

_RESERVED = frozenset(
    """ALL AND ANY AS ASC BETWEEN BY CASE CHECK COLLATE COLUMN CONSTRAINT CREATE CURRENT_DATE
    CURRENT_TIME CURRENT_TIMESTAMP CURRENT_USER DEFAULT DESC DISTINCT DO ELSE END EXCEPT FALSE
    FOR FOREIGN FROM GRANT GROUP HAVING IN INDEX INTERSECT INTO IS KEY LIKE LIMIT NOT NULL OFFSET
    ON OR ORDER PRIMARY REFERENCES SELECT TABLE THEN TO TRUE UNION UNIQUE USER USING WHEN WHERE
    WITH""".split()
)

#: Bare words rendered upper-case inside normalized expressions.
_EXPR_KEYWORDS = frozenset(
    """AND OR NOT NULL IS IN LIKE ILIKE BETWEEN TRUE FALSE CASE WHEN THEN ELSE END CURRENT_DATE
    CURRENT_TIME CURRENT_TIMESTAMP LOCALTIMESTAMP CURRENT_USER NOW INTERVAL ANY ALL ARRAY""".split()
)


#: Words followed by a space (not a call) when an opening parenthesis comes next.
_SPACED_BEFORE_PAREN = frozenset(
    "AND OR NOT IN IS LIKE ILIKE BETWEEN CASE WHEN THEN ELSE ANY ALL EXISTS".split()
)


@dataclass(frozen=True)
class _Tok:
    kind: str  # word | qident | string | number | punct
    value: str
    line: int

    @property
    def upper(self) -> str:
        return self.value.upper() if self.kind == "word" else ""


_TOKEN_RE = re.compile(
    r"""
    (?P<ws>\s+)
  | (?P<line_comment>--[^\n]*)
  | (?P<block_comment>/\*.*?\*/)
  | (?P<string>'(?:[^']|'')*')
  | (?P<qident>"(?:[^"]|"")+")
  | (?P<btident>`(?:[^`]|``)+`)
  | (?P<number>\d+(?:\.\d+)?(?:[eE][+-]?\d+)?|\.\d+)
  | (?P<word>[A-Za-z_][A-Za-z0-9_$]*)
  | (?P<op>::|<=|>=|<>|!=|\|\||[-+*/%<>=(),;.\[\]])
    """,
    re.VERBOSE | re.DOTALL,
)


def _tokenize(text: str) -> list[_Tok]:
    tokens: list[_Tok] = []
    pos, line = 0, 1
    while pos < len(text):
        match = _TOKEN_RE.match(text, pos)
        if not match:
            raise DdlParseError(f"unexpected character {text[pos]!r} on line {line}")
        kind = match.lastgroup or ""
        raw = match.group()
        if kind == "string":
            tokens.append(_Tok("string", raw[1:-1].replace("''", "'"), line))
        elif kind == "qident":
            tokens.append(_Tok("qident", raw[1:-1].replace('""', '"'), line))
        elif kind == "btident":
            tokens.append(_Tok("qident", raw[1:-1].replace("``", "`"), line))
        elif kind == "number":
            tokens.append(_Tok("number", raw, line))
        elif kind == "word":
            tokens.append(_Tok("word", raw, line))
        elif kind == "op":
            tokens.append(_Tok("punct", raw, line))
        line += raw.count("\n")
        pos = match.end()
    if pos < len(text):  # pragma: no cover - loop exits only at end
        raise DdlParseError("unterminated input")
    return tokens


def _render_tokens(tokens: list[_Tok]) -> str:
    """Render expression tokens in a canonical spacing."""
    out: list[str] = []
    prev: _Tok | None = None
    for tok in tokens:
        if tok.kind == "string":
            text = "'" + tok.value.replace("'", "''") + "'"
        elif tok.kind == "qident":
            text = quote_ident(tok.value)
        elif tok.kind == "word":
            text = tok.value.upper() if tok.upper in _EXPR_KEYWORDS else tok.value.lower()
        else:
            text = tok.value
        if prev is not None:
            no_space = (
                text in (")", ",", "]", "::", ".")
                or prev.value in ("(", "[", "::", ".")
                and prev.kind == "punct"
                or (text in ("(", "[") and prev.kind in ("word", "qident") and prev.upper not in _SPACED_BEFORE_PAREN)
            )
            if not no_space:
                out.append(" ")
        out.append(text)
        prev = tok
    return "".join(out)


# --------------------------------------------------------------------------- parser

_COLUMN_STOP = frozenset({"NOT", "NULL", "DEFAULT", "PRIMARY", "UNIQUE", "REFERENCES", "CHECK", "CONSTRAINT"})
_TABLE_CONSTRAINT_START = frozenset({"CONSTRAINT", "PRIMARY", "UNIQUE", "FOREIGN", "CHECK"})
_FK_ACTIONS = ("CASCADE", "RESTRICT", "NO ACTION", "SET NULL", "SET DEFAULT")


@dataclass
class _PendingConstraint:
    kind: str
    name: str | None
    columns: tuple[str, ...] = ()
    ref_table: str | None = None
    ref_columns: tuple[str, ...] = ()
    on_delete: str | None = None
    on_update: str | None = None
    expression: str | None = None


@dataclass
class _PendingTable:
    name: str
    line: int
    columns: list[Column] = field(default_factory=list)
    constraints: list[_PendingConstraint] = field(default_factory=list)


class _Parser:
    def __init__(self, tokens: list[_Tok], *, table: str | None = None) -> None:
        self.tokens = tokens
        self.pos = 0
        self.table = table

    # basic cursor helpers -------------------------------------------------
    def peek(self, offset: int = 0) -> _Tok | None:
        idx = self.pos + offset
        return self.tokens[idx] if idx < len(self.tokens) else None

    def at_end(self) -> bool:
        return self.pos >= len(self.tokens)

    def error(self, message: str) -> DdlParseError:
        tok = self.peek()
        where = f" on line {tok.line}" if tok else " at end of statement"
        return DdlParseError(message + where, table=self.table)

    def next(self) -> _Tok:
        tok = self.peek()
        if tok is None:
            raise self.error("unexpected end of statement")
        self.pos += 1
        return tok

    def is_kw(self, *words: str) -> bool:
        for offset, word in enumerate(words):
            tok = self.peek(offset)
            if tok is None or tok.upper != word:
                return False
        return True

    def accept_kw(self, *words: str) -> bool:
        if self.is_kw(*words):
            self.pos += len(words)
            return True
        return False

    def expect_kw(self, *words: str) -> None:
        if not self.accept_kw(*words):
            raise self.error(f"expected {' '.join(words)}")

    def is_punct(self, value: str) -> bool:
        tok = self.peek()
        return tok is not None and tok.kind == "punct" and tok.value == value

    def accept_punct(self, value: str) -> bool:
        if self.is_punct(value):
            self.pos += 1
            return True
        return False

    def expect_punct(self, value: str) -> None:
        if not self.accept_punct(value):
            raise self.error(f"expected {value!r}")

    def expect_end(self) -> None:
        if not self.at_end():
            raise self.error(f"unexpected token {self.peek().value!r}")  # type: ignore[union-attr]

    # grammar pieces -------------------------------------------------------
    def ident(self) -> str:
        tok = self.next()
        if tok.kind == "word":
            if tok.upper in _RESERVED:
                self.pos -= 1
                raise self.error(f"expected identifier, found keyword {tok.value!r}")
            return tok.value.lower()
        if tok.kind == "qident":
            return tok.value
        self.pos -= 1
        raise self.error(f"expected identifier, found {tok.value!r}")

    def qualified_ident(self) -> str:
        parts = [self.ident()]
        while self.accept_punct("."):
            parts.append(self.ident())
        return ".".join(parts)

    def paren_group(self) -> list[_Tok]:
        """Consume a balanced ``( ... )`` group and return its inner tokens."""
        self.expect_punct("(")
        depth, start = 1, self.pos
        while True:
            tok = self.next()
            if tok.kind == "punct" and tok.value == "(":
                depth += 1
            elif tok.kind == "punct" and tok.value == ")":
                depth -= 1
                if depth == 0:
                    return self.tokens[start : self.pos - 1]

    def ident_list(self) -> tuple[str, ...]:
        sub = _Parser(self.paren_group(), table=self.table)
        names = [sub.ident()]
        while sub.accept_punct(","):
            names.append(sub.ident())
        sub.expect_end()
        return tuple(names)

    def fk_action(self) -> str:
        for action in _FK_ACTIONS:
            if self.accept_kw(*action.split()):
                return action
        raise self.error("expected a foreign key action")

    def references(self, kind_columns: tuple[str, ...], name: str | None) -> _PendingConstraint:
        self.expect_kw("REFERENCES")
        ref_table = self.qualified_ident()
        ref_columns: tuple[str, ...] = ()
        if self.is_punct("("):
            ref_columns = self.ident_list()
        con = _PendingConstraint(FOREIGN_KEY, name, kind_columns, ref_table, ref_columns)
        while True:
            if self.accept_kw("ON", "DELETE"):
                if con.on_delete is not None:
                    raise self.error("duplicate ON DELETE")
                con.on_delete = self.fk_action()
            elif self.accept_kw("ON", "UPDATE"):
                if con.on_update is not None:
                    raise self.error("duplicate ON UPDATE")
                con.on_update = self.fk_action()
            else:
                break
        if con.on_delete in ("NO ACTION",):
            con.on_delete = None
        if con.on_update in ("NO ACTION",):
            con.on_update = None
        return con

    def expression_until(self, stop: frozenset[str]) -> list[_Tok]:
        start, depth = self.pos, 0
        while not self.at_end():
            tok = self.peek()
            assert tok is not None
            if tok.kind == "punct" and tok.value == "(":
                depth += 1
            elif tok.kind == "punct" and tok.value == ")":
                depth -= 1
            elif depth == 0 and tok.upper in stop:
                break
            self.pos += 1
        if depth != 0:
            raise self.error("unbalanced parentheses")
        return self.tokens[start : self.pos]

    # statements -----------------------------------------------------------
    def column(self, pending: _PendingTable) -> None:
        name = self.ident()
        type_toks = self.expression_until(_COLUMN_STOP)
        if not type_toks:
            raise DdlParseError(f"column {name!r} has no data type", table=pending.name)
        for tok in type_toks:
            if tok.kind not in ("word", "number", "punct") or (tok.kind == "punct" and tok.value not in "(),[]"):
                raise DdlParseError(f"unsupported data type syntax for column {name!r}", table=pending.name)
        type_text = " ".join(t.value for t in type_toks)
        words = normalize_type(type_text).split("(")[0].split("[")[0]
        if " " in words and words not in _MULTIWORD_TYPES and not words.startswith("INTERVAL "):
            raise DdlParseError(f"unsupported data type {type_text!r} for column {name!r}", table=pending.name)
        nullable: bool | None = None
        default: str | None = None
        while not self.at_end():
            con_name = self.ident() if self.accept_kw("CONSTRAINT") else None
            if self.accept_kw("NOT", "NULL"):
                if nullable is False:
                    raise self.error(f"duplicate NOT NULL on column {name!r}")
                nullable = False
            elif self.accept_kw("NULL"):
                if nullable is not None:
                    raise self.error(f"conflicting NULL on column {name!r}")
                nullable = True
            elif self.accept_kw("DEFAULT"):
                if default is not None:
                    raise self.error(f"duplicate DEFAULT on column {name!r}")
                expr = self.expression_until(_COLUMN_STOP - {"NULL", "NOT"} | {"CONSTRAINT"})
                expr = self._trim_trailing_null(expr)
                if not expr:
                    raise self.error(f"empty DEFAULT on column {name!r}")
                default = _render_tokens(expr)
            elif self.accept_kw("PRIMARY", "KEY"):
                pending.constraints.append(_PendingConstraint(PRIMARY_KEY, con_name, (name,)))
            elif self.accept_kw("UNIQUE"):
                pending.constraints.append(_PendingConstraint(UNIQUE, con_name, (name,)))
            elif self.is_kw("REFERENCES"):
                pending.constraints.append(self.references((name,), con_name))
            elif self.is_kw("CHECK"):
                self.pos += 1
                expr = self.paren_group()
                pending.constraints.append(_PendingConstraint(CHECK, con_name, (name,), expression=_render_tokens(expr)))
            else:
                raise self.error(f"unsupported column option for {name!r}")
            continue
        is_pk = any(c.kind == PRIMARY_KEY and c.columns == (name,) for c in pending.constraints)
        if is_pk and nullable is True:
            raise DdlParseError(f"primary key column {name!r} cannot be NULL", table=pending.name)
        pending.columns.append(Column(name, normalize_type(type_text), nullable is not False and not is_pk, default))

    def _trim_trailing_null(self, expr: list[_Tok]) -> list[_Tok]:
        # ``DEFAULT x NOT NULL`` / ``DEFAULT x NULL``: the NULL keywords belong to the column.
        if expr and expr[-1].upper == "NULL" and len(expr) > 1:
            cut = len(expr) - 1
            if cut > 0 and expr[cut - 1].upper == "NOT":
                cut -= 1
            self.pos -= len(expr) - cut
            return expr[:cut]
        return expr

    def table_constraint(self, pending: _PendingTable) -> None:
        name = self.ident() if self.accept_kw("CONSTRAINT") else None
        if self.accept_kw("PRIMARY", "KEY"):
            pending.constraints.append(_PendingConstraint(PRIMARY_KEY, name, self.ident_list()))
        elif self.accept_kw("UNIQUE"):
            pending.constraints.append(_PendingConstraint(UNIQUE, name, self.ident_list()))
        elif self.accept_kw("FOREIGN", "KEY"):
            cols = self.ident_list()
            pending.constraints.append(self.references(cols, name))
        elif self.accept_kw("CHECK"):
            expr = self.paren_group()
            pending.constraints.append(_PendingConstraint(CHECK, name, (), expression=_render_tokens(expr)))
        else:
            raise self.error("unsupported table constraint")
        self.expect_end()

    def create_table(self) -> _PendingTable:
        tok = self.peek()
        line = tok.line if tok else 0
        self.accept_kw("IF", "NOT", "EXISTS")
        name = self.qualified_ident()
        self.table = name
        pending = _PendingTable(name, line)
        body = self.paren_group()
        self.expect_end()
        for item in _split_commas(body):
            if not item:
                raise DdlParseError("empty column definition", table=name)
            sub = _Parser(item, table=name)
            if item[0].upper in _TABLE_CONSTRAINT_START:
                sub.table_constraint(pending)
            else:
                sub.column(pending)
        if not pending.columns:
            raise DdlParseError("table has no columns", table=name)
        return pending

    def create_index(self, unique: bool) -> Index:
        self.accept_kw("CONCURRENTLY")
        self.accept_kw("IF", "NOT", "EXISTS")
        if self.is_kw("ON"):
            raise self.error("index must be named")
        name = self.qualified_ident()
        self.expect_kw("ON")
        table = self.qualified_ident()
        self.table = table
        method = None
        if self.accept_kw("USING"):
            method = self.next().value.lower()
        entries: list[str] = []
        for item in _split_commas(self.paren_group()):
            sub = _Parser(item, table=table)
            col = sub.ident()
            if sub.accept_kw("DESC"):
                col += " DESC"
            else:
                sub.accept_kw("ASC")
            sub.expect_end()
            entries.append(col)
        if not entries:
            raise self.error("index has no columns")
        where = None
        if self.accept_kw("WHERE"):
            expr = self.tokens[self.pos :]
            if not expr:
                raise self.error("empty WHERE clause")
            where = _render_tokens(expr)
            self.pos = len(self.tokens)
        self.expect_end()
        return Index(name, table, tuple(entries), unique, method, where)


def _split_commas(tokens: list[_Tok]) -> list[list[_Tok]]:
    parts: list[list[_Tok]] = [[]]
    depth = 0
    for tok in tokens:
        if tok.kind == "punct" and tok.value == "(":
            depth += 1
        elif tok.kind == "punct" and tok.value == ")":
            depth -= 1
        if depth == 0 and tok.kind == "punct" and tok.value == ",":
            parts.append([])
        else:
            parts[-1].append(tok)
    if parts == [[]]:
        return []
    return parts


def _split_statements(tokens: list[_Tok]) -> list[list[_Tok]]:
    stmts: list[list[_Tok]] = []
    current: list[_Tok] = []
    for tok in tokens:
        if tok.kind == "punct" and tok.value == ";":
            if current:
                stmts.append(current)
            current = []
        else:
            current.append(tok)
    if current:
        stmts.append(current)
    return stmts


# --------------------------------------------------------------------------- build & validate


def _auto_name(table: str, kind: str, columns: tuple[str, ...]) -> str:
    base = table.split(".")[-1]
    if kind == PRIMARY_KEY:
        return f"{base}_pkey"
    suffix = {UNIQUE: "key", FOREIGN_KEY: "fkey", CHECK: "check"}[kind]
    return "_".join([base, *columns, suffix])


def _constraint_sort_key(con: Constraint) -> tuple[int, str]:
    return (CONSTRAINT_KINDS.index(con.kind), con.name)


def _finalize(pending_tables: list[_PendingTable], indexes: list[Index]) -> Schema:
    seen_tables: dict[str, _PendingTable] = {}
    for pt in pending_tables:
        if pt.name in seen_tables:
            raise SchemaValidationError("duplicate_table", f"table {pt.name!r} is defined more than once", table=pt.name)
        seen_tables[pt.name] = pt

    def pk_of(table: str) -> tuple[str, ...]:
        pt = seen_tables.get(table)
        if pt is None:
            return ()
        for pc in pt.constraints:
            if pc.kind == PRIMARY_KEY:
                return pc.columns
        return ()

    tables: list[Table] = []
    for pt in pending_tables:
        constraints: list[Constraint] = []
        used: dict[str, int] = {}
        for pc in pt.constraints:
            ref_columns = pc.ref_columns
            if pc.kind == FOREIGN_KEY and not ref_columns:
                ref_columns = pk_of(pc.ref_table or "")
                if not ref_columns:
                    raise SchemaValidationError(
                        "invalid_foreign_key",
                        f"foreign key on {pt.name}({', '.join(pc.columns)}) references {pc.ref_table!r} "
                        "without columns and the target has no primary key",
                        table=pt.name,
                        column=pc.columns[0] if pc.columns else None,
                    )
            name = pc.name
            if name is None:
                base = _auto_name(pt.name, pc.kind, pc.columns)
                name = base
                count = used.get(base, 0)
                while any(c.name == name for c in constraints) or any(p.name == name for p in pt.constraints):
                    count += 1
                    name = f"{base}{count}"
                used[base] = count
            constraints.append(
                Constraint(pc.kind, name, pc.columns, pc.ref_table, ref_columns, pc.on_delete, pc.on_update, pc.expression)
            )
        pk = next((c for c in constraints if c.kind == PRIMARY_KEY), None)
        columns = tuple(
            replace(col, nullable=False) if pk is not None and col.name in pk.columns else col for col in pt.columns
        )
        tables.append(Table(pt.name, columns, tuple(sorted(constraints, key=_constraint_sort_key))))
    schema = Schema(tuple(sorted(tables, key=lambda t: t.name)), tuple(sorted(indexes, key=lambda i: i.name)))
    validate_schema(schema)
    return schema


def validate_schema(schema: Schema) -> Schema:
    """Check a schema's internal consistency, raising :class:`SchemaValidationError` on the first problem.

    Problems are looked for in a fixed order (tables by name, then indexes by
    name), so the same invalid schema always reports the same error.
    """
    tables: dict[str, Table] = {}
    for tbl in sorted(schema.tables, key=lambda t: t.name):
        if tbl.name in tables:
            raise SchemaValidationError("duplicate_table", f"table {tbl.name!r} is defined more than once", table=tbl.name)
        tables[tbl.name] = tbl

    index_names: set[str] = set()
    for tbl in tables.values():
        cols: set[str] = set()
        for col in tbl.columns:
            if col.name in cols:
                raise SchemaValidationError(
                    "duplicate_column", f"column {col.name!r} appears more than once in table {tbl.name!r}",
                    table=tbl.name, column=col.name,
                )
            cols.add(col.name)
        names: set[str] = set()
        pk_count = 0
        for con in tbl.constraints:
            if con.kind not in CONSTRAINT_KINDS:
                raise SchemaValidationError("parse_error", f"unknown constraint kind {con.kind!r}", table=tbl.name)
            if con.name in names:
                raise SchemaValidationError(
                    "duplicate_constraint", f"constraint {con.name!r} appears more than once in table {tbl.name!r}",
                    table=tbl.name,
                )
            names.add(con.name)
            if con.kind == PRIMARY_KEY:
                pk_count += 1
                if pk_count > 1:
                    raise SchemaValidationError(
                        "duplicate_primary_key", f"table {tbl.name!r} declares more than one primary key", table=tbl.name
                    )
            _check_columns(tbl.name, con.columns, cols, f"constraint {con.name!r}")
            if con.kind != CHECK and not con.columns:
                raise SchemaValidationError("parse_error", f"constraint {con.name!r} has no columns", table=tbl.name)
            if con.kind == CHECK and not con.expression:
                raise SchemaValidationError("parse_error", f"check constraint {con.name!r} has no expression", table=tbl.name)
        if pk_count:
            pk = tbl.primary_key
            assert pk is not None
            for col_name in pk.columns:
                col = tbl.column(col_name)
                if col is not None and col.nullable:
                    raise SchemaValidationError(
                        "parse_error", f"primary key column {col_name!r} is nullable", table=tbl.name, column=col_name
                    )

    for idx in sorted(schema.indexes, key=lambda i: i.name):
        if idx.name in index_names:
            raise SchemaValidationError("duplicate_index", f"index {idx.name!r} is defined more than once", table=idx.table)
        index_names.add(idx.name)
        tbl = tables.get(idx.table)
        if tbl is None:
            raise SchemaValidationError(
                "unknown_table", f"index {idx.name!r} is on unknown table {idx.table!r}", table=idx.table
            )
        if not idx.columns:
            raise SchemaValidationError("parse_error", f"index {idx.name!r} has no columns", table=idx.table)
        _check_columns(idx.table, idx.column_names, set(tbl.column_names), f"index {idx.name!r}")

    for tbl in tables.values():
        for fk in tbl.foreign_keys:
            _check_foreign_key(tbl, fk, tables, schema.indexes)
    return schema


def _check_columns(table: str, columns: tuple[str, ...], known: set[str], what: str) -> None:
    seen: set[str] = set()
    for col in columns:
        if col not in known:
            raise SchemaValidationError(
                "unknown_column", f"{what} references unknown column {col!r} in table {table!r}", table=table, column=col
            )
        if col in seen:
            raise SchemaValidationError(
                "duplicate_column", f"{what} lists column {col!r} more than once", table=table, column=col
            )
        seen.add(col)


def _check_foreign_key(tbl: Table, fk: Constraint, tables: dict[str, Table], indexes: tuple[Index, ...]) -> None:
    where = f"foreign key {fk.name!r} on table {tbl.name!r}"
    first = fk.columns[0] if fk.columns else None
    target = tables.get(fk.ref_table or "")
    if target is None:
        raise SchemaValidationError(
            "invalid_foreign_key", f"{where} references unknown table {fk.ref_table!r}", table=tbl.name, column=first
        )
    if len(fk.ref_columns) != len(fk.columns):
        raise SchemaValidationError(
            "invalid_foreign_key",
            f"{where} has {len(fk.columns)} column(s) but references {len(fk.ref_columns)}",
            table=tbl.name, column=first,
        )
    for ref in fk.ref_columns:
        if target.column(ref) is None:
            raise SchemaValidationError(
                "invalid_foreign_key",
                f"{where} references unknown column {ref!r} in table {target.name!r}",
                table=tbl.name, column=first,
            )
    wanted = set(fk.ref_columns)
    unique_sets = [set(c.columns) for c in target.constraints if c.kind in (PRIMARY_KEY, UNIQUE)]
    unique_sets += [set(i.column_names) for i in indexes if i.table == target.name and i.unique and not i.where]
    if wanted not in unique_sets:
        raise SchemaValidationError(
            "invalid_foreign_key",
            f"{where} references {target.name}({', '.join(fk.ref_columns)}), which is not a primary key or unique",
            table=tbl.name, column=first,
        )


def parse_schema(ddl: str) -> Schema:
    """Parse DDL text into a validated, normalized :class:`Schema`."""
    if not isinstance(ddl, str):
        raise TypeError(f"ddl must be a str, not {type(ddl).__name__}")
    tables: list[_PendingTable] = []
    indexes: list[Index] = []
    for stmt in _split_statements(_tokenize(ddl)):
        parser = _Parser(stmt)
        if not parser.accept_kw("CREATE"):
            raise DdlParseError(
                f"unsupported statement starting with {stmt[0].value!r} on line {stmt[0].line}",
                code="unsupported_statement",
            )
        if parser.accept_kw("TABLE"):
            tables.append(parser.create_table())
        elif parser.accept_kw("UNIQUE", "INDEX"):
            indexes.append(parser.create_index(True))
        elif parser.accept_kw("INDEX"):
            indexes.append(parser.create_index(False))
        else:
            raise DdlParseError(
                f"unsupported CREATE statement on line {stmt[0].line}", code="unsupported_statement"
            )
    return _finalize(tables, indexes)
