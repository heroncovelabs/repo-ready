"""Structured DDL parser and normalized SQL schema model.

Pure standard library and purely static: SQL text is tokenised with a small
scanner and never executed.

:func:`parse_schema` turns a string of ``CREATE TABLE`` and ``CREATE INDEX``
statements into an immutable :class:`Schema` made of :class:`Table`,
:class:`Column`, :class:`Constraint` and :class:`Index` records.  The dialect
understood is PostgreSQL-flavoured DDL:

- ``CREATE [TEMP|TEMPORARY] TABLE [IF NOT EXISTS] name (element, ...)`` where
  each element is a column definition or a table constraint;
- column definitions ``name TYPE [CONSTRAINT c] [NOT NULL | NULL]
  [DEFAULT expr] [PRIMARY KEY] [UNIQUE] [CHECK (expr)]
  [REFERENCES t [(cols)] [ON DELETE action] [ON UPDATE action]]``;
- table constraints ``[CONSTRAINT c] PRIMARY KEY (cols)``, ``UNIQUE (cols)``,
  ``FOREIGN KEY (cols) REFERENCES t [(cols)] [ON DELETE ...] [ON UPDATE ...]``
  and ``CHECK (expr)``;
- ``CREATE [UNIQUE] INDEX [CONCURRENTLY] [IF NOT EXISTS] name ON table
  [USING method] (col [ASC|DESC], ...) [WHERE predicate]``.

Anything else raises :class:`SchemaParseError`: the parser fails closed rather
than silently ignoring a statement it does not understand.

Normalization
-------------
- unquoted identifiers are lower-cased, quoted identifiers keep their case;
- type names are upper-cased, whitespace-collapsed and alias-folded
  (``INT`` -> ``INTEGER``, ``CHARACTER VARYING(20)`` -> ``VARCHAR(20)``,
  ``BOOL`` -> ``BOOLEAN``, ``DECIMAL`` -> ``NUMERIC``, ...);
- inline column constraints (``PRIMARY KEY``, ``UNIQUE``, ``CHECK``,
  ``REFERENCES``) are lifted into table-level :class:`Constraint` records;
- unnamed constraints get deterministic PostgreSQL-style names
  (``<table>_pkey``, ``<table>_<cols>_key``, ``<table>_<cols>_fkey``,
  ``<table>_check``);
- primary-key columns are ``NOT NULL``;
- ``REFERENCES t`` without a column list resolves to ``t``'s primary key;
- tables and indexes are sorted by name, columns keep declaration order and
  constraints are sorted by name, so equal schemas compare equal.

Validation
----------
:func:`validate_schema` (run by :func:`parse_schema`) raises
:class:`SchemaValidationError` -- with a machine-readable ``code`` from
:data:`VALIDATION_CODES` -- for duplicate table, column, constraint or index
names, multiple primary keys, constraints or indexes on unknown columns, and
foreign keys whose target table or columns do not exist or whose arity does
not match.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

__all__ = [
    "CHECK",
    "CONSTRAINT_KINDS",
    "FOREIGN_KEY",
    "PRIMARY_KEY",
    "UNIQUE",
    "VALIDATION_CODES",
    "Column",
    "Constraint",
    "Index",
    "Schema",
    "SchemaError",
    "SchemaParseError",
    "SchemaValidationError",
    "Table",
    "build_schema",
    "normalize_type",
    "parse_schema",
    "quote_ident",
    "validate_schema",
]

PRIMARY_KEY = "primary_key"
UNIQUE = "unique"
FOREIGN_KEY = "foreign_key"
CHECK = "check"

#: Constraint kinds, in rendering order inside ``CREATE TABLE``.
CONSTRAINT_KINDS: tuple[str, ...] = (PRIMARY_KEY, UNIQUE, CHECK, FOREIGN_KEY)

#: Codes a :class:`SchemaValidationError` can carry.
VALIDATION_CODES: tuple[str, ...] = (
    "duplicate_table",
    "duplicate_column",
    "duplicate_constraint",
    "duplicate_index",
    "duplicate_primary_key",
    "empty_table",
    "unknown_column",
    "unknown_index_table",
    "unknown_fk_table",
    "unknown_fk_column",
    "fk_arity_mismatch",
    "fk_missing_target_key",
)


class SchemaError(ValueError):
    """Base class of every error raised by the schema model."""


class SchemaParseError(SchemaError):
    """The DDL text could not be parsed."""


class SchemaValidationError(SchemaError):
    """The schema is structurally invalid.

    ``code`` is one of :data:`VALIDATION_CODES`; ``table`` and ``name`` locate
    the offending object.
    """

    def __init__(self, code: str, message: str, *, table: str | None = None, name: str | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.table = table
        self.name = name


_RESERVED = frozenset(
    {
        "ALL", "AND", "ANY", "AS", "ASC", "CHECK", "COLUMN", "CONSTRAINT", "CREATE", "DEFAULT",
        "DESC", "DISTINCT", "DROP", "FOREIGN", "FROM", "GRANT", "GROUP", "HAVING", "IN", "INDEX",
        "KEY", "LIMIT", "NOT", "NULL", "ON", "OR", "ORDER", "PRIMARY", "REFERENCES", "SELECT",
        "TABLE", "TO", "UNIQUE", "USER", "WHERE", "WITH",
    }
)

_BARE_IDENT = re.compile(r"[a-z_][a-z0-9_$]*\Z")


def quote_ident(name: str) -> str:
    """Render a (possibly schema-qualified) normalized name as SQL."""
    parts = name.split(".")
    rendered = []
    for part in parts:
        if _BARE_IDENT.match(part) and part.upper() not in _RESERVED:
            rendered.append(part)
        else:
            rendered.append('"' + part.replace('"', '""') + '"')
    return ".".join(rendered)


# --------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Column:
    """One normalized column definition."""

    name: str
    type: str
    nullable: bool = True
    default: str | None = None

    def definition_sql(self) -> str:
        """``name TYPE [NOT NULL] [DEFAULT expr]``."""
        sql = f"{quote_ident(self.name)} {self.type}"
        if not self.nullable:
            sql += " NOT NULL"
        if self.default is not None:
            sql += f" DEFAULT {self.default}"
        return sql

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "type": self.type, "nullable": self.nullable, "default": self.default}


@dataclass(frozen=True)
class Constraint:
    """A named table constraint (primary key, unique, foreign key or check)."""

    name: str
    kind: str
    columns: tuple[str, ...] = ()
    ref_table: str | None = None
    ref_columns: tuple[str, ...] = ()
    on_delete: str | None = None
    on_update: str | None = None
    expression: str | None = None

    def body_sql(self) -> str:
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

    def definition_sql(self) -> str:
        return f"CONSTRAINT {quote_ident(self.name)} {self.body_sql()}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "kind": self.kind,
            "columns": list(self.columns),
            "ref_table": self.ref_table,
            "ref_columns": list(self.ref_columns),
            "on_delete": self.on_delete,
            "on_update": self.on_update,
            "expression": self.expression,
        }


@dataclass(frozen=True)
class Index:
    """A ``CREATE INDEX`` definition.  ``columns`` hold ``col [DESC]`` items."""

    name: str
    table: str
    columns: tuple[str, ...]
    unique: bool = False
    method: str | None = None
    where: str | None = None

    @property
    def column_names(self) -> tuple[str, ...]:
        return tuple(item.split(" ")[0] for item in self.columns)

    def create_sql(self) -> str:
        parts = ["CREATE"]
        if self.unique:
            parts.append("UNIQUE")
        parts += ["INDEX", quote_ident(self.name), "ON", quote_ident(self.table)]
        if self.method:
            parts += ["USING", self.method]
        items = []
        for item in self.columns:
            name, _, order = item.partition(" ")
            items.append(quote_ident(name) + (f" {order}" if order else ""))
        sql = " ".join(parts) + " (" + ", ".join(items) + ")"
        if self.where:
            sql += f" WHERE {self.where}"
        return sql + ";"

    def drop_sql(self) -> str:
        return f"DROP INDEX {quote_ident(self.name)};"

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "table": self.table,
            "columns": list(self.columns),
            "unique": self.unique,
            "method": self.method,
            "where": self.where,
        }


@dataclass(frozen=True)
class Table:
    """A table: ordered columns plus name-sorted constraints."""

    name: str
    columns: tuple[Column, ...]
    constraints: tuple[Constraint, ...] = ()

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

    def create_sql(self, *, include_foreign_keys: bool = True) -> str:
        lines = [col.definition_sql() for col in self.columns]
        cons = [c for c in self.constraints if include_foreign_keys or c.kind != FOREIGN_KEY]
        cons.sort(key=lambda c: (CONSTRAINT_KINDS.index(c.kind), c.name))
        lines += [c.definition_sql() for c in cons]
        body = ",\n".join(f"  {line}" for line in lines)
        return f"CREATE TABLE {quote_ident(self.name)} (\n{body}\n);"

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "columns": [c.to_dict() for c in self.columns],
            "constraints": [c.to_dict() for c in self.constraints],
        }


@dataclass(frozen=True)
class Schema:
    """A whole schema: name-sorted tables and indexes."""

    tables: tuple[Table, ...] = ()
    indexes: tuple[Index, ...] = field(default=())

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


# --------------------------------------------------------------------------
# Tokenizer
# --------------------------------------------------------------------------

WORD = "word"
QUOTED = "quoted"
STRING = "string"
NUMBER = "number"
PUNCT = "punct"


@dataclass(frozen=True)
class _Token:
    kind: str
    value: str
    line: int

    def is_kw(self, *words: str) -> bool:
        return self.kind == WORD and self.value.upper() in words


_TWO_CHAR = ("::", "<=", ">=", "<>", "!=", "||")
_PUNCT_CHARS = set("()[],;.+-*/<>=!%|:&~^")


def _tokenize(text: str) -> list[_Token]:
    tokens: list[_Token] = []
    i, n, line = 0, len(text), 1
    while i < n:
        ch = text[i]
        if ch == "\n":
            line += 1
            i += 1
        elif ch.isspace():
            i += 1
        elif text.startswith("--", i):
            end = text.find("\n", i)
            i = n if end < 0 else end
        elif text.startswith("/*", i):
            end = text.find("*/", i + 2)
            if end < 0:
                raise SchemaParseError(f"line {line}: unterminated block comment")
            line += text.count("\n", i, end)
            i = end + 2
        elif ch in "'\"`":
            close = "\"" if ch == "\"" else ch
            j = i + 1
            buf = []
            while True:
                if j >= n:
                    raise SchemaParseError(f"line {line}: unterminated quoted text")
                if text[j] == close:
                    if j + 1 < n and text[j + 1] == close:
                        buf.append(close)
                        j += 2
                        continue
                    break
                buf.append(text[j])
                j += 1
            value = "".join(buf)
            kind = STRING if ch == "'" else QUOTED
            if kind == QUOTED and not value:
                raise SchemaParseError(f"line {line}: empty quoted identifier")
            tokens.append(_Token(kind, value, line))
            line += text.count("\n", i, j)
            i = j + 1
        elif ch.isalpha() or ch == "_":
            j = i + 1
            while j < n and (text[j].isalnum() or text[j] in "_$"):
                j += 1
            tokens.append(_Token(WORD, text[i:j], line))
            i = j
        elif ch.isdigit():
            m = re.compile(r"\d+(?:\.\d+)?(?:[eE][+-]?\d+)?").match(text, i)
            assert m is not None
            tokens.append(_Token(NUMBER, m.group(0), line))
            i = m.end()
        elif text[i : i + 2] in _TWO_CHAR:
            tokens.append(_Token(PUNCT, text[i : i + 2], line))
            i += 2
        elif ch in _PUNCT_CHARS:
            tokens.append(_Token(PUNCT, ch, line))
            i += 1
        else:
            raise SchemaParseError(f"line {line}: unexpected character {ch!r}")
    return tokens


def _split_statements(tokens: list[_Token]) -> list[list[_Token]]:
    statements: list[list[_Token]] = []
    current: list[_Token] = []
    depth = 0
    for tok in tokens:
        if tok.kind == PUNCT and tok.value == "(":
            depth += 1
        elif tok.kind == PUNCT and tok.value == ")":
            depth -= 1
            if depth < 0:
                raise SchemaParseError(f"line {tok.line}: unbalanced ')'")
        if tok.kind == PUNCT and tok.value == ";" and depth == 0:
            if current:
                statements.append(current)
            current = []
            continue
        current.append(tok)
    if depth != 0:
        raise SchemaParseError("unbalanced parentheses")
    if current:
        statements.append(current)
    return statements


_EXPR_KEYWORDS = frozenset(
    {
        "NULL", "TRUE", "FALSE", "AND", "OR", "NOT", "IN", "IS", "LIKE", "ILIKE", "BETWEEN",
        "CURRENT_TIMESTAMP", "CURRENT_DATE", "CURRENT_TIME", "LOCALTIMESTAMP", "CASE", "WHEN",
        "THEN", "ELSE", "END", "ANY", "ALL", "DISTINCT", "FROM",
    }
)


def _render_token(tok: _Token) -> str:
    if tok.kind == WORD:
        upper = tok.value.upper()
        return upper if upper in _EXPR_KEYWORDS else tok.value.lower()
    if tok.kind == QUOTED:
        return '"' + tok.value.replace('"', '""') + '"'
    if tok.kind == STRING:
        return "'" + tok.value.replace("'", "''") + "'"
    return tok.value


def _join_expr(tokens: Sequence[_Token]) -> str:
    out: list[str] = []
    prev: _Token | None = None
    for tok in tokens:
        text = _render_token(tok)
        if prev is not None:
            no_space = (
                (tok.kind == PUNCT and tok.value in (")", ",", "]", ".", "::"))
                or (prev.kind == PUNCT and prev.value in ("(", "[", ".", "::"))
                or (
                    tok.kind == PUNCT
                    and tok.value in ("(", "[")
                    and prev.kind in (WORD, QUOTED)
                    and prev.value.upper() not in _EXPR_KEYWORDS
                )
            )
            if not no_space:
                out.append(" ")
        out.append(text)
        prev = tok
    return "".join(out)


# --------------------------------------------------------------------------
# Types
# --------------------------------------------------------------------------

_TYPE_ALIASES = {
    "INT": "INTEGER",
    "INT4": "INTEGER",
    "INT8": "BIGINT",
    "INT2": "SMALLINT",
    "BOOL": "BOOLEAN",
    "CHARACTER VARYING": "VARCHAR",
    "CHARACTER": "CHAR",
    "FLOAT8": "DOUBLE PRECISION",
    "FLOAT4": "REAL",
    "DECIMAL": "NUMERIC",
    "SERIAL4": "SERIAL",
    "SERIAL8": "BIGSERIAL",
    "TIMESTAMPTZ": "TIMESTAMP WITH TIME ZONE",
    "TIMESTAMP WITHOUT TIME ZONE": "TIMESTAMP",
    "TIMETZ": "TIME WITH TIME ZONE",
}

_MULTIWORD_TYPES = frozenset(
    {
        "DOUBLE PRECISION",
        "TIMESTAMP WITH TIME ZONE",
        "TIME WITH TIME ZONE",
        "TIME WITHOUT TIME ZONE",
        "BIT VARYING",
    }
)

_TYPE_SHAPE = re.compile(r"([A-Z][A-Z0-9_ ]*?)\s*(?:\(\s*([^()]*?)\s*\))?\s*((?:\[\s*\d*\s*\])*)\Z")


def normalize_type(text: str) -> str:
    """Normalize a SQL type spelling: ``character varying (20)`` -> ``VARCHAR(20)``."""
    collapsed = " ".join(text.strip().upper().split())
    m = _TYPE_SHAPE.match(collapsed)
    if not m:
        raise SchemaParseError(f"unsupported column type {text!r}")
    base, params, arrays = m.group(1).strip(), m.group(2), m.group(3)
    base = _TYPE_ALIASES.get(base, base)
    if " " in base and base not in _MULTIWORD_TYPES:
        raise SchemaParseError(f"unsupported column type {text!r}")
    result = base
    if params is not None:
        result += "(" + ",".join(p.strip() for p in params.split(",")) + ")"
    if arrays:
        result += arrays.replace(" ", "")
    return result


# --------------------------------------------------------------------------
# Parser
# --------------------------------------------------------------------------


class _Cursor:
    def __init__(self, tokens: list[_Token]) -> None:
        self.tokens = tokens
        self.pos = 0

    def peek(self, offset: int = 0) -> _Token | None:
        idx = self.pos + offset
        return self.tokens[idx] if idx < len(self.tokens) else None

    def at_end(self) -> bool:
        return self.pos >= len(self.tokens)

    def next(self) -> _Token:
        tok = self.peek()
        if tok is None:
            last = self.tokens[-1].line if self.tokens else 0
            raise SchemaParseError(f"line {last}: unexpected end of statement")
        self.pos += 1
        return tok

    def accept_kw(self, *words: str) -> bool:
        tok = self.peek()
        if tok is not None and tok.is_kw(*words):
            self.pos += 1
            return True
        return False

    def expect_kw(self, word: str) -> None:
        tok = self.next()
        if not tok.is_kw(word):
            raise SchemaParseError(f"line {tok.line}: expected {word}, found {tok.value!r}")

    def accept_punct(self, value: str) -> bool:
        tok = self.peek()
        if tok is not None and tok.kind == PUNCT and tok.value == value:
            self.pos += 1
            return True
        return False

    def expect_punct(self, value: str) -> None:
        tok = self.next()
        if not (tok.kind == PUNCT and tok.value == value):
            raise SchemaParseError(f"line {tok.line}: expected {value!r}, found {tok.value!r}")

    def ident(self) -> str:
        tok = self.next()
        if tok.kind == QUOTED:
            if "." in tok.value:
                raise SchemaParseError(f"line {tok.line}: '.' is not supported inside identifiers")
            return tok.value
        if tok.kind == WORD:
            return tok.value.lower()
        raise SchemaParseError(f"line {tok.line}: expected identifier, found {tok.value!r}")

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

    def paren_group(self) -> list[_Token]:
        """Consume ``( ... )`` and return the tokens inside it."""
        self.expect_punct("(")
        depth = 1
        inner: list[_Token] = []
        while True:
            tok = self.next()
            if tok.kind == PUNCT and tok.value == "(":
                depth += 1
            elif tok.kind == PUNCT and tok.value == ")":
                depth -= 1
                if depth == 0:
                    return inner
            inner.append(tok)


def _split_top_level_commas(tokens: list[_Token]) -> list[list[_Token]]:
    parts: list[list[_Token]] = [[]]
    depth = 0
    for tok in tokens:
        if tok.kind == PUNCT and tok.value == "(":
            depth += 1
        elif tok.kind == PUNCT and tok.value == ")":
            depth -= 1
        if tok.kind == PUNCT and tok.value == "," and depth == 0:
            parts.append([])
            continue
        parts[-1].append(tok)
    return parts


_COLUMN_KEYWORDS = ("NOT", "NULL", "DEFAULT", "PRIMARY", "UNIQUE", "REFERENCES", "CHECK", "CONSTRAINT")
_FK_ACTIONS = {
    ("CASCADE",): "CASCADE",
    ("RESTRICT",): "RESTRICT",
    ("NO", "ACTION"): "NO ACTION",
    ("SET", "NULL"): "SET NULL",
    ("SET", "DEFAULT"): "SET DEFAULT",
}


@dataclass
class _PendingConstraint:
    name: str | None
    kind: str
    columns: tuple[str, ...] = ()
    ref_table: str | None = None
    ref_columns: tuple[str, ...] = ()
    on_delete: str | None = None
    on_update: str | None = None
    expression: str | None = None
    line: int = 0


def _parse_fk_action(cur: _Cursor) -> str:
    for words, action in _FK_ACTIONS.items():
        if all((cur.peek(i) is not None and cur.peek(i).is_kw(w)) for i, w in enumerate(words)):  # type: ignore[union-attr]
            cur.pos += len(words)
            return action
    tok = cur.peek()
    raise SchemaParseError(f"line {tok.line if tok else 0}: unsupported referential action")


def _parse_references(cur: _Cursor, pending: _PendingConstraint) -> None:
    pending.ref_table = cur.qualified_name()
    tok = cur.peek()
    if tok is not None and tok.kind == PUNCT and tok.value == "(":
        pending.ref_columns = cur.ident_list()
    while cur.accept_kw("ON"):
        if cur.accept_kw("DELETE"):
            if pending.on_delete is not None:
                raise SchemaParseError(f"line {pending.line}: duplicate ON DELETE")
            pending.on_delete = _parse_fk_action(cur)
        elif cur.accept_kw("UPDATE"):
            if pending.on_update is not None:
                raise SchemaParseError(f"line {pending.line}: duplicate ON UPDATE")
            pending.on_update = _parse_fk_action(cur)
        else:
            raise SchemaParseError(f"line {pending.line}: expected DELETE or UPDATE after ON")


def _parse_check(cur: _Cursor) -> str:
    inner = cur.paren_group()
    if not inner:
        raise SchemaParseError("empty CHECK expression")
    return _join_expr(inner)


def _parse_table_constraint(cur: _Cursor, name: str | None, line: int) -> _PendingConstraint:
    if cur.accept_kw("PRIMARY"):
        cur.expect_kw("KEY")
        pending = _PendingConstraint(name, PRIMARY_KEY, cur.ident_list(), line=line)
    elif cur.accept_kw("UNIQUE"):
        pending = _PendingConstraint(name, UNIQUE, cur.ident_list(), line=line)
    elif cur.accept_kw("FOREIGN"):
        cur.expect_kw("KEY")
        pending = _PendingConstraint(name, FOREIGN_KEY, cur.ident_list(), line=line)
        cur.expect_kw("REFERENCES")
        _parse_references(cur, pending)
    elif cur.accept_kw("CHECK"):
        pending = _PendingConstraint(name, CHECK, expression=_parse_check(cur), line=line)
    else:
        tok = cur.peek()
        raise SchemaParseError(f"line {line}: unsupported table constraint near {tok.value if tok else 'end'!r}")
    if not cur.at_end():
        raise SchemaParseError(f"line {line}: unexpected {cur.peek().value!r} after constraint")  # type: ignore[union-attr]
    return pending


def _parse_column(cur: _Cursor, line: int) -> tuple[Column, list[_PendingConstraint]]:
    name = cur.ident()
    type_tokens: list[_Token] = []
    depth = 0
    while not cur.at_end():
        tok = cur.peek()
        assert tok is not None
        if depth == 0 and tok.is_kw(*_COLUMN_KEYWORDS):
            break
        if tok.kind == PUNCT and tok.value == "(":
            depth += 1
        elif tok.kind == PUNCT and tok.value == ")":
            depth -= 1
        type_tokens.append(cur.next())
    if not type_tokens:
        raise SchemaParseError(f"line {line}: column {name!r} has no type")
    if any(t.kind not in (WORD, NUMBER, PUNCT) for t in type_tokens):
        raise SchemaParseError(f"line {line}: unsupported type for column {name!r}")
    col_type = normalize_type(" ".join(t.value for t in type_tokens))

    nullable: bool | None = None
    default: str | None = None
    pending: list[_PendingConstraint] = []
    constraint_name: str | None = None
    while not cur.at_end():
        if cur.accept_kw("CONSTRAINT"):
            if constraint_name is not None:
                raise SchemaParseError(f"line {line}: dangling CONSTRAINT name")
            constraint_name = cur.ident()
            continue
        if cur.accept_kw("NOT"):
            cur.expect_kw("NULL")
            if nullable is True:
                raise SchemaParseError(f"line {line}: column {name!r} is both NULL and NOT NULL")
            nullable = False
        elif cur.accept_kw("NULL"):
            if nullable is False:
                raise SchemaParseError(f"line {line}: column {name!r} is both NULL and NOT NULL")
            nullable = True
        elif cur.accept_kw("DEFAULT"):
            if default is not None:
                raise SchemaParseError(f"line {line}: column {name!r} has two defaults")
            expr: list[_Token] = []
            depth = 0
            while not cur.at_end():
                tok = cur.peek()
                assert tok is not None
                if depth == 0 and tok.is_kw(*_COLUMN_KEYWORDS) and not (
                    tok.is_kw("NULL") and not expr
                ):
                    break
                if tok.kind == PUNCT and tok.value == "(":
                    depth += 1
                elif tok.kind == PUNCT and tok.value == ")":
                    depth -= 1
                expr.append(cur.next())
            if not expr:
                raise SchemaParseError(f"line {line}: empty DEFAULT for column {name!r}")
            default = _join_expr(expr)
        elif cur.accept_kw("PRIMARY"):
            cur.expect_kw("KEY")
            pending.append(_PendingConstraint(constraint_name, PRIMARY_KEY, (name,), line=line))
        elif cur.accept_kw("UNIQUE"):
            pending.append(_PendingConstraint(constraint_name, UNIQUE, (name,), line=line))
        elif cur.accept_kw("CHECK"):
            pending.append(_PendingConstraint(constraint_name, CHECK, (name,), expression=_parse_check(cur), line=line))
        elif cur.accept_kw("REFERENCES"):
            fk = _PendingConstraint(constraint_name, FOREIGN_KEY, (name,), line=line)
            _parse_references(cur, fk)
            pending.append(fk)
        else:
            tok = cur.peek()
            raise SchemaParseError(f"line {line}: unsupported column option {tok.value if tok else ''!r}")
        constraint_name = None
    if constraint_name is not None:
        raise SchemaParseError(f"line {line}: dangling CONSTRAINT name {constraint_name!r}")
    if default == "NULL":
        default = None
    is_pk = any(p.kind == PRIMARY_KEY for p in pending)
    column = Column(name=name, type=col_type, nullable=False if is_pk else nullable is not False, default=default)
    return column, pending


@dataclass
class _RawTable:
    name: str
    columns: list[Column]
    pending: list[_PendingConstraint]
    line: int


def _parse_create_table(cur: _Cursor, line: int) -> _RawTable:
    cur.accept_kw("TEMP", "TEMPORARY")
    cur.expect_kw("TABLE")
    if cur.accept_kw("IF"):
        cur.expect_kw("NOT")
        cur.expect_kw("EXISTS")
    name = cur.qualified_name()
    body = cur.paren_group()
    if not cur.at_end():
        raise SchemaParseError(f"line {line}: unsupported trailing clause in CREATE TABLE {name}")
    columns: list[Column] = []
    pending: list[_PendingConstraint] = []
    for part in _split_top_level_commas(body):
        if not part:
            raise SchemaParseError(f"line {line}: empty element in CREATE TABLE {name}")
        sub = _Cursor(part)
        first = part[0]
        if first.is_kw("CONSTRAINT"):
            sub.next()
            cname = sub.ident()
            pending.append(_parse_table_constraint(sub, cname, first.line))
        elif first.is_kw("PRIMARY", "UNIQUE", "FOREIGN", "CHECK"):
            pending.append(_parse_table_constraint(sub, None, first.line))
        else:
            column, col_pending = _parse_column(sub, first.line)
            columns.append(column)
            pending.extend(col_pending)
    return _RawTable(name, columns, pending, line)


def _parse_create_index(cur: _Cursor, line: int) -> Index:
    unique = cur.accept_kw("UNIQUE")
    cur.expect_kw("INDEX")
    cur.accept_kw("CONCURRENTLY")
    if cur.accept_kw("IF"):
        cur.expect_kw("NOT")
        cur.expect_kw("EXISTS")
    tok = cur.peek()
    if tok is None or tok.is_kw("ON"):
        raise SchemaParseError(f"line {line}: CREATE INDEX requires an index name")
    name = cur.qualified_name()
    cur.expect_kw("ON")
    cur.accept_kw("ONLY")
    table = cur.qualified_name()
    method = None
    if cur.accept_kw("USING"):
        method = cur.ident().lower()
    inner = cur.paren_group()
    items: list[str] = []
    for part in _split_top_level_commas(inner):
        sub = _Cursor(part)
        if not part:
            raise SchemaParseError(f"line {line}: empty index column in {name}")
        col = sub.ident()
        order = ""
        if sub.accept_kw("ASC"):
            order = ""
        elif sub.accept_kw("DESC"):
            order = "DESC"
        if not sub.at_end():
            raise SchemaParseError(f"line {line}: index {name} supports plain columns with ASC/DESC only")
        items.append(f"{col} {order}".strip())
    where = None
    if cur.accept_kw("WHERE"):
        rest = cur.tokens[cur.pos :]
        if not rest:
            raise SchemaParseError(f"line {line}: empty WHERE in index {name}")
        where = _join_expr(rest)
        cur.pos = len(cur.tokens)
    if not cur.at_end():
        raise SchemaParseError(f"line {line}: unsupported trailing clause in CREATE INDEX {name}")
    return Index(name=name, table=table, columns=tuple(items), unique=unique, method=method, where=where)


def _short(name: str) -> str:
    return name.split(".")[-1]


def _resolve_constraints(raw: _RawTable, pks: dict[str, tuple[str, ...]]) -> tuple[Constraint, ...]:
    explicit = {p.name for p in raw.pending if p.name is not None}
    used: set[str] = set()
    resolved: list[Constraint] = []
    for p in raw.pending:
        name = p.name
        if name is None:
            short = _short(raw.name)
            cols = "_".join(p.columns)
            stem = {
                PRIMARY_KEY: f"{short}_pkey",
                UNIQUE: f"{short}_{cols}_key",
                FOREIGN_KEY: f"{short}_{cols}_fkey",
                CHECK: f"{short}_{cols}_check" if p.columns else f"{short}_check",
            }[p.kind]
            name = stem
            suffix = 1
            while name in used or name in explicit:
                name = f"{stem}{suffix}"
                suffix += 1
        elif name in used:
            raise SchemaValidationError(
                "duplicate_constraint",
                f"table {raw.name}: duplicate constraint name {name!r}",
                table=raw.name,
                name=name,
            )
        used.add(name)
        ref_columns = p.ref_columns
        if p.kind == FOREIGN_KEY and not ref_columns:
            target_pk = pks.get(p.ref_table or "")
            if p.ref_table in pks and not target_pk:
                raise SchemaValidationError(
                    "fk_missing_target_key",
                    f"table {raw.name}: foreign key {name!r} references {p.ref_table} which has no primary key",
                    table=raw.name,
                    name=name,
                )
            ref_columns = target_pk or ()
        resolved.append(
            Constraint(
                name=name,
                kind=p.kind,
                columns=p.columns,
                ref_table=p.ref_table,
                ref_columns=ref_columns,
                on_delete=p.on_delete,
                on_update=p.on_update,
                expression=p.expression,
            )
        )
    return tuple(sorted(resolved, key=lambda c: c.name))


def parse_schema(ddl: str) -> Schema:
    """Parse DDL text into a validated, normalized :class:`Schema`."""
    if not isinstance(ddl, str):
        raise TypeError("ddl must be a string")
    raw_tables: list[_RawTable] = []
    indexes: list[Index] = []
    for statement in _split_statements(_tokenize(ddl)):
        cur = _Cursor(statement)
        line = statement[0].line
        cur.expect_kw("CREATE")
        tok = cur.peek()
        if tok is not None and tok.is_kw("TABLE", "TEMP", "TEMPORARY"):
            raw_tables.append(_parse_create_table(cur, line))
        elif tok is not None and tok.is_kw("INDEX", "UNIQUE"):
            indexes.append(_parse_create_index(cur, line))
        else:
            raise SchemaParseError(f"line {line}: unsupported statement CREATE {tok.value if tok else ''}".rstrip())

    seen: set[str] = set()
    for raw in raw_tables:
        if raw.name in seen:
            raise SchemaValidationError(
                "duplicate_table", f"duplicate table {raw.name!r} (line {raw.line})", table=raw.name, name=raw.name
            )
        seen.add(raw.name)

    pks: dict[str, tuple[str, ...]] = {}
    for raw in raw_tables:
        pk_sets = [p.columns for p in raw.pending if p.kind == PRIMARY_KEY]
        pks[raw.name] = pk_sets[0] if pk_sets else ()

    tables = []
    for raw in raw_tables:
        constraints = _resolve_constraints(raw, pks)
        pk_cols = {c for con in constraints if con.kind == PRIMARY_KEY for c in con.columns}
        columns = tuple(
            Column(col.name, col.type, False, col.default) if col.name in pk_cols else col for col in raw.columns
        )
        tables.append(Table(name=raw.name, columns=columns, constraints=constraints))

    schema = Schema(
        tables=tuple(sorted(tables, key=lambda t: t.name)),
        indexes=tuple(sorted(indexes, key=lambda i: i.name)),
    )
    validate_schema(schema)
    return schema


def build_schema(tables: Iterable[Table], indexes: Iterable[Index] = ()) -> Schema:
    """Assemble a sorted, validated :class:`Schema` from model records."""
    schema = Schema(
        tables=tuple(sorted(tables, key=lambda t: t.name)),
        indexes=tuple(sorted(indexes, key=lambda i: i.name)),
    )
    validate_schema(schema)
    return schema



def validate_schema(schema: Schema) -> None:
    """Raise :class:`SchemaValidationError` unless ``schema`` is consistent."""
    tables: dict[str, Table] = {}
    for table in schema.tables:
        if table.name in tables:
            raise SchemaValidationError(
                "duplicate_table", f"duplicate table {table.name!r}", table=table.name, name=table.name
            )
        tables[table.name] = table

    for table in schema.tables:
        if not table.columns:
            raise SchemaValidationError("empty_table", f"table {table.name} has no columns", table=table.name)
        names: set[str] = set()
        for col in table.columns:
            if col.name in names:
                raise SchemaValidationError(
                    "duplicate_column",
                    f"table {table.name}: duplicate column {col.name!r}",
                    table=table.name,
                    name=col.name,
                )
            names.add(col.name)
        con_names: set[str] = set()
        pk_count = 0
        for con in table.constraints:
            if con.name in con_names:
                raise SchemaValidationError(
                    "duplicate_constraint",
                    f"table {table.name}: duplicate constraint {con.name!r}",
                    table=table.name,
                    name=con.name,
                )
            con_names.add(con.name)
            if con.kind == PRIMARY_KEY:
                pk_count += 1
                if pk_count > 1:
                    raise SchemaValidationError(
                        "duplicate_primary_key",
                        f"table {table.name}: more than one primary key",
                        table=table.name,
                        name=con.name,
                    )
            for col in con.columns:
                if col not in names:
                    raise SchemaValidationError(
                        "unknown_column",
                        f"table {table.name}: constraint {con.name!r} uses unknown column {col!r}",
                        table=table.name,
                        name=con.name,
                    )
            if len(set(con.columns)) != len(con.columns):
                raise SchemaValidationError(
                    "duplicate_column",
                    f"table {table.name}: constraint {con.name!r} repeats a column",
                    table=table.name,
                    name=con.name,
                )
            if con.kind == FOREIGN_KEY:
                target = tables.get(con.ref_table or "")
                if target is None:
                    raise SchemaValidationError(
                        "unknown_fk_table",
                        f"table {table.name}: foreign key {con.name!r} references unknown table {con.ref_table!r}",
                        table=table.name,
                        name=con.name,
                    )
                if not con.ref_columns:
                    raise SchemaValidationError(
                        "fk_missing_target_key",
                        f"table {table.name}: foreign key {con.name!r} has no target columns",
                        table=table.name,
                        name=con.name,
                    )
                for ref in con.ref_columns:
                    if target.column(ref) is None:
                        raise SchemaValidationError(
                            "unknown_fk_column",
                            f"table {table.name}: foreign key {con.name!r} references unknown column "
                            f"{con.ref_table}.{ref}",
                            table=table.name,
                            name=con.name,
                        )
                if len(con.ref_columns) != len(con.columns):
                    raise SchemaValidationError(
                        "fk_arity_mismatch",
                        f"table {table.name}: foreign key {con.name!r} maps {len(con.columns)} column(s) "
                        f"to {len(con.ref_columns)}",
                        table=table.name,
                        name=con.name,
                    )

    index_names: set[str] = set()
    for idx in schema.indexes:
        if idx.name in index_names:
            raise SchemaValidationError(
                "duplicate_index", f"duplicate index {idx.name!r}", table=idx.table, name=idx.name
            )
        index_names.add(idx.name)
        table = tables.get(idx.table)
        if table is None:
            raise SchemaValidationError(
                "unknown_index_table",
                f"index {idx.name!r} is on unknown table {idx.table!r}",
                table=idx.table,
                name=idx.name,
            )
        for col in idx.column_names:
            if table.column(col) is None:
                raise SchemaValidationError(
                    "unknown_column",
                    f"index {idx.name!r} uses unknown column {idx.table}.{col}",
                    table=idx.table,
                    name=idx.name,
                )
