"""Parse ``CREATE TABLE`` / ``CREATE INDEX`` DDL into a normalized schema model.

:func:`parse_schema` accepts a PostgreSQL-flavoured subset of DDL:

- ``CREATE TABLE [IF NOT EXISTS] name (...)`` with column definitions
  (``NOT NULL``, ``NULL``, ``DEFAULT expr``, ``PRIMARY KEY``, ``UNIQUE``,
  ``REFERENCES table [(columns)] [ON DELETE|UPDATE action]``, ``CHECK (expr)``,
  each optionally named with ``CONSTRAINT name``) and table constraints
  (``PRIMARY KEY``, ``UNIQUE``, ``FOREIGN KEY ... REFERENCES ...``, ``CHECK``);
- ``CREATE [UNIQUE] INDEX [IF NOT EXISTS] name ON table (columns)``.

The result is normalized so that equivalent spellings compare equal:
unquoted identifiers are lower-cased, type aliases are canonicalised
(``INT`` -> ``INTEGER``, ``CHARACTER VARYING`` -> ``VARCHAR`` ...), column
constraints become table constraints with deterministic default names
(``<table>_pkey``, ``<table>_<cols>_key``, ``<table>_<cols>_fkey``,
``<table>_check``) and primary-key columns are ``NOT NULL``.

Building a :class:`Table` or :class:`Schema` validates it and fails closed by
raising :class:`SchemaValidationError`, whose ``code`` is one of
:data:`ERROR_CODES`. Only the Python standard library is used.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace

__all__ = [
    "CHECK",
    "CONSTRAINT_KINDS",
    "ERROR_CODES",
    "FOREIGN_KEY",
    "PRIMARY_KEY",
    "UNIQUE",
    "Column",
    "Constraint",
    "Index",
    "Schema",
    "SchemaValidationError",
    "Table",
    "parse_schema",
    "quote_ident",
]

PRIMARY_KEY = "primary_key"
UNIQUE = "unique"
FOREIGN_KEY = "foreign_key"
CHECK = "check"
CONSTRAINT_KINDS = (PRIMARY_KEY, UNIQUE, FOREIGN_KEY, CHECK)

ERROR_CODES = (
    "syntax_error",
    "duplicate_table",
    "duplicate_column",
    "duplicate_constraint",
    "duplicate_index",
    "multiple_primary_keys",
    "unknown_table",
    "unknown_column",
    "invalid_foreign_key",
)


class SchemaValidationError(ValueError):
    """The DDL or schema model is invalid; ``code`` names the problem."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message


_RESERVED = frozenset(
    "ALL AND CHECK COLUMN CONSTRAINT CREATE DEFAULT FOREIGN FROM GROUP INDEX KEY NOT NULL "
    "ON OR ORDER PRIMARY REFERENCES SELECT TABLE TO UNIQUE USER WHERE".split()
)
_PLAIN_IDENT_RE = re.compile(r"[a-z_][a-z0-9_]*")


def quote_ident(name: str) -> str:
    """Return ``name`` as a SQL identifier, double-quoted only when needed."""
    if _PLAIN_IDENT_RE.fullmatch(name) and name.upper() not in _RESERVED:
        return name
    return '"' + name.replace('"', '""') + '"'


def _ident_list(names: tuple[str, ...]) -> str:
    return ", ".join(quote_ident(name) for name in names)


@dataclass(frozen=True)
class Column:
    """A column: ``data_type`` is canonical, ``default`` is normalized SQL text."""

    name: str
    data_type: str
    nullable: bool = True
    default: str | None = None

    def to_sql(self) -> str:
        sql = f"{quote_ident(self.name)} {self.data_type}"
        if not self.nullable:
            sql += " NOT NULL"
        if self.default is not None:
            sql += f" DEFAULT {self.default}"
        return sql


@dataclass(frozen=True)
class Constraint:
    """A named table constraint; ``kind`` is one of :data:`CONSTRAINT_KINDS`.

    ``ref_table``, ``ref_columns``, ``on_delete`` and ``on_update`` apply to
    foreign keys; ``expression`` applies to checks.
    """

    name: str
    kind: str
    columns: tuple[str, ...] = ()
    ref_table: str | None = None
    ref_columns: tuple[str, ...] = ()
    on_delete: str | None = None
    on_update: str | None = None
    expression: str | None = None

    def to_sql(self) -> str:
        prefix = f"CONSTRAINT {quote_ident(self.name)} "
        if self.kind == CHECK:
            return f"{prefix}CHECK ({self.expression})"
        if self.kind == PRIMARY_KEY:
            return f"{prefix}PRIMARY KEY ({_ident_list(self.columns)})"
        if self.kind == UNIQUE:
            return f"{prefix}UNIQUE ({_ident_list(self.columns)})"
        sql = (
            f"{prefix}FOREIGN KEY ({_ident_list(self.columns)}) "
            f"REFERENCES {quote_ident(self.ref_table or '')} ({_ident_list(self.ref_columns)})"
        )
        if self.on_delete:
            sql += f" ON DELETE {self.on_delete}"
        if self.on_update:
            sql += f" ON UPDATE {self.on_update}"
        return sql


@dataclass(frozen=True)
class Index:
    """A ``CREATE [UNIQUE] INDEX`` on ``table`` over ``columns``."""

    name: str
    table: str
    columns: tuple[str, ...]
    unique: bool = False

    def to_sql(self) -> str:
        unique = "UNIQUE " if self.unique else ""
        return (
            f"CREATE {unique}INDEX {quote_ident(self.name)} "
            f"ON {quote_ident(self.table)} ({_ident_list(self.columns)});"
        )


@dataclass(frozen=True)
class Table:
    """A table; construction rejects duplicate or dangling column references."""

    name: str
    columns: tuple[Column, ...]
    constraints: tuple[Constraint, ...] = ()

    def __post_init__(self) -> None:
        _require_unique([column.name for column in self.columns], "duplicate_column", f"table {self.name!r}")
        _require_unique(
            [constraint.name for constraint in self.constraints], "duplicate_constraint", f"table {self.name!r}"
        )
        if sum(constraint.kind == PRIMARY_KEY for constraint in self.constraints) > 1:
            raise SchemaValidationError("multiple_primary_keys", f"table {self.name!r} declares more than one primary key")
        for constraint in self.constraints:
            if constraint.kind not in CONSTRAINT_KINDS:
                raise SchemaValidationError("syntax_error", f"unknown constraint kind {constraint.kind!r}")
            for column in constraint.columns:
                if self.column(column) is None:
                    code = "invalid_foreign_key" if constraint.kind == FOREIGN_KEY else "unknown_column"
                    raise SchemaValidationError(
                        code, f"constraint {constraint.name!r} uses unknown column {self.name}.{column}"
                    )

    def column(self, name: str) -> Column | None:
        return next((column for column in self.columns if column.name == name), None)

    def constraint(self, name: str) -> Constraint | None:
        return next((constraint for constraint in self.constraints if constraint.name == name), None)

    def to_sql(self, include_foreign_keys: bool = True) -> str:
        parts = [column.to_sql() for column in self.columns]
        parts += [
            constraint.to_sql()
            for constraint in self.constraints
            if include_foreign_keys or constraint.kind != FOREIGN_KEY
        ]
        body = ",\n".join(f"  {part}" for part in parts)
        return f"CREATE TABLE {quote_ident(self.name)} (\n{body}\n);"


@dataclass(frozen=True)
class Schema:
    """A set of tables and indexes; construction validates cross-table references."""

    tables: tuple[Table, ...]
    indexes: tuple[Index, ...] = ()

    def __post_init__(self) -> None:
        _require_unique([table.name for table in self.tables], "duplicate_table", "schema")
        _require_unique([index.name for index in self.indexes], "duplicate_index", "schema")
        for index in self.indexes:
            table = self.table(index.table)
            if table is None:
                raise SchemaValidationError("unknown_table", f"index {index.name!r} is on unknown table {index.table!r}")
            for column in index.columns:
                if table.column(column) is None:
                    raise SchemaValidationError(
                        "unknown_column", f"index {index.name!r} uses unknown column {index.table}.{column}"
                    )
        for table in self.tables:
            for constraint in table.constraints:
                if constraint.kind == FOREIGN_KEY:
                    self._validate_foreign_key(table, constraint)

    def table(self, name: str) -> Table | None:
        return next((table for table in self.tables if table.name == name), None)

    def _validate_foreign_key(self, table: Table, constraint: Constraint) -> None:
        where = f"foreign key {constraint.name!r} on {table.name!r}"
        target = self.table(constraint.ref_table or "")
        if target is None:
            raise SchemaValidationError("invalid_foreign_key", f"{where} references unknown table {constraint.ref_table!r}")
        if len(constraint.ref_columns) != len(constraint.columns):
            raise SchemaValidationError("invalid_foreign_key", f"{where} has mismatched column counts")
        for column in constraint.ref_columns:
            if target.column(column) is None:
                raise SchemaValidationError(
                    "invalid_foreign_key", f"{where} references unknown column {target.name}.{column}"
                )
        wanted = set(constraint.ref_columns)
        unique_keys = [set(c.columns) for c in target.constraints if c.kind in (PRIMARY_KEY, UNIQUE)]
        unique_keys += [set(i.columns) for i in self.indexes if i.unique and i.table == target.name]
        if wanted not in unique_keys:
            raise SchemaValidationError(
                "invalid_foreign_key", f"{where} references columns of {target.name!r} that are not a unique key"
            )


def _require_unique(names: list[str], code: str, where: str) -> None:
    seen: set[str] = set()
    for name in names:
        if name in seen:
            raise SchemaValidationError(code, f"{name!r} is declared more than once in {where}")
        seen.add(name)


# --- tokenizer -------------------------------------------------------------

_TOKEN_RE = re.compile(
    r"""
      (?P<ws>\s+)
    | (?P<comment>--[^\n]*|/\*.*?\*/)
    | (?P<string>'(?:[^']|'')*')
    | (?P<quoted>"(?:[^"]|"")+"|`[^`]+`)
    | (?P<number>\d+(?:\.\d+)?)
    | (?P<word>[A-Za-z_][A-Za-z0-9_$]*)
    | (?P<punct>::|<=|>=|<>|!=|\|\||[(),;.=<>+\-*/%])
    """,
    re.VERBOSE | re.DOTALL,
)


@dataclass(frozen=True)
class _Token:
    kind: str
    text: str
    pos: int

    def is_keyword(self, *words: str) -> bool:
        return self.kind == "word" and self.text.upper() in words


def _tokenize(ddl: str) -> list[_Token]:
    tokens: list[_Token] = []
    pos = 0
    while pos < len(ddl):
        match = _TOKEN_RE.match(ddl, pos)
        if match is None:
            raise SchemaValidationError("syntax_error", f"unexpected character {ddl[pos]!r} at offset {pos}")
        kind = match.lastgroup or ""
        if kind not in ("ws", "comment"):
            tokens.append(_Token(kind, match.group(), pos))
        pos = match.end()
    return tokens


# --- parser ----------------------------------------------------------------

_TYPE_ALIASES = {
    "INT": "INTEGER",
    "INT4": "INTEGER",
    "INT2": "SMALLINT",
    "INT8": "BIGINT",
    "BOOL": "BOOLEAN",
    "FLOAT4": "REAL",
    "FLOAT8": "DOUBLE PRECISION",
    "CHARACTER VARYING": "VARCHAR",
    "DECIMAL": "NUMERIC",
    "TIMESTAMPTZ": "TIMESTAMP WITH TIME ZONE",
}
# Keywords that end a column type or a DEFAULT expression.
_COLUMN_KEYWORDS = ("CONSTRAINT", "NOT", "NULL", "DEFAULT", "PRIMARY", "UNIQUE", "REFERENCES", "CHECK")
_TABLE_CONSTRAINT_KEYWORDS = ("CONSTRAINT", "PRIMARY", "UNIQUE", "FOREIGN", "CHECK")
_FK_ACTIONS = ("CASCADE", "RESTRICT", "SET NULL", "SET DEFAULT", "NO ACTION")
_EXPRESSION_KEYWORDS = frozenset({"and", "or", "not", "in", "is", "like", "between"})


def _join_expression(parts: list[str]) -> str:
    text = ""
    previous = ""
    for part in parts:
        glued = (
            not text
            or part in (")", ",", ".", "::")
            or previous in ("(", ".", "::")
            or (part == "(" and previous[:1].isalpha() and previous not in _EXPRESSION_KEYWORDS)
        )
        text += part if glued else f" {part}"
        previous = part
    return text


@dataclass
class _PendingTable:
    name: str
    columns: list[Column]
    # (explicit name or None, constraint without a name, column-level check column)
    constraints: list[tuple[str | None, Constraint, str | None]]


class _Parser:
    def __init__(self, tokens: list[_Token]) -> None:
        self._tokens = tokens
        self._pos = 0

    # token helpers

    def _peek(self) -> _Token | None:
        return self._tokens[self._pos] if self._pos < len(self._tokens) else None

    def _next(self, expected: str) -> _Token:
        token = self._peek()
        if token is None:
            raise SchemaValidationError("syntax_error", f"unexpected end of input, expected {expected}")
        self._pos += 1
        return token

    def _fail(self, expected: str) -> SchemaValidationError:
        token = self._peek()
        if token is None:
            return SchemaValidationError("syntax_error", f"unexpected end of input, expected {expected}")
        return SchemaValidationError("syntax_error", f"expected {expected} at offset {token.pos}, found {token.text!r}")

    def _accept(self, *words: str) -> bool:
        """Consume the keyword sequence ``words`` if it comes next."""
        end = self._pos + len(words)
        window = self._tokens[self._pos : end]
        if len(window) == len(words) and all(t.is_keyword(w) for t, w in zip(window, words)):
            self._pos = end
            return True
        return False

    def _expect(self, *words: str) -> None:
        if not self._accept(*words):
            raise self._fail(" ".join(words))

    def _accept_punct(self, text: str) -> bool:
        token = self._peek()
        if token is not None and token.kind == "punct" and token.text == text:
            self._pos += 1
            return True
        return False

    def _expect_punct(self, text: str) -> None:
        if not self._accept_punct(text):
            raise self._fail(repr(text))

    def _identifier(self) -> str:
        token = self._next("an identifier")
        if token.kind == "word":
            return token.text.lower()
        if token.kind == "quoted":
            if token.text[0] == "`":
                return token.text[1:-1]
            return token.text[1:-1].replace('""', '"')
        self._pos -= 1
        raise self._fail("an identifier")

    def _identifier_list(self) -> tuple[str, ...]:
        self._expect_punct("(")
        names = [self._identifier()]
        while self._accept_punct(","):
            names.append(self._identifier())
        self._expect_punct(")")
        return tuple(names)

    def _parenthesized_expression(self) -> str:
        self._expect_punct("(")
        parts: list[str] = []
        depth = 0
        while True:
            token = self._next("')'")
            if token.text == ")" and token.kind == "punct":
                if depth == 0:
                    break
                depth -= 1
            elif token.text == "(" and token.kind == "punct":
                depth += 1
            parts.append(token.text.lower() if token.kind == "word" else token.text)
        if not parts:
            raise SchemaValidationError("syntax_error", "empty expression")
        return _join_expression(parts)

    # statements

    def parse(self) -> Schema:
        tables: list[_PendingTable] = []
        indexes: list[Index] = []
        while self._peek() is not None:
            if self._accept_punct(";"):
                continue
            self._expect("CREATE")
            if self._accept("TABLE"):
                tables.append(self._create_table())
            elif self._accept("UNIQUE", "INDEX"):
                indexes.append(self._create_index(unique=True))
            elif self._accept("INDEX"):
                indexes.append(self._create_index(unique=False))
            else:
                raise self._fail("TABLE, INDEX or UNIQUE INDEX")
            if self._peek() is not None:
                self._expect_punct(";")
        return _build_schema(tables, indexes)

    def _create_index(self, unique: bool) -> Index:
        self._accept("IF", "NOT", "EXISTS")
        name = self._identifier()
        self._expect("ON")
        table = self._identifier()
        return Index(name=name, table=table, columns=self._identifier_list(), unique=unique)

    def _create_table(self) -> _PendingTable:
        self._accept("IF", "NOT", "EXISTS")
        pending = _PendingTable(name=self._identifier(), columns=[], constraints=[])
        self._expect_punct("(")
        while True:
            token = self._peek()
            if token is not None and token.is_keyword(*_TABLE_CONSTRAINT_KEYWORDS):
                self._table_constraint(pending)
            else:
                self._column(pending)
            if not self._accept_punct(","):
                break
        self._expect_punct(")")
        return pending

    def _table_constraint(self, pending: _PendingTable) -> None:
        name = self._identifier() if self._accept("CONSTRAINT") else None
        if self._accept("PRIMARY", "KEY"):
            constraint = Constraint("", PRIMARY_KEY, self._identifier_list())
        elif self._accept("UNIQUE"):
            constraint = Constraint("", UNIQUE, self._identifier_list())
        elif self._accept("FOREIGN", "KEY"):
            constraint = self._references(self._identifier_list())
        elif self._accept("CHECK"):
            constraint = Constraint("", CHECK, expression=self._parenthesized_expression())
        else:
            raise self._fail("PRIMARY KEY, UNIQUE, FOREIGN KEY or CHECK")
        pending.constraints.append((name, constraint, None))

    def _references(self, columns: tuple[str, ...]) -> Constraint:
        self._expect("REFERENCES")
        ref_table = self._identifier()
        token = self._peek()
        ref_columns = self._identifier_list() if token is not None and token.text == "(" else ()
        actions: dict[str, str] = {}
        while self._accept("ON"):
            event = "DELETE" if self._accept("DELETE") else "UPDATE" if self._accept("UPDATE") else None
            if event is None:
                raise self._fail("DELETE or UPDATE")
            action = next((a for a in _FK_ACTIONS if self._accept(*a.split())), None)
            if action is None:
                raise self._fail("a foreign-key action")
            actions[event] = action
        return Constraint(
            "",
            FOREIGN_KEY,
            columns,
            ref_table=ref_table,
            ref_columns=ref_columns,
            on_delete=actions.get("DELETE"),
            on_update=actions.get("UPDATE"),
        )

    def _data_type(self) -> str:
        words: list[str] = []
        args = ""
        while True:
            token = self._peek()
            if token is None or token.kind != "word" or token.is_keyword(*_COLUMN_KEYWORDS):
                break
            words.append(token.text.upper())
            self._pos += 1
            token = self._peek()
            if token is not None and token.text == "(":
                self._pos += 1
                values = [self._next("a type argument").text]
                while self._accept_punct(","):
                    values.append(self._next("a type argument").text)
                self._expect_punct(")")
                args = "(" + ",".join(values) + ")"
        if not words:
            raise self._fail("a column type")
        base = " ".join(words)
        return _TYPE_ALIASES.get(base, base) + args

    def _default_expression(self) -> str:
        parts: list[str] = []
        depth = 0
        while True:
            token = self._peek()
            if token is None:
                break
            if depth == 0 and (token.text in (",", ")") or (parts and token.is_keyword(*_COLUMN_KEYWORDS))):
                break
            if token.text == "(":
                depth += 1
            elif token.text == ")":
                depth -= 1
            parts.append(token.text.lower() if token.kind == "word" else token.text)
            self._pos += 1
        if not parts:
            raise self._fail("a DEFAULT expression")
        return _join_expression(parts)

    def _column(self, pending: _PendingTable) -> None:
        name = self._identifier()
        data_type = self._data_type()
        nullable = True
        default = None
        while True:
            token = self._peek()
            if token is None or token.text in (",", ")"):
                break
            constraint_name = self._identifier() if self._accept("CONSTRAINT") else None
            if self._accept("NOT", "NULL"):
                nullable = False
            elif self._accept("NULL"):
                nullable = True
            elif self._accept("DEFAULT"):
                default = self._default_expression()
            elif self._accept("PRIMARY", "KEY"):
                pending.constraints.append((constraint_name, Constraint("", PRIMARY_KEY, (name,)), None))
            elif self._accept("UNIQUE"):
                pending.constraints.append((constraint_name, Constraint("", UNIQUE, (name,)), None))
            elif self._accept("CHECK"):
                check = Constraint("", CHECK, expression=self._parenthesized_expression())
                pending.constraints.append((constraint_name, check, name))
            elif token.is_keyword("REFERENCES"):
                pending.constraints.append((constraint_name, self._references((name,)), None))
            else:
                raise self._fail("a column constraint")
        pending.columns.append(Column(name=name, data_type=data_type, nullable=nullable, default=default))


def _default_constraint_name(table: str, constraint: Constraint, check_column: str | None) -> str:
    if constraint.kind == PRIMARY_KEY:
        return f"{table}_pkey"
    if constraint.kind == CHECK:
        return f"{table}_{check_column}_check" if check_column else f"{table}_check"
    suffix = "key" if constraint.kind == UNIQUE else "fkey"
    return f"{table}_{'_'.join(constraint.columns)}_{suffix}"


def _finish_table(pending: _PendingTable) -> Table:
    explicit = {name for name, _, _ in pending.constraints if name is not None}
    used: set[str] = set()
    constraints: list[Constraint] = []
    for name, constraint, check_column in pending.constraints:
        if name is None:
            base = _default_constraint_name(pending.name, constraint, check_column)
            name, counter = base, 1
            while name in used or name in explicit:
                name, counter = f"{base}{counter}", counter + 1
        used.add(name)
        constraints.append(replace(constraint, name=name))
    primary_columns = {column for c in constraints if c.kind == PRIMARY_KEY for column in c.columns}
    columns = tuple(
        replace(column, nullable=False) if column.name in primary_columns else column for column in pending.columns
    )
    return Table(name=pending.name, columns=columns, constraints=tuple(constraints))


def _resolve_implicit_references(tables: list[Table]) -> list[Table]:
    """Point ``REFERENCES t`` without a column list at ``t``'s primary key."""
    primary_keys = {
        table.name: c.columns for table in tables for c in table.constraints if c.kind == PRIMARY_KEY
    }
    resolved: list[Table] = []
    for table in tables:
        constraints = []
        for constraint in table.constraints:
            if constraint.kind == FOREIGN_KEY and not constraint.ref_columns:
                target_key = primary_keys.get(constraint.ref_table or "")
                if target_key is None:
                    raise SchemaValidationError(
                        "invalid_foreign_key",
                        f"foreign key {constraint.name!r} on {table.name!r} references "
                        f"{constraint.ref_table!r}, which has no primary key",
                    )
                constraint = replace(constraint, ref_columns=target_key)
            constraints.append(constraint)
        resolved.append(replace(table, constraints=tuple(constraints)))
    return resolved


def _build_schema(pending_tables: list[_PendingTable], indexes: list[Index]) -> Schema:
    tables = _resolve_implicit_references([_finish_table(pending) for pending in pending_tables])
    return Schema(tables=tuple(tables), indexes=tuple(indexes))


def parse_schema(ddl: str) -> Schema:
    """Parse ``ddl`` into a validated :class:`Schema`.

    Raises :class:`SchemaValidationError` on syntax errors, duplicate
    table/column/constraint/index names, or dangling references.
    """
    return _Parser(_tokenize(ddl)).parse()
