"""Structured DDL parser and normalized SQL schema model.

:func:`parse_schema` turns ``CREATE TABLE`` and ``CREATE [UNIQUE] INDEX``
statements into an immutable :class:`Schema` of :class:`Table`,
:class:`Column`, :class:`Constraint` and :class:`Index` records, then checks it
with :func:`validate_schema`.  Only the Python standard library is used.

Normalization rules, so two spellings of the same schema compare equal:

- identifiers (quoted or bare) are case-folded to lowercase;
- type names are upper-cased, whitespace-collapsed and de-aliased
  (``INT`` -> ``INTEGER``, ``CHARACTER VARYING`` -> ``VARCHAR`` ...);
- inline ``PRIMARY KEY``/``UNIQUE``/``REFERENCES``/``CHECK`` column clauses
  become table constraints, named PostgreSQL-style when unnamed
  (``<table>_pkey``, ``<table>_<cols>_key``, ``<table>_<cols>_fkey``,
  ``<table>_check``);
- primary-key columns are ``NOT NULL``;
- tables, constraints and indexes are sorted by name; columns keep their
  declaration order.

Malformed or unsupported DDL raises :class:`DDLParseError`.  A schema with
duplicate table/column/index/constraint names, references to unknown columns
or invalid foreign-key targets raises :class:`SchemaValidationError`, whose
``code`` identifies the failed rule.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace

__all__ = [
    "CHECK",
    "FOREIGN_KEY",
    "PRIMARY_KEY",
    "UNIQUE",
    "Column",
    "Constraint",
    "DDLParseError",
    "Index",
    "Schema",
    "SchemaValidationError",
    "Table",
    "parse_schema",
    "quote_ident",
    "render_column",
    "render_constraint",
    "render_create_index",
    "render_create_table",
    "validate_schema",
]

PRIMARY_KEY = "primary_key"
UNIQUE = "unique"
FOREIGN_KEY = "foreign_key"
CHECK = "check"

_TYPE_ALIASES = {
    "INT": "INTEGER",
    "INT4": "INTEGER",
    "INT2": "SMALLINT",
    "INT8": "BIGINT",
    "BOOL": "BOOLEAN",
    "CHARACTER VARYING": "VARCHAR",
    "DECIMAL": "NUMERIC",
    "FLOAT4": "REAL",
    "FLOAT8": "DOUBLE PRECISION",
}
_COLUMN_KEYWORDS = frozenset(
    {"NOT", "NULL", "DEFAULT", "PRIMARY", "UNIQUE", "REFERENCES", "CONSTRAINT", "CHECK"}
)
_TABLE_CONSTRAINT_KEYWORDS = frozenset({"CONSTRAINT", "PRIMARY", "UNIQUE", "FOREIGN", "CHECK"})
_FK_ACTIONS = ("CASCADE", "RESTRICT", "NO ACTION", "SET NULL", "SET DEFAULT")
_BARE_IDENT_RE = re.compile(r"[a-z_][a-z0-9_]*")
_TOKEN_RE = re.compile(
    r"""
    (?P<space>\s+)
    | (?P<comment>--[^\n]*|/\*.*?\*/)
    | (?P<string>'(?:[^']|'')*')
    | (?P<quoted>"(?:[^"]|"")+"|`[^`]+`|\[[^\]]+\])
    | (?P<number>\d+(?:\.\d+)?)
    | (?P<word>[A-Za-z_][A-Za-z0-9_$]*)
    | (?P<punct>>=|<=|<>|!=|\|\||::|[(),;.+\-*/%=<>])
    """,
    re.VERBOSE | re.DOTALL,
)


class DDLParseError(ValueError):
    """Raised when DDL text is malformed or uses unsupported syntax."""


class SchemaValidationError(ValueError):
    """Raised when a schema breaks an integrity rule; ``code`` names the rule."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message


@dataclass(frozen=True)
class Column:
    name: str
    data_type: str
    nullable: bool = True
    default: str | None = None


@dataclass(frozen=True)
class Constraint:
    """A table constraint; ``kind`` is primary_key, unique, foreign_key or check."""

    name: str
    kind: str
    columns: tuple[str, ...] = ()
    ref_table: str | None = None
    ref_columns: tuple[str, ...] = ()
    on_delete: str | None = None
    on_update: str | None = None
    expression: str | None = None


@dataclass(frozen=True)
class Table:
    name: str
    columns: tuple[Column, ...]
    constraints: tuple[Constraint, ...] = ()

    def column(self, name: str) -> Column | None:
        return next((col for col in self.columns if col.name == name), None)


@dataclass(frozen=True)
class Index:
    name: str
    table: str
    columns: tuple[str, ...]
    unique: bool = False


@dataclass(frozen=True)
class Schema:
    tables: tuple[Table, ...] = ()
    indexes: tuple[Index, ...] = ()

    def table(self, name: str) -> Table | None:
        return next((table for table in self.tables if table.name == name), None)


@dataclass(frozen=True)
class _Token:
    kind: str
    text: str
    pos: int

    @property
    def upper(self) -> str:
        return self.text.upper() if self.kind == "word" else ""


def _tokenize(ddl: str) -> list[_Token]:
    tokens: list[_Token] = []
    pos = 0
    while pos < len(ddl):
        match = _TOKEN_RE.match(ddl, pos)
        if match is None:
            raise DDLParseError(f"unexpected character {ddl[pos]!r} at offset {pos}")
        kind = match.lastgroup or ""
        if kind not in ("space", "comment"):
            tokens.append(_Token(kind, match.group(), pos))
        pos = match.end()
    return tokens


class _Parser:
    def __init__(self, ddl: str) -> None:
        self._tokens = _tokenize(ddl)
        self._pos = 0

    # -- token helpers -------------------------------------------------
    def _peek(self, offset: int = 0) -> _Token | None:
        index = self._pos + offset
        return self._tokens[index] if index < len(self._tokens) else None

    def _next(self) -> _Token:
        token = self._peek()
        if token is None:
            raise DDLParseError("unexpected end of DDL")
        self._pos += 1
        return token

    def _error(self, expected: str) -> DDLParseError:
        token = self._peek()
        if token is None:
            return DDLParseError(f"expected {expected} but reached end of DDL")
        return DDLParseError(f"expected {expected} but found {token.text!r} at offset {token.pos}")

    def _at_keyword(self, *words: str) -> bool:
        return all(
            (token := self._peek(offset)) is not None and token.upper == word
            for offset, word in enumerate(words)
        )

    def _accept_keyword(self, *words: str) -> bool:
        if self._at_keyword(*words):
            self._pos += len(words)
            return True
        return False

    def _expect_keyword(self, *words: str) -> None:
        if not self._accept_keyword(*words):
            raise self._error(" ".join(words))

    def _at_punct(self, text: str) -> bool:
        token = self._peek()
        return token is not None and token.kind == "punct" and token.text == text

    def _accept_punct(self, text: str) -> bool:
        if self._at_punct(text):
            self._pos += 1
            return True
        return False

    def _expect_punct(self, text: str) -> None:
        if not self._accept_punct(text):
            raise self._error(repr(text))

    def _ident(self) -> str:
        token = self._peek()
        if token is None or token.kind not in ("word", "quoted"):
            raise self._error("identifier")
        self._pos += 1
        if token.kind == "quoted":
            return token.text[1:-1].replace('""', '"').lower()
        return token.text.lower()

    def _ident_list(self) -> tuple[str, ...]:
        self._expect_punct("(")
        names = [self._ident()]
        while self._accept_punct(","):
            names.append(self._ident())
        self._expect_punct(")")
        return tuple(names)

    def _group(self) -> list[_Token]:
        """Consume a balanced parenthesised group, returning its inner tokens."""
        self._expect_punct("(")
        inner: list[_Token] = []
        depth = 1
        while True:
            token = self._next()
            if token.kind == "punct" and token.text == "(":
                depth += 1
            elif token.kind == "punct" and token.text == ")":
                depth -= 1
                if depth == 0:
                    return inner
            inner.append(token)

    # -- statements ----------------------------------------------------
    def parse(self) -> tuple[list[Table], list[Index]]:
        tables: list[Table] = []
        indexes: list[Index] = []
        while self._peek() is not None:
            if self._accept_punct(";"):
                continue
            self._expect_keyword("CREATE")
            if self._accept_keyword("TABLE"):
                tables.append(self._create_table())
            elif self._at_keyword("INDEX") or self._at_keyword("UNIQUE", "INDEX"):
                indexes.append(self._create_index())
            else:
                raise self._error("TABLE, INDEX or UNIQUE INDEX after CREATE")
            if self._peek() is not None:
                self._expect_punct(";")
        return tables, indexes

    def _create_index(self) -> Index:
        unique = self._accept_keyword("UNIQUE")
        self._expect_keyword("INDEX")
        self._accept_keyword("IF", "NOT", "EXISTS")
        name = self._ident()
        self._expect_keyword("ON")
        table = self._ident()
        return Index(name=name, table=table, columns=self._ident_list(), unique=unique)

    def _create_table(self) -> Table:
        self._accept_keyword("IF", "NOT", "EXISTS")
        name = self._ident()
        columns: list[Column] = []
        constraints: list[Constraint] = []
        self._expect_punct("(")
        while True:
            token = self._peek()
            if token is not None and token.upper in _TABLE_CONSTRAINT_KEYWORDS:
                constraints.append(self._table_constraint(name, constraints))
            else:
                columns.append(self._column(name, constraints))
            if not self._accept_punct(","):
                break
        self._expect_punct(")")
        key_columns = {
            col for c in constraints if c.kind == PRIMARY_KEY for col in c.columns
        }
        columns = [
            replace(col, nullable=False) if col.name in key_columns else col for col in columns
        ]
        return Table(
            name=name,
            columns=tuple(columns),
            constraints=tuple(sorted(constraints, key=lambda c: c.name)),
        )

    def _column(self, table: str, constraints: list[Constraint]) -> Column:
        name = self._ident()
        data_type = self._data_type()
        nullable = True
        default: str | None = None
        while not (self._at_punct(",") or self._at_punct(")")):
            constraint_name = self._ident() if self._accept_keyword("CONSTRAINT") else None
            if constraint_name is None and self._accept_keyword("NOT", "NULL"):
                nullable = False
            elif constraint_name is None and self._accept_keyword("NULL"):
                nullable = True
            elif constraint_name is None and self._accept_keyword("DEFAULT"):
                default = self._default_expression()
            else:
                constraints.append(
                    self._constraint_body(table, constraints, constraint_name, (name,))
                )
        return Column(name=name, data_type=data_type, nullable=nullable, default=default)

    def _data_type(self) -> str:
        words: list[str] = []
        while (token := self._peek()) is not None and token.kind == "word":
            if token.upper in _COLUMN_KEYWORDS:
                break
            words.append(token.upper)
            self._pos += 1
        if not words:
            raise self._error("column type")
        base = " ".join(words)
        base = _TYPE_ALIASES.get(base, base)
        if not self._at_punct("("):
            return base
        args = self._group()
        if not args or any(tok.kind != "number" for tok in args[::2]) or any(
            tok.text != "," for tok in args[1::2]
        ):
            raise DDLParseError(f"invalid type arguments for {base}")
        return f"{base}({','.join(tok.text for tok in args[::2])})"

    def _default_expression(self) -> str:
        tokens = [self._next()]
        if tokens[0].kind == "punct" and tokens[0].text in ("(", "-", "+"):
            if tokens[0].text == "(":
                self._pos -= 1
                tokens = [tokens[0], *self._group(), _Token("punct", ")", -1)]
            else:
                tokens.append(self._next())
        while (token := self._peek()) is not None:
            if token.kind == "punct" and token.text in (",", ")"):
                break
            if token.upper in _COLUMN_KEYWORDS:
                break
            if token.kind == "punct" and token.text == "(":
                tokens += [token, *self._group(), _Token("punct", ")", -1)]
                continue
            tokens.append(self._next())
        return _render_expression(tokens)

    def _table_constraint(self, table: str, constraints: list[Constraint]) -> Constraint:
        name = self._ident() if self._accept_keyword("CONSTRAINT") else None
        return self._constraint_body(table, constraints, name, None)

    def _constraint_body(
        self,
        table: str,
        constraints: list[Constraint],
        name: str | None,
        column: tuple[str, ...] | None,
    ) -> Constraint:
        """Parse a constraint clause; ``column`` is set for inline column clauses."""
        if self._accept_keyword("PRIMARY", "KEY"):
            columns = column or self._ident_list()
            return Constraint(name or f"{table}_pkey", PRIMARY_KEY, columns)
        if self._accept_keyword("UNIQUE"):
            columns = column or self._ident_list()
            return Constraint(name or f"{table}_{'_'.join(columns)}_key", UNIQUE, columns)
        if self._accept_keyword("CHECK"):
            expression = _render_expression(self._group())
            if name is None:
                unnamed = sum(1 for c in constraints if c.name.startswith(f"{table}_check"))
                name = f"{table}_check{unnamed or ''}"
            return Constraint(name, CHECK, column or (), expression=expression)
        if column is None:
            self._expect_keyword("FOREIGN", "KEY")
            columns = self._ident_list()
        elif self._at_keyword("REFERENCES"):
            columns = column
        else:
            raise self._error("column constraint")
        self._expect_keyword("REFERENCES")
        ref_table = self._ident()
        ref_columns = self._ident_list()
        actions: dict[str, str] = {}
        while self._accept_keyword("ON"):
            event = self._next().upper
            if event not in ("DELETE", "UPDATE") or event in actions:
                raise DDLParseError(f"invalid ON clause in foreign key on {table!r}")
            action = next((a for a in _FK_ACTIONS if self._accept_keyword(*a.split())), None)
            if action is None:
                raise self._error("foreign-key action")
            actions[event] = action
        return Constraint(
            name or f"{table}_{'_'.join(columns)}_fkey",
            FOREIGN_KEY,
            columns,
            ref_table=ref_table,
            ref_columns=ref_columns,
            on_delete=actions.get("DELETE"),
            on_update=actions.get("UPDATE"),
        )


def _render_expression(tokens: Sequence[_Token]) -> str:
    out: list[str] = []
    previous: _Token | None = None
    previous_unary = False
    unary = True  # a sign here (start, after "(" , "," or an operator) is unary
    for token in tokens:
        text = token.upper if token.kind == "word" else token.text
        if previous is not None and not (
            previous.text == "("
            or text in (")", ",")
            or (text == "(" and previous.kind == "word")
            or (previous.text in ("-", "+") and previous_unary)
        ):
            out.append(" ")
        out.append(text)
        previous, previous_unary = token, unary
        unary = token.kind == "punct" and token.text != ")"
    return "".join(out)


def parse_schema(ddl: str) -> Schema:
    """Parse DDL into a validated, normalized :class:`Schema`."""
    tables, indexes = _Parser(ddl).parse()
    schema = Schema(
        tables=tuple(sorted(tables, key=lambda t: t.name)),
        indexes=tuple(sorted(indexes, key=lambda i: i.name)),
    )
    validate_schema(schema)
    return schema


def _check_unique_names(names: Iterable[str], code: str, label: str) -> None:
    seen: set[str] = set()
    for name in names:
        if name in seen:
            raise SchemaValidationError(code, f"{label} {name!r} is defined more than once")
        seen.add(name)


def _check_columns_exist(table: Table, columns: Iterable[str], owner: str) -> None:
    for column in columns:
        if table.column(column) is None:
            raise SchemaValidationError(
                "unknown_column", f"{owner} references unknown column {table.name}.{column}"
            )


def validate_schema(schema: Schema) -> None:
    """Raise :class:`SchemaValidationError` unless ``schema`` is internally consistent."""
    _check_unique_names((t.name for t in schema.tables), "duplicate_table", "table")
    for table in schema.tables:
        _check_unique_names(
            (c.name for c in table.columns), "duplicate_column", f"column in table {table.name!r}"
        )
        if sum(1 for c in table.constraints if c.kind == PRIMARY_KEY) > 1:
            raise SchemaValidationError(
                "multiple_primary_keys", f"table {table.name!r} declares more than one primary key"
            )
        for constraint in table.constraints:
            _check_columns_exist(table, constraint.columns, f"constraint {constraint.name!r}")
    _check_unique_names(
        (c.name for t in schema.tables for c in t.constraints), "duplicate_constraint", "constraint"
    )
    _check_unique_names((i.name for i in schema.indexes), "duplicate_index", "index")
    tables = {t.name: t for t in schema.tables}
    for index in schema.indexes:
        if index.table not in tables:
            raise SchemaValidationError(
                "unknown_table", f"index {index.name!r} is on unknown table {index.table!r}"
            )
        _check_columns_exist(tables[index.table], index.columns, f"index {index.name!r}")
    for table in schema.tables:
        for constraint in table.constraints:
            if constraint.kind == FOREIGN_KEY:
                _check_foreign_key(schema, table, constraint)


def _check_foreign_key(schema: Schema, table: Table, fk: Constraint) -> None:
    def fail(reason: str) -> SchemaValidationError:
        return SchemaValidationError(
            "invalid_foreign_key", f"foreign key {fk.name!r} on {table.name!r} {reason}"
        )

    target = schema.table(fk.ref_table or "")
    if target is None:
        raise fail(f"references unknown table {fk.ref_table!r}")
    missing = [col for col in fk.ref_columns if target.column(col) is None]
    if missing:
        raise fail(f"references unknown column {target.name}.{missing[0]}")
    if len(fk.columns) != len(fk.ref_columns):
        raise fail("has a different number of local and referenced columns")
    unique_keys = {c.columns for c in target.constraints if c.kind in (PRIMARY_KEY, UNIQUE)}
    unique_keys |= {i.columns for i in schema.indexes if i.table == target.name and i.unique}
    if fk.ref_columns not in unique_keys:
        raise fail(
            f"targets {target.name}({', '.join(fk.ref_columns)}), "
            "which is not a primary key or unique key"
        )


def quote_ident(name: str) -> str:
    """Return ``name`` bare when it is a simple identifier, else double-quoted."""
    if _BARE_IDENT_RE.fullmatch(name):
        return name
    return '"' + name.replace('"', '""') + '"'


def _ident_list(names: Iterable[str]) -> str:
    return "(" + ", ".join(quote_ident(name) for name in names) + ")"


def render_column(column: Column) -> str:
    parts = [quote_ident(column.name), column.data_type]
    if not column.nullable:
        parts.append("NOT NULL")
    if column.default is not None:
        parts.append(f"DEFAULT {column.default}")
    return " ".join(parts)


def render_constraint(constraint: Constraint) -> str:
    """Render ``CONSTRAINT name ...`` as used in CREATE/ALTER TABLE."""
    head = f"CONSTRAINT {quote_ident(constraint.name)}"
    if constraint.kind == PRIMARY_KEY:
        return f"{head} PRIMARY KEY {_ident_list(constraint.columns)}"
    if constraint.kind == UNIQUE:
        return f"{head} UNIQUE {_ident_list(constraint.columns)}"
    if constraint.kind == CHECK:
        return f"{head} CHECK ({constraint.expression})"
    sql = (
        f"{head} FOREIGN KEY {_ident_list(constraint.columns)} "
        f"REFERENCES {quote_ident(constraint.ref_table or '')} {_ident_list(constraint.ref_columns)}"
    )
    if constraint.on_delete:
        sql += f" ON DELETE {constraint.on_delete}"
    if constraint.on_update:
        sql += f" ON UPDATE {constraint.on_update}"
    return sql


def render_create_table(table: Table, *, include_foreign_keys: bool = True) -> str:
    items = [render_column(col) for col in table.columns]
    items += [
        render_constraint(c)
        for c in table.constraints
        if include_foreign_keys or c.kind != FOREIGN_KEY
    ]
    body = ",\n".join(f"    {item}" for item in items)
    return f"CREATE TABLE {quote_ident(table.name)} (\n{body}\n);"


def render_create_index(index: Index) -> str:
    unique = "UNIQUE " if index.unique else ""
    return (
        f"CREATE {unique}INDEX {quote_ident(index.name)} "
        f"ON {quote_ident(index.table)} {_ident_list(index.columns)};"
    )
