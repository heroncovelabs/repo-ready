"""Structured DDL parser and normalized SQL schema model.

Pure standard library and purely static: SQL text is tokenised and parsed,
never executed.

:func:`parse_schema` turns a sequence of ``CREATE TABLE`` and ``CREATE [UNIQUE]
INDEX`` statements into a :class:`Schema` of :class:`Table`, :class:`Column`,
:class:`Constraint` and :class:`Index` records, then validates it with
:func:`validate_schema`.  The dialect is PostgreSQL-flavoured DDL.

Normalization
-------------
- Identifiers (bare or double-quoted/backticked) are lower-cased; a
  schema-qualified name such as ``public.users`` keeps its dots.
- Type names are upper-cased with whitespace collapsed and common aliases
  folded (``INT`` -> ``INTEGER``, ``CHARACTER VARYING`` -> ``VARCHAR``,
  ``DECIMAL`` -> ``NUMERIC`` ...), so ``varchar( 20 )`` becomes ``VARCHAR(20)``.
- Inline ``PRIMARY KEY``, ``UNIQUE``, ``REFERENCES`` and ``CHECK`` column
  constraints become table-level :class:`Constraint` records.  Unnamed
  constraints get PostgreSQL-style names (``users_pkey``, ``users_email_key``,
  ``orders_user_id_fkey``, ``orders_check``).
- Primary-key columns are ``NOT NULL``.  A ``REFERENCES`` clause without a
  column list targets the referenced table's primary key.
- Tables and indexes are sorted by name and constraints by name; columns keep
  their declared order because it is significant for ``CREATE TABLE``.

Validation
----------
:func:`validate_schema` fails closed with :class:`SchemaValidationError`, whose
``code`` is one of :data:`VALIDATION_CODES`: duplicate table, column,
constraint or index names, more than one primary key, constraints or indexes
naming unknown tables/columns, and foreign keys whose target table or columns
do not exist, whose column counts differ, or whose target columns are not
covered by a primary key, unique constraint or unique index.  Malformed or
unsupported SQL raises :class:`SchemaParseError`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace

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
    "parse_schema",
    "validate_schema",
]

PRIMARY_KEY = "primary_key"
UNIQUE = "unique"
FOREIGN_KEY = "foreign_key"
CHECK = "check"

#: Constraint kinds understood by the model.
CONSTRAINT_KINDS: tuple[str, ...] = (PRIMARY_KEY, UNIQUE, FOREIGN_KEY, CHECK)

#: Codes a :class:`SchemaValidationError` can carry.
VALIDATION_CODES: tuple[str, ...] = (
    "duplicate_table",
    "duplicate_column",
    "duplicate_constraint",
    "duplicate_index",
    "multiple_primary_keys",
    "unknown_table",
    "unknown_column",
    "invalid_foreign_key",
)


class SchemaError(ValueError):
    """Base class for schema parse and validation failures."""


class SchemaParseError(SchemaError):
    """The DDL text is malformed or uses an unsupported construct."""


class SchemaValidationError(SchemaError):
    """The schema is structurally invalid; ``code`` names the violated rule."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code


@dataclass(frozen=True)
class Column:
    name: str
    data_type: str
    nullable: bool = True
    default: str | None = None


@dataclass(frozen=True)
class Constraint:
    name: str
    kind: str
    columns: tuple[str, ...] = ()
    ref_table: str | None = None
    ref_columns: tuple[str, ...] = ()
    on_delete: str | None = None
    on_update: str | None = None
    expression: str | None = None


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
    constraints: tuple[Constraint, ...] = ()

    def column(self, name: str) -> Column | None:
        return next((column for column in self.columns if column.name == name), None)

    @property
    def primary_key(self) -> Constraint | None:
        return next((c for c in self.constraints if c.kind == PRIMARY_KEY), None)


@dataclass(frozen=True)
class Schema:
    tables: tuple[Table, ...] = ()
    indexes: tuple[Index, ...] = ()

    def table(self, name: str) -> Table | None:
        return next((table for table in self.tables if table.name == name), None)


_TOKEN = re.compile(
    r"""
    (?P<space>\s+|--[^\n]*|/\*.*?\*/)
    |(?P<string>'(?:[^']|'')*')
    |(?P<quoted>"(?:[^"]|"")+"|`[^`]+`)
    |(?P<number>\d+(?:\.\d+)?)
    |(?P<word>[A-Za-z_][A-Za-z0-9_$]*)
    |(?P<punct>::|<>|<=|>=|!=|\|\||[(),;.=<>+\-*/%])
    """,
    re.VERBOSE | re.DOTALL,
)

_TYPE_ALIASES = {
    "INT": "INTEGER",
    "INT4": "INTEGER",
    "INT2": "SMALLINT",
    "INT8": "BIGINT",
    "BOOL": "BOOLEAN",
    "FLOAT4": "REAL",
    "FLOAT8": "DOUBLE PRECISION",
    "DECIMAL": "NUMERIC",
    "CHARACTER VARYING": "VARCHAR",
}

#: Words that end a column's type or ``DEFAULT`` expression.
_COLUMN_KEYWORDS = frozenset(
    {"NOT", "NULL", "DEFAULT", "PRIMARY", "UNIQUE", "REFERENCES", "CHECK", "CONSTRAINT"}
)
_TABLE_CONSTRAINT_KEYWORDS = frozenset({"CONSTRAINT", "PRIMARY", "UNIQUE", "FOREIGN", "CHECK"})


@dataclass(frozen=True)
class _Token:
    kind: str
    value: str

    @property
    def keyword(self) -> str:
        return self.value.upper() if self.kind == "word" else ""


def _tokenize(sql: str) -> list[_Token]:
    tokens: list[_Token] = []
    position = 0
    while position < len(sql):
        match = _TOKEN.match(sql, position)
        if match is None:
            raise SchemaParseError(f"unexpected character {sql[position]!r} at offset {position}")
        position = match.end()
        kind = match.lastgroup or ""
        if kind != "space":
            tokens.append(_Token(kind, match.group()))
    return tokens


def _join_tokens(tokens: list[_Token]) -> str:
    """Render expression tokens as compact, deterministic SQL text."""
    text = ""
    previous: _Token | None = None
    for token in tokens:
        value = token.value.lower() if token.kind == "word" else token.value
        call = value == "(" and previous is not None and previous.kind == "word"
        if previous is not None and previous.value != "(" and value not in {")", ","} and not call:
            text += " "
        text += value
        previous = token
    return text


class _Parser:
    def __init__(self, sql: str) -> None:
        self.tokens = _tokenize(sql)
        self.pos = 0
        self.tables: list[Table] = []
        self.indexes: list[Index] = []

    def peek(self) -> _Token | None:
        return self.tokens[self.pos] if self.pos < len(self.tokens) else None

    def next(self) -> _Token:
        token = self.peek()
        if token is None:
            raise SchemaParseError("unexpected end of input")
        self.pos += 1
        return token

    def at_keyword(self, *words: str) -> bool:
        token = self.peek()
        return token is not None and token.keyword in words

    def at_punct(self, punct: str) -> bool:
        token = self.peek()
        return token is not None and token.kind == "punct" and token.value == punct

    def accept_keyword(self, *words: str) -> bool:
        if self.at_keyword(*words):
            self.pos += 1
            return True
        return False

    def accept_punct(self, punct: str) -> bool:
        if self.at_punct(punct):
            self.pos += 1
            return True
        return False

    def expect_keyword(self, *words: str) -> str:
        token = self.next()
        if token.keyword not in words:
            raise SchemaParseError(f"expected {' or '.join(words)}, found {token.value!r}")
        return token.keyword

    def expect_punct(self, punct: str) -> None:
        token = self.next()
        if token.kind != "punct" or token.value != punct:
            raise SchemaParseError(f"expected {punct!r}, found {token.value!r}")

    def identifier(self) -> str:
        token = self.next()
        if token.kind == "word":
            return token.value.lower()
        if token.kind == "quoted":
            return token.value[1:-1].replace('""', '"').lower()
        raise SchemaParseError(f"expected identifier, found {token.value!r}")

    def qualified_name(self) -> str:
        parts = [self.identifier()]
        while self.accept_punct("."):
            parts.append(self.identifier())
        return ".".join(parts)

    def identifier_list(self) -> tuple[str, ...]:
        self.expect_punct("(")
        names = [self.identifier()]
        while self.accept_punct(","):
            names.append(self.identifier())
        self.expect_punct(")")
        return tuple(names)

    def group(self) -> list[_Token]:
        """Consume a balanced parenthesised group, returning it with its parens."""
        start = self.pos
        self.expect_punct("(")
        depth = 1
        while depth:
            token = self.next()
            if token.kind == "punct" and token.value in "()":
                depth += 1 if token.value == "(" else -1
        return self.tokens[start : self.pos]

    def parse(self) -> Schema:
        while self.peek() is not None:
            if self.accept_punct(";"):
                continue
            self.expect_keyword("CREATE")
            if self.accept_keyword("TABLE"):
                self.create_table()
            elif self.accept_keyword("UNIQUE"):
                self.expect_keyword("INDEX")
                self.create_index(unique=True)
            elif self.accept_keyword("INDEX"):
                self.create_index(unique=False)
            else:
                token = self.next()
                raise SchemaParseError(f"unsupported statement CREATE {token.value}")
            if self.peek() is not None:
                self.expect_punct(";")
        return Schema(tables=tuple(self.tables), indexes=tuple(self.indexes))

    def accept_if_not_exists(self) -> None:
        if self.accept_keyword("IF"):
            self.expect_keyword("NOT")
            self.expect_keyword("EXISTS")

    def create_index(self, *, unique: bool) -> None:
        self.accept_if_not_exists()
        name = self.qualified_name()
        self.expect_keyword("ON")
        table = self.qualified_name()
        self.expect_punct("(")
        columns = [self.index_column()]
        while self.accept_punct(","):
            columns.append(self.index_column())
        self.expect_punct(")")
        self.indexes.append(Index(name=name, table=table, columns=tuple(columns), unique=unique))

    def index_column(self) -> str:
        column = self.identifier()
        if self.accept_keyword("DESC"):
            return f"{column} DESC"
        self.accept_keyword("ASC")
        return column

    def create_table(self) -> None:
        self.accept_if_not_exists()
        name = self.qualified_name()
        columns: list[Column] = []
        constraints: list[_PendingConstraint] = []
        self.expect_punct("(")
        while True:
            if self.at_keyword(*_TABLE_CONSTRAINT_KEYWORDS):
                constraints.append(self.table_constraint())
            else:
                columns.append(self.column(constraints))
            if not self.accept_punct(","):
                break
        self.expect_punct(")")
        self.tables.append(_build_table(name, columns, constraints))

    def column(self, constraints: list[_PendingConstraint]) -> Column:
        name = self.identifier()
        data_type = self.data_type()
        nullable = True
        default: str | None = None
        constraint_name: str | None = None
        while not (self.at_punct(",") or self.at_punct(")")):
            if self.accept_keyword("CONSTRAINT"):
                constraint_name = self.identifier()
                continue
            if self.accept_keyword("NOT"):
                self.expect_keyword("NULL")
                nullable = False
            elif self.accept_keyword("NULL"):
                nullable = True
            elif self.accept_keyword("DEFAULT"):
                default = self.default_expression()
            elif self.accept_keyword("PRIMARY"):
                self.expect_keyword("KEY")
                constraints.append(_PendingConstraint(constraint_name, PRIMARY_KEY, (name,)))
            elif self.accept_keyword("UNIQUE"):
                constraints.append(_PendingConstraint(constraint_name, UNIQUE, (name,)))
            elif self.accept_keyword("REFERENCES"):
                constraints.append(self.references(constraint_name, (name,)))
            elif self.accept_keyword("CHECK"):
                constraints.append(self.check(constraint_name))
            else:
                raise SchemaParseError(f"unexpected {self.next().value!r} in column {name!r}")
            constraint_name = None
        return Column(name=name, data_type=data_type, nullable=nullable, default=default)

    def data_type(self) -> str:
        words: list[str] = []
        arguments = ""
        while self.peek() is not None and self.peek().kind == "word" and not self.at_keyword(*_COLUMN_KEYWORDS):
            words.append(self.next().keyword)
        if not words:
            raise SchemaParseError(f"expected column type, found {self.next().value!r}")
        if self.at_punct("("):
            arguments = "".join(token.value for token in self.group())
        base = " ".join(words)
        return _TYPE_ALIASES.get(base, base) + arguments

    def default_expression(self) -> str:
        tokens: list[_Token] = []
        while self.peek() is not None and not (
            self.at_punct(",") or self.at_punct(")") or self.at_keyword(*_COLUMN_KEYWORDS - {"NULL"})
        ):
            tokens.extend(self.group() if self.at_punct("(") else [self.next()])
        if not tokens:
            raise SchemaParseError("DEFAULT requires an expression")
        return _join_tokens(tokens)

    def table_constraint(self) -> _PendingConstraint:
        name = self.identifier() if self.accept_keyword("CONSTRAINT") else None
        kind = self.expect_keyword("PRIMARY", "UNIQUE", "FOREIGN", "CHECK")
        if kind == "PRIMARY":
            self.expect_keyword("KEY")
            return _PendingConstraint(name, PRIMARY_KEY, self.identifier_list())
        if kind == "UNIQUE":
            return _PendingConstraint(name, UNIQUE, self.identifier_list())
        if kind == "FOREIGN":
            self.expect_keyword("KEY")
            columns = self.identifier_list()
            self.expect_keyword("REFERENCES")
            return self.references(name, columns)
        return self.check(name)

    def references(self, name: str | None, columns: tuple[str, ...]) -> _PendingConstraint:
        ref_table = self.qualified_name()
        ref_columns = self.identifier_list() if self.at_punct("(") else ()
        actions: dict[str, str] = {}
        while self.accept_keyword("ON"):
            event = self.expect_keyword("DELETE", "UPDATE")
            if event in actions:
                raise SchemaParseError(f"duplicate ON {event} action")
            actions[event] = self.referential_action()
        return _PendingConstraint(
            name,
            FOREIGN_KEY,
            columns,
            ref_table=ref_table,
            ref_columns=ref_columns,
            on_delete=actions.get("DELETE"),
            on_update=actions.get("UPDATE"),
        )

    def referential_action(self) -> str:
        word = self.expect_keyword("CASCADE", "RESTRICT", "SET", "NO")
        if word == "SET":
            return "SET " + self.expect_keyword("NULL", "DEFAULT")
        if word == "NO":
            return "NO " + self.expect_keyword("ACTION")
        return word

    def check(self, name: str | None) -> _PendingConstraint:
        expression = _join_tokens(self.group()[1:-1])
        return _PendingConstraint(name, CHECK, expression=expression)


@dataclass(frozen=True)
class _PendingConstraint:
    """A parsed constraint that may still lack its generated name."""

    name: str | None
    kind: str
    columns: tuple[str, ...] = ()
    ref_table: str | None = None
    ref_columns: tuple[str, ...] = ()
    on_delete: str | None = None
    on_update: str | None = None
    expression: str | None = None


_NAME_SUFFIXES = {PRIMARY_KEY: "pkey", UNIQUE: "key", FOREIGN_KEY: "fkey", CHECK: "check"}


def _build_table(name: str, columns: list[Column], pending: list[_PendingConstraint]) -> Table:
    stem = name.replace(".", "_")
    taken = {constraint.name for constraint in pending if constraint.name}
    constraints: list[Constraint] = []
    for item in pending:
        constraint_name = item.name
        if constraint_name is None:
            parts = [stem] if item.kind in (PRIMARY_KEY, CHECK) else [stem, *item.columns]
            base = "_".join([*parts, _NAME_SUFFIXES[item.kind]])
            constraint_name, counter = base, 0
            while constraint_name in taken:
                counter += 1
                constraint_name = f"{base}{counter}"
            taken.add(constraint_name)
        constraints.append(
            Constraint(
                name=constraint_name,
                kind=item.kind,
                columns=item.columns,
                ref_table=item.ref_table,
                ref_columns=item.ref_columns,
                on_delete=item.on_delete,
                on_update=item.on_update,
                expression=item.expression,
            )
        )
    key_columns = {column for c in constraints if c.kind == PRIMARY_KEY for column in c.columns}
    columns = [
        Column(c.name, c.data_type, False, c.default) if c.name in key_columns else c for c in columns
    ]
    return Table(
        name=name,
        columns=tuple(columns),
        constraints=tuple(sorted(constraints, key=lambda c: c.name)),
    )


def _resolve_foreign_keys(schema: Schema) -> Schema:
    """Point ``REFERENCES t`` clauses without a column list at ``t``'s primary key."""
    tables = {table.name: table for table in schema.tables}
    resolved: list[Table] = []
    for table in schema.tables:
        constraints = []
        for constraint in table.constraints:
            if constraint.kind == FOREIGN_KEY and not constraint.ref_columns:
                target = tables.get(constraint.ref_table or "")
                key = target.primary_key if target else None
                if key is None:
                    raise SchemaValidationError(
                        "invalid_foreign_key",
                        f"{table.name}.{constraint.name} references {constraint.ref_table!r}, "
                        "which has no primary key",
                    )
                constraint = replace(constraint, ref_columns=key.columns)
            constraints.append(constraint)
        resolved.append(Table(table.name, table.columns, tuple(constraints)))
    return Schema(tables=tuple(resolved), indexes=schema.indexes)


def parse_schema(sql: str) -> Schema:
    """Parse DDL text into a validated, normalized :class:`Schema`."""
    if not isinstance(sql, str):
        raise TypeError(f"sql must be a str, not {type(sql).__name__}")
    parsed = _Parser(sql).parse()
    validate_schema(parsed, resolve_targets=False)
    resolved = _resolve_foreign_keys(parsed)
    validate_schema(resolved)
    return Schema(
        tables=tuple(sorted(resolved.tables, key=lambda t: t.name)),
        indexes=tuple(sorted(resolved.indexes, key=lambda i: i.name)),
    )


def _index_column_name(column: str) -> str:
    return column.split(" ", 1)[0]


def validate_schema(schema: Schema, *, resolve_targets: bool = True) -> None:
    """Raise :class:`SchemaValidationError` on the first structural problem.

    With ``resolve_targets`` false, foreign-key target checks are skipped; the
    parser uses this to report duplicates before resolving implicit targets.
    """
    tables: dict[str, Table] = {}
    for table in schema.tables:
        if table.name in tables:
            raise SchemaValidationError("duplicate_table", f"table {table.name!r} is defined more than once")
        tables[table.name] = table

    for table in schema.tables:
        names: set[str] = set()
        for column in table.columns:
            if column.name in names:
                raise SchemaValidationError(
                    "duplicate_column", f"column {table.name}.{column.name} is defined more than once"
                )
            names.add(column.name)
        constraint_names: set[str] = set()
        for constraint in table.constraints:
            if constraint.name in constraint_names:
                raise SchemaValidationError(
                    "duplicate_constraint",
                    f"constraint {constraint.name!r} is defined more than once on {table.name!r}",
                )
            constraint_names.add(constraint.name)
            for column in constraint.columns:
                if column not in names:
                    raise SchemaValidationError(
                        "unknown_column",
                        f"constraint {constraint.name!r} names unknown column {table.name}.{column}",
                    )
        if sum(c.kind == PRIMARY_KEY for c in table.constraints) > 1:
            raise SchemaValidationError("multiple_primary_keys", f"table {table.name!r} has more than one primary key")

    index_names: set[str] = set()
    for index in schema.indexes:
        if index.name in index_names:
            raise SchemaValidationError("duplicate_index", f"index {index.name!r} is defined more than once")
        index_names.add(index.name)
        table = tables.get(index.table)
        if table is None:
            raise SchemaValidationError("unknown_table", f"index {index.name!r} is on unknown table {index.table!r}")
        for column in index.columns:
            if table.column(_index_column_name(column)) is None:
                raise SchemaValidationError(
                    "unknown_column", f"index {index.name!r} names unknown column {index.table}.{column}"
                )

    if resolve_targets:
        for table in schema.tables:
            for constraint in table.constraints:
                if constraint.kind == FOREIGN_KEY:
                    _validate_foreign_key(schema, tables, table, constraint)


def _validate_foreign_key(schema: Schema, tables: dict[str, Table], table: Table, constraint: Constraint) -> None:
    label = f"{table.name}.{constraint.name}"
    target = tables.get(constraint.ref_table or "")
    if target is None:
        raise SchemaValidationError("invalid_foreign_key", f"{label} references unknown table {constraint.ref_table!r}")
    if len(constraint.ref_columns) != len(constraint.columns):
        raise SchemaValidationError(
            "invalid_foreign_key",
            f"{label} has {len(constraint.columns)} column(s) but references {len(constraint.ref_columns)}",
        )
    for column in constraint.ref_columns:
        if target.column(column) is None:
            raise SchemaValidationError(
                "invalid_foreign_key", f"{label} references unknown column {target.name}.{column}"
            )
    wanted = set(constraint.ref_columns)
    unique_sets = [set(c.columns) for c in target.constraints if c.kind in (PRIMARY_KEY, UNIQUE)]
    unique_sets += [
        {_index_column_name(column) for column in index.columns}
        for index in schema.indexes
        if index.unique and index.table == target.name
    ]
    if wanted not in unique_sets:
        raise SchemaValidationError(
            "invalid_foreign_key",
            f"{label} references {target.name}({', '.join(constraint.ref_columns)}), "
            "which is not a primary key or unique",
        )
