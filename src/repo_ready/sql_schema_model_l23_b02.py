"""Parse ``CREATE TABLE`` / ``CREATE INDEX`` DDL into a normalized schema model.

Pure standard library.  :func:`parse_schema` tokenizes the DDL, parses it with
a small recursive-descent parser and returns a validated :class:`Schema`.

Normalization rules, so that two spellings of the same schema compare equal:

- identifiers are case-folded to lower case; ``"quoted"``, ```backtick``` and
  ``[bracket]`` quoting is removed;
- column types are upper-cased, whitespace is collapsed and common aliases are
  folded (``INT`` -> ``INTEGER``, ``CHARACTER VARYING`` -> ``VARCHAR``, ...);
- default and ``CHECK`` expressions keep string literals verbatim, upper-case
  every bare word and use canonical spacing;
- unnamed constraints and indexes get deterministic PostgreSQL-style names
  (``<table>_pkey``, ``<table>_<cols>_key``, ``<table>_<cols>_fkey``,
  ``<table>_<col>_check`` / ``<table>_check<n>`` where ``n`` is the
  check's position among the table's ``CHECK`` constraints,
  ``<table>_<cols>_idx``);
- tables, indexes and constraints are sorted by name; columns keep their
  declared order.

Validation (:func:`validate_schema`) fails closed with
:class:`SchemaValidationError`, whose ``code`` is one of
:data:`VALIDATION_CODES`.  Malformed or unsupported DDL raises the subclass
:class:`DDLParseError`.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass

PRIMARY_KEY = "primary_key"
UNIQUE = "unique"
FOREIGN_KEY = "foreign_key"
CHECK = "check"
CONSTRAINT_KINDS = (PRIMARY_KEY, UNIQUE, FOREIGN_KEY, CHECK)

PARSE_ERROR = "parse_error"
DUPLICATE_TABLE = "duplicate_table"
DUPLICATE_COLUMN = "duplicate_column"
DUPLICATE_CONSTRAINT = "duplicate_constraint"
DUPLICATE_INDEX = "duplicate_index"
MULTIPLE_PRIMARY_KEYS = "multiple_primary_keys"
UNKNOWN_TABLE = "unknown_table"
UNKNOWN_COLUMN = "unknown_column"
INVALID_FOREIGN_KEY = "invalid_foreign_key"
VALIDATION_CODES = (
    PARSE_ERROR,
    DUPLICATE_TABLE,
    DUPLICATE_COLUMN,
    DUPLICATE_CONSTRAINT,
    DUPLICATE_INDEX,
    MULTIPLE_PRIMARY_KEYS,
    UNKNOWN_TABLE,
    UNKNOWN_COLUMN,
    INVALID_FOREIGN_KEY,
)

TYPE_ALIASES = {
    "INT": "INTEGER",
    "INT4": "INTEGER",
    "INT2": "SMALLINT",
    "INT8": "BIGINT",
    "BOOL": "BOOLEAN",
    "DECIMAL": "NUMERIC",
    "CHARACTER VARYING": "VARCHAR",
    "CHARACTER": "CHAR",
    "FLOAT4": "REAL",
    "FLOAT8": "DOUBLE PRECISION",
}

# Keywords that end a column's type or default expression.
_COLUMN_CONSTRAINT_WORDS = frozenset(
    {"NOT", "NULL", "DEFAULT", "PRIMARY", "UNIQUE", "REFERENCES", "CHECK", "CONSTRAINT"}
)
_TABLE_CONSTRAINT_WORDS = frozenset({"CONSTRAINT", "PRIMARY", "UNIQUE", "FOREIGN", "CHECK"})
_REFERENTIAL_ACTIONS = ("CASCADE", "RESTRICT", "NO ACTION", "SET NULL", "SET DEFAULT")
_PLAIN_IDENTIFIER = re.compile(r"[a-z_][a-z0-9_]*")

_TOKEN_RE = re.compile(
    r"""
      (?P<ws>\s+)
    | (?P<comment>--[^\n]*|/\*.*?\*/)
    | (?P<unterminated>/\*)
    | (?P<string>'(?:[^']|'')*')
    | (?P<quoted>"(?:[^"]|"")*"|`[^`]*`|\[[^\]]*\])
    | (?P<number>\d+(?:\.\d+)?)
    | (?P<word>[A-Za-z_][A-Za-z0-9_$]*)
    | (?P<punct>[(),;.])
    | (?P<operator>[<>=!+\-*/%|:]+)
    """,
    re.VERBOSE | re.DOTALL,
)


class SchemaValidationError(ValueError):
    """A schema definition is invalid; ``code`` is one of :data:`VALIDATION_CODES`."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message


class DDLParseError(SchemaValidationError):
    """The DDL text is malformed or uses an unsupported construct."""

    def __init__(self, message: str) -> None:
        super().__init__(PARSE_ERROR, message)


def normalize_identifier(name: str) -> str:
    """Strip identifier quoting and case-fold to lower case."""
    name = name.strip()
    if len(name) >= 2 and (name[0], name[-1]) in {('"', '"'), ("`", "`"), ("[", "]")}:
        name = name[1:-1].replace('""', '"')
    return name.lower()


def quote_identifier(name: str) -> str:
    """Render ``name`` bare when it is a plain identifier, double-quoted otherwise."""
    if _PLAIN_IDENTIFIER.fullmatch(name):
        return name
    return '"' + name.replace('"', '""') + '"'


def normalize_type(text: str) -> str:
    """Upper-case a column type, collapse whitespace and fold :data:`TYPE_ALIASES`."""
    text = " ".join(text.upper().split())
    text = re.sub(r"\s*\(\s*", "(", text)
    text = re.sub(r"\s*,\s*", ",", text)
    text = re.sub(r"\s*\)", ")", text)
    base, paren, rest = text.partition("(")
    return TYPE_ALIASES.get(base, base) + paren + rest


def _column_list(columns: tuple[str, ...]) -> str:
    return ", ".join(quote_identifier(column) for column in columns)


@dataclass(frozen=True)
class Column:
    name: str
    data_type: str
    nullable: bool = True
    default: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "name", normalize_identifier(self.name))
        object.__setattr__(self, "data_type", normalize_type(self.data_type))

    def definition_sql(self) -> str:
        sql = f"{quote_identifier(self.name)} {self.data_type}"
        if not self.nullable:
            sql += " NOT NULL"
        if self.default is not None:
            sql += f" DEFAULT {self.default}"
        return sql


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

    def __post_init__(self) -> None:
        if self.kind not in CONSTRAINT_KINDS:
            raise SchemaValidationError(PARSE_ERROR, f"unknown constraint kind {self.kind!r}")
        object.__setattr__(self, "name", normalize_identifier(self.name))
        object.__setattr__(self, "columns", tuple(normalize_identifier(c) for c in self.columns))
        object.__setattr__(
            self, "ref_columns", tuple(normalize_identifier(c) for c in self.ref_columns)
        )
        if self.ref_table is not None:
            object.__setattr__(self, "ref_table", normalize_identifier(self.ref_table))

    def definition_sql(self) -> str:
        if self.kind == PRIMARY_KEY:
            return f"PRIMARY KEY ({_column_list(self.columns)})"
        if self.kind == UNIQUE:
            return f"UNIQUE ({_column_list(self.columns)})"
        if self.kind == CHECK:
            return f"CHECK ({self.expression})"
        sql = (
            f"FOREIGN KEY ({_column_list(self.columns)}) REFERENCES "
            f"{quote_identifier(self.ref_table or '')} ({_column_list(self.ref_columns)})"
        )
        if self.on_delete:
            sql += f" ON DELETE {self.on_delete}"
        if self.on_update:
            sql += f" ON UPDATE {self.on_update}"
        return sql

    def constraint_sql(self) -> str:
        return f"CONSTRAINT {quote_identifier(self.name)} {self.definition_sql()}"


@dataclass(frozen=True)
class Table:
    name: str
    columns: tuple[Column, ...]
    constraints: tuple[Constraint, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "name", normalize_identifier(self.name))
        object.__setattr__(self, "columns", tuple(self.columns))
        object.__setattr__(
            self, "constraints", tuple(sorted(self.constraints, key=lambda c: c.name))
        )

    def column(self, name: str) -> Column | None:
        return next((column for column in self.columns if column.name == name), None)

    def create_sql(self, include_foreign_keys: bool = True) -> str:
        parts = [column.definition_sql() for column in self.columns]
        parts += [
            constraint.constraint_sql()
            for constraint in self.constraints
            if include_foreign_keys or constraint.kind != FOREIGN_KEY
        ]
        return f"CREATE TABLE {quote_identifier(self.name)} ({', '.join(parts)});"


@dataclass(frozen=True)
class Index:
    name: str
    table: str
    columns: tuple[str, ...]
    unique: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "name", normalize_identifier(self.name))
        object.__setattr__(self, "table", normalize_identifier(self.table))
        object.__setattr__(self, "columns", tuple(normalize_identifier(c) for c in self.columns))

    def create_sql(self) -> str:
        unique = "UNIQUE " if self.unique else ""
        return (
            f"CREATE {unique}INDEX {quote_identifier(self.name)} ON "
            f"{quote_identifier(self.table)} ({_column_list(self.columns)});"
        )

    def drop_sql(self) -> str:
        return f"DROP INDEX {quote_identifier(self.name)};"


@dataclass(frozen=True)
class Schema:
    tables: tuple[Table, ...] = ()
    indexes: tuple[Index, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "tables", tuple(sorted(self.tables, key=lambda t: t.name)))
        object.__setattr__(self, "indexes", tuple(sorted(self.indexes, key=lambda i: i.name)))

    def table(self, name: str) -> Table | None:
        return next((table for table in self.tables if table.name == name), None)


def _first_duplicate(names: list[str]) -> str | None:
    duplicates = sorted(name for name, count in Counter(names).items() if count > 1)
    return duplicates[0] if duplicates else None


def validate_schema(schema: Schema) -> Schema:
    """Return ``schema`` unchanged or raise :class:`SchemaValidationError`."""
    if name := _first_duplicate([table.name for table in schema.tables]):
        raise SchemaValidationError(DUPLICATE_TABLE, f"table {name!r} is defined more than once")
    if name := _first_duplicate([index.name for index in schema.indexes]):
        raise SchemaValidationError(DUPLICATE_INDEX, f"index {name!r} is defined more than once")

    tables = {table.name: table for table in schema.tables}
    for table in schema.tables:
        if name := _first_duplicate([column.name for column in table.columns]):
            raise SchemaValidationError(
                DUPLICATE_COLUMN, f"column {name!r} appears more than once in table {table.name!r}"
            )
        if name := _first_duplicate([constraint.name for constraint in table.constraints]):
            raise SchemaValidationError(
                DUPLICATE_CONSTRAINT,
                f"constraint {name!r} appears more than once in table {table.name!r}",
            )
        if sum(constraint.kind == PRIMARY_KEY for constraint in table.constraints) > 1:
            raise SchemaValidationError(
                MULTIPLE_PRIMARY_KEYS, f"table {table.name!r} declares more than one primary key"
            )
        for constraint in table.constraints:
            _check_columns_exist(table, constraint.columns, f"constraint {constraint.name!r}")
            if constraint.kind == FOREIGN_KEY:
                _check_foreign_key(table, constraint, tables)

    for index in schema.indexes:
        table = tables.get(index.table)
        if table is None:
            raise SchemaValidationError(
                UNKNOWN_TABLE, f"index {index.name!r} targets unknown table {index.table!r}"
            )
        _check_columns_exist(table, index.columns, f"index {index.name!r}")
    return schema


def _check_columns_exist(table: Table, columns: tuple[str, ...], owner: str) -> None:
    for column in columns:
        if table.column(column) is None:
            raise SchemaValidationError(
                UNKNOWN_COLUMN, f"{owner} references unknown column {table.name}.{column}"
            )


def _check_foreign_key(table: Table, constraint: Constraint, tables: dict[str, Table]) -> None:
    label = f"foreign key {constraint.name!r} on table {table.name!r}"
    target = tables.get(constraint.ref_table or "")
    if target is None:
        raise SchemaValidationError(
            INVALID_FOREIGN_KEY, f"{label} references unknown table {constraint.ref_table!r}"
        )
    if len(constraint.columns) != len(constraint.ref_columns):
        raise SchemaValidationError(
            INVALID_FOREIGN_KEY,
            f"{label} maps {len(constraint.columns)} column(s) onto "
            f"{len(constraint.ref_columns)} referenced column(s)",
        )
    for column in constraint.ref_columns:
        if target.column(column) is None:
            raise SchemaValidationError(
                INVALID_FOREIGN_KEY,
                f"{label} references unknown column {target.name}.{column}",
            )


@dataclass(frozen=True)
class _Token:
    kind: str
    value: str
    offset: int

    @property
    def upper(self) -> str:
        return self.value.upper() if self.kind == "word" else ""


def tokenize(sql: str) -> list[_Token]:
    """Split DDL into tokens, dropping whitespace and comments."""
    tokens: list[_Token] = []
    position = 0
    while position < len(sql):
        match = _TOKEN_RE.match(sql, position)
        if match is None:
            raise DDLParseError(f"unexpected character {sql[position]!r} at offset {position}")
        kind = match.lastgroup or ""
        if kind == "unterminated":
            raise DDLParseError(f"unterminated block comment at offset {position}")
        if kind not in {"ws", "comment"}:
            tokens.append(_Token(kind, match.group(), position))
        position = match.end()
    return tokens


def _render_tokens(tokens: list[_Token]) -> str:
    """Render an expression with keywords upper-cased and canonical spacing."""
    text = ""
    for token in tokens:
        value = token.upper or token.value
        call = value == "(" and text[-1:].isalnum()
        if text and not text.endswith("(") and value not in {")", ","} and not call:
            text += " "
        text += value
    return text


class _Parser:
    def __init__(self, tokens: list[_Token]) -> None:
        self.tokens = tokens
        self.position = 0
        self.tables: list[Table] = []
        self.indexes: list[Index] = []

    def peek(self) -> _Token | None:
        return self.tokens[self.position] if self.position < len(self.tokens) else None

    def advance(self) -> _Token:
        token = self.peek()
        if token is None:
            raise DDLParseError("unexpected end of input")
        self.position += 1
        return token

    def peek_word(self, *words: str) -> bool:
        token = self.peek()
        return token is not None and token.upper in words

    def accept_word(self, *words: str) -> bool:
        if self.peek_word(*words):
            self.position += 1
            return True
        return False

    def expect_word(self, *words: str) -> str:
        token = self.peek()
        if token is None or token.upper not in words:
            self._fail(" or ".join(words))
        self.position += 1
        return token.upper

    def peek_punct(self, value: str) -> bool:
        token = self.peek()
        return token is not None and token.kind == "punct" and token.value == value

    def accept_punct(self, value: str) -> bool:
        if self.peek_punct(value):
            self.position += 1
            return True
        return False

    def expect_punct(self, value: str) -> None:
        if not self.accept_punct(value):
            self._fail(repr(value))

    def _fail(self, expected: str) -> None:
        token = self.peek()
        found = f"{token.value!r} at offset {token.offset}" if token else "end of input"
        raise DDLParseError(f"expected {expected}, found {found}")

    def identifier(self) -> str:
        token = self.peek()
        if token is None or token.kind not in {"word", "quoted"}:
            self._fail("identifier")
        self.position += 1
        return normalize_identifier(token.value)

    def identifier_list(self) -> tuple[str, ...]:
        self.expect_punct("(")
        names = [self.identifier()]
        while self.accept_punct(","):
            names.append(self.identifier())
        self.expect_punct(")")
        return tuple(names)

    def group(self) -> list[_Token]:
        """Consume a balanced parenthesized group and return its inner tokens."""
        self.expect_punct("(")
        depth, inner = 1, []
        while True:
            token = self.advance()
            if token.kind == "punct" and token.value == "(":
                depth += 1
            elif token.kind == "punct" and token.value == ")":
                depth -= 1
                if depth == 0:
                    return inner
            inner.append(token)

    def parse(self) -> Schema:
        while self.peek() is not None:
            if self.accept_punct(";"):
                continue
            self.statement()
            if self.peek() is not None:
                self.expect_punct(";")
        return validate_schema(Schema(tuple(self.tables), tuple(self.indexes)))

    def statement(self) -> None:
        self.expect_word("CREATE")
        unique = self.accept_word("UNIQUE")
        kind = self.expect_word("INDEX") if unique else self.expect_word("TABLE", "INDEX")
        if self.accept_word("IF"):
            self.expect_word("NOT")
            self.expect_word("EXISTS")
        if kind == "TABLE":
            self.create_table()
        else:
            self.create_index(unique)

    def create_index(self, unique: bool) -> None:
        name = None if self.peek_word("ON") else self.identifier()
        self.expect_word("ON")
        table = self.identifier()
        columns = self.identifier_list()
        name = name or f"{table}_{'_'.join(columns)}_idx"
        self.indexes.append(Index(name, table, columns, unique))

    def create_table(self) -> None:
        table = self.identifier()
        columns: list[Column] = []
        constraints: list[Constraint] = []
        self.expect_punct("(")
        while True:
            if self.peek_word(*_TABLE_CONSTRAINT_WORDS):
                constraints.append(self.table_constraint(table, constraints))
            else:
                column, column_constraints = self.column_definition(table)
                columns.append(column)
                constraints.extend(column_constraints)
            if not self.accept_punct(","):
                break
        self.expect_punct(")")
        self.tables.append(Table(table, tuple(columns), tuple(constraints)))

    def column_definition(self, table: str) -> tuple[Column, list[Constraint]]:
        name = self.identifier()
        type_parts: list[str] = []
        while (token := self.peek()) is not None:
            if token.kind == "word" and token.upper not in _COLUMN_CONSTRAINT_WORDS:
                type_parts.append(self.advance().upper)
            elif token.kind == "punct" and token.value == "(" and type_parts:
                type_parts.append("(" + _render_tokens(self.group()) + ")")
            else:
                break
        if not type_parts:
            self._fail(f"a type for column {name!r}")

        nullable, default = True, None
        constraints: list[Constraint] = []
        while not (self.peek() is None or self.peek_punct(",") or self.peek_punct(")")):
            constraint_name = self.identifier() if self.accept_word("CONSTRAINT") else None
            keyword = self.expect_word("NOT", "NULL", "DEFAULT", "PRIMARY", "UNIQUE", "REFERENCES", "CHECK")
            if keyword == "NOT":
                self.expect_word("NULL")
                nullable = False
            elif keyword == "NULL":
                nullable = True
            elif keyword == "DEFAULT":
                default = self.default_expression()
            elif keyword == "PRIMARY":
                self.expect_word("KEY")
                nullable = False
                constraints.append(
                    Constraint(constraint_name or f"{table}_pkey", PRIMARY_KEY, (name,))
                )
            elif keyword == "UNIQUE":
                constraints.append(
                    Constraint(constraint_name or f"{table}_{name}_key", UNIQUE, (name,))
                )
            elif keyword == "REFERENCES":
                constraints.append(
                    self.references(constraint_name or f"{table}_{name}_fkey", (name,))
                )
            else:
                expression = _render_tokens(self.group())
                constraints.append(
                    Constraint(constraint_name or f"{table}_{name}_check", CHECK, expression=expression)
                )
        return Column(name, " ".join(type_parts), nullable, default), constraints

    def default_expression(self) -> str:
        tokens: list[_Token] = []
        while (token := self.peek()) is not None:
            if token.kind == "punct" and token.value in {",", ")", ";"}:
                break
            if token.upper in _COLUMN_CONSTRAINT_WORDS - {"NULL"}:
                break
            if token.kind == "punct" and token.value == "(":
                inner = self.group()
                tokens += [_Token("punct", "(", token.offset), *inner, _Token("punct", ")", token.offset)]
            else:
                tokens.append(self.advance())
        if not tokens:
            self._fail("a default expression")
        return _render_tokens(tokens)

    def references(self, name: str, columns: tuple[str, ...]) -> Constraint:
        ref_table = self.identifier()
        ref_columns = self.identifier_list()
        actions: dict[str, str] = {}
        while self.accept_word("ON"):
            event = self.expect_word("DELETE", "UPDATE")
            action = self.expect_word("CASCADE", "RESTRICT", "NO", "SET")
            if action == "NO":
                action += " " + self.expect_word("ACTION")
            elif action == "SET":
                action += " " + self.expect_word("NULL", "DEFAULT")
            actions[event] = action
        return Constraint(
            name,
            FOREIGN_KEY,
            columns,
            ref_table,
            ref_columns,
            on_delete=actions.get("DELETE"),
            on_update=actions.get("UPDATE"),
        )

    def table_constraint(self, table: str, existing: list[Constraint]) -> Constraint:
        name = self.identifier() if self.accept_word("CONSTRAINT") else None
        keyword = self.expect_word("PRIMARY", "UNIQUE", "FOREIGN", "CHECK")
        if keyword == "PRIMARY":
            self.expect_word("KEY")
            return Constraint(name or f"{table}_pkey", PRIMARY_KEY, self.identifier_list())
        if keyword == "UNIQUE":
            columns = self.identifier_list()
            return Constraint(name or f"{table}_{'_'.join(columns)}_key", UNIQUE, columns)
        if keyword == "FOREIGN":
            self.expect_word("KEY")
            columns = self.identifier_list()
            self.expect_word("REFERENCES")
            return self.references(name or f"{table}_{'_'.join(columns)}_fkey", columns)
        expression = _render_tokens(self.group())
        checks = sum(constraint.kind == CHECK for constraint in existing)
        return Constraint(name or f"{table}_check{checks + 1}", CHECK, expression=expression)


def parse_schema(ddl: str) -> Schema:
    """Parse DDL text into a validated, normalized :class:`Schema`."""
    return _Parser(tokenize(ddl)).parse()
