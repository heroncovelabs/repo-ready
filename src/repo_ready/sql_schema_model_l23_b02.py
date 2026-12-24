"""Parse SQL DDL into a normalized, validated schema model.

:func:`parse_ddl` accepts a script of ``CREATE TABLE`` and
``CREATE [UNIQUE] INDEX`` statements and returns a :class:`Schema`.
Normalization makes two scripts that differ only in formatting compare equal:

- identifiers are unquoted (``"x"``, ```x```, ``[x]``) and lower-cased;
- column types are upper-cased, whitespace-collapsed and alias-folded
  (``int`` -> ``INTEGER``, ``character varying(20)`` -> ``VARCHAR(20)``);
- inline ``PRIMARY KEY``, ``UNIQUE`` and ``REFERENCES`` column clauses become
  table-level :class:`Constraint` objects, and unnamed constraints receive
  deterministic PostgreSQL-style names (``<table>_<cols>_pkey``/``_key``/
  ``_fkey``, ``<table>_check``);
- primary key columns are always ``NOT NULL``.

The parsed schema is validated before it is returned. Any problem raises a
:class:`SchemaValidationError` whose ``code`` is one of
:data:`VALIDATION_CODES`; unsupported or malformed SQL raises
:class:`DDLParseError`. Nothing is silently skipped.

Only the Python standard library is used.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

__all__ = [
    "CONSTRAINT_KINDS",
    "VALIDATION_CODES",
    "Column",
    "Constraint",
    "DDLParseError",
    "Index",
    "Schema",
    "SchemaError",
    "SchemaValidationError",
    "Table",
    "parse_ddl",
    "validate_schema",
]

PRIMARY_KEY = "primary_key"
UNIQUE = "unique"
FOREIGN_KEY = "foreign_key"
CHECK = "check"
CONSTRAINT_KINDS = (PRIMARY_KEY, UNIQUE, FOREIGN_KEY, CHECK)

VALIDATION_CODES = (
    "duplicate_table",
    "duplicate_column",
    "duplicate_index",
    "duplicate_constraint",
    "unknown_column",
    "unknown_table",
    "invalid_foreign_key",
    "multiple_primary_keys",
)


class SchemaError(ValueError):
    """Base class for every error raised while building a schema."""


class DDLParseError(SchemaError):
    """The DDL text is malformed or uses an unsupported statement."""


class SchemaValidationError(SchemaError):
    """The DDL parsed but describes an inconsistent schema."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code


@dataclass(frozen=True)
class Column:
    name: str
    data_type: str
    nullable: bool = True
    default: str | None = None

    def to_sql(self) -> str:
        parts = [self.name, self.data_type]
        if not self.nullable:
            parts.append("NOT NULL")
        if self.default is not None:
            parts.append(f"DEFAULT {self.default}")
        return " ".join(parts)


@dataclass(frozen=True)
class Constraint:
    name: str
    kind: str
    columns: tuple[str, ...] = ()
    ref_table: str | None = None
    ref_columns: tuple[str, ...] = ()
    expression: str | None = None

    def to_sql(self) -> str:
        cols = ", ".join(self.columns)
        if self.kind == PRIMARY_KEY:
            body = f"PRIMARY KEY ({cols})"
        elif self.kind == UNIQUE:
            body = f"UNIQUE ({cols})"
        elif self.kind == FOREIGN_KEY:
            refs = f" ({', '.join(self.ref_columns)})" if self.ref_columns else ""
            body = f"FOREIGN KEY ({cols}) REFERENCES {self.ref_table}{refs}"
        else:
            body = f"CHECK ({self.expression})"
        return f"CONSTRAINT {self.name} {body}"


@dataclass(frozen=True)
class Table:
    name: str
    columns: tuple[Column, ...]
    constraints: tuple[Constraint, ...] = ()

    def column(self, name: str) -> Column | None:
        return next((c for c in self.columns if c.name == name), None)

    def constraint(self, name: str) -> Constraint | None:
        return next((c for c in self.constraints if c.name == name), None)

    def to_sql(self) -> str:
        lines = [c.to_sql() for c in self.columns] + [c.to_sql() for c in self.constraints]
        return f"CREATE TABLE {self.name} ({', '.join(lines)});"


@dataclass(frozen=True)
class Index:
    name: str
    table: str
    columns: tuple[str, ...]
    unique: bool = False

    def to_sql(self) -> str:
        unique = "UNIQUE " if self.unique else ""
        return f"CREATE {unique}INDEX {self.name} ON {self.table} ({', '.join(self.columns)});"


@dataclass(frozen=True)
class Schema:
    tables: tuple[Table, ...] = ()
    indexes: tuple[Index, ...] = ()

    def table(self, name: str) -> Table | None:
        return next((t for t in self.tables if t.name == name), None)

    def index(self, name: str) -> Index | None:
        return next((i for i in self.indexes if i.name == name), None)


# --- tokenizer -------------------------------------------------------------

_TOKEN_RE = re.compile(
    r"""
    (?P<space>\s+|--[^\n]*|/\*.*?\*/)
    | (?P<string>'(?:[^']|'')*')
    | (?P<quoted>"(?:[^"]|"")*"|`[^`]*`|\[[^\]]*\])
    | (?P<number>-?\d+(?:\.\d+)?)
    | (?P<word>[A-Za-z_][A-Za-z0-9_$]*)
    | (?P<punct>[(),;.])
    | (?P<op>::|<>|<=|>=|!=|\|\||[-+*/%=<>])
    """,
    re.VERBOSE | re.DOTALL,
)


@dataclass(frozen=True)
class _Token:
    kind: str
    value: str

    @property
    def upper(self) -> str:
        return self.value.upper() if self.kind == "word" else ""


def _tokenize(sql: str) -> list[_Token]:
    tokens: list[_Token] = []
    pos = 0
    while pos < len(sql):
        match = _TOKEN_RE.match(sql, pos)
        if match is None:
            raise DDLParseError(f"unexpected character {sql[pos]!r} at offset {pos}")
        kind = match.lastgroup or ""
        if kind == "quoted":
            tokens.append(_Token("ident", match.group()[1:-1].lower()))
        elif kind == "word":
            tokens.append(_Token("word", match.group()))
        elif kind != "space":
            tokens.append(_Token(kind, match.group()))
        pos = match.end()
    return tokens


def _split_statements(tokens: list[_Token]) -> list[list[_Token]]:
    statements: list[list[_Token]] = [[]]
    for token in tokens:
        if token.value == ";" and token.kind == "punct":
            statements.append([])
        else:
            statements[-1].append(token)
    return [s for s in statements if s]


def _render(tokens: list[_Token]) -> str:
    """Render expression tokens canonically: lower-case words, tight parens."""
    out = ""
    prev: _Token | None = None
    for token in tokens:
        text = token.value.lower() if token.kind == "word" else token.value
        tight = prev is None or prev.value in ("(", ".") or token.value in (")", ",", ".")
        if token.value == "(" and prev is not None and prev.kind in ("word", "ident"):
            tight = True
        out += text if tight else f" {text}"
        prev = token
    return out


# --- parser ----------------------------------------------------------------

_COLUMN_CLAUSE_WORDS = frozenset(
    {"NOT", "NULL", "DEFAULT", "PRIMARY", "UNIQUE", "REFERENCES", "CHECK", "CONSTRAINT"}
)
_TYPE_CONTINUATION_WORDS = frozenset({"PRECISION", "VARYING", "WITH", "WITHOUT", "TIME", "ZONE"})
_TABLE_CONSTRAINT_WORDS = frozenset({"CONSTRAINT", "PRIMARY", "UNIQUE", "FOREIGN", "CHECK"})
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
    "CHARACTER": "CHAR",
}
_SUFFIXES = {PRIMARY_KEY: "pkey", UNIQUE: "key", FOREIGN_KEY: "fkey", CHECK: "check"}


class _Cursor:
    def __init__(self, tokens: list[_Token]) -> None:
        self.tokens = tokens
        self.pos = 0

    def peek(self, offset: int = 0) -> _Token | None:
        index = self.pos + offset
        return self.tokens[index] if index < len(self.tokens) else None

    def at_end(self) -> bool:
        return self.pos >= len(self.tokens)

    def next(self) -> _Token:
        token = self.peek()
        if token is None:
            raise DDLParseError("unexpected end of statement")
        self.pos += 1
        return token

    def accept(self, *words: str) -> bool:
        if all((t := self.peek(i)) is not None and t.upper == w for i, w in enumerate(words)):
            self.pos += len(words)
            return True
        return False

    def expect(self, value: str) -> None:
        token = self.next()
        if token.value.upper() != value or token.kind in ("string", "ident"):
            raise DDLParseError(f"expected {value!r}, found {token.value!r}")

    def identifier(self) -> str:
        token = self.next()
        if token.kind not in ("word", "ident"):
            raise DDLParseError(f"expected identifier, found {token.value!r}")
        name = token.value.lower()
        while (dot := self.peek()) is not None and dot.value == ".":
            self.pos += 1
            name = f"{name}.{self.identifier()}"
        return name

    def identifier_list(self) -> tuple[str, ...]:
        self.expect("(")
        names = [self.identifier()]
        while self.peek() is not None and self.peek().value == ",":
            self.pos += 1
            names.append(self.identifier())
        self.expect(")")
        return tuple(names)

    def balanced(self) -> list[_Token]:
        """Consume ``( ... )`` and return the tokens between the parentheses."""
        self.expect("(")
        start, depth = self.pos, 1
        while depth:
            token = self.next()
            if token.kind == "punct" and token.value in "()":
                depth += 1 if token.value == "(" else -1
        return self.tokens[start : self.pos - 1]

    def until_clause_end(self, stop_words: frozenset[str]) -> list[_Token]:
        """Consume tokens up to a depth-0 ``,``/``)`` or one of ``stop_words``."""
        start, depth = self.pos, 0
        while (token := self.peek()) is not None:
            if token.kind == "punct" and token.value == "(":
                depth += 1
            elif token.kind == "punct" and token.value in "),":
                if depth == 0:
                    break
                if token.value == ")":
                    depth -= 1
            elif depth == 0 and token.upper in stop_words:
                break
            self.pos += 1
        return self.tokens[start : self.pos]


def _parse_type(cur: _Cursor) -> str:
    """Parse a column type such as ``NUMERIC(10, 2)`` or ``TIMESTAMP WITH TIME ZONE``."""
    first = cur.peek()
    if first is None or first.kind != "word" or first.upper in _COLUMN_CLAUSE_WORDS:
        raise DDLParseError("column is missing a data type")
    words = [cur.next().upper]
    args = ""
    while (token := cur.peek()) is not None:
        if token.value == "(" and not args:
            args = "(" + _render(cur.balanced()).replace(" ", "") + ")"
        elif token.upper in _TYPE_CONTINUATION_WORDS:
            words.append(cur.next().upper)
        else:
            break
    base = " ".join(words)
    return _TYPE_ALIASES.get(base, base) + args


def _constraint_name(table: str, kind: str, columns: tuple[str, ...]) -> str:
    if kind == CHECK:
        return f"{table}_check"
    if kind == PRIMARY_KEY:
        return f"{table}_pkey"
    return f"{table}_{'_'.join(columns)}_{_SUFFIXES[kind]}"


class _PendingConstraint:
    def __init__(self, name: str | None, kind: str, **fields: object) -> None:
        self.name = name
        self.kind = kind
        self.fields = fields


def _parse_references(cur: _Cursor) -> dict[str, object]:
    ref_table = cur.identifier()
    ref_columns: tuple[str, ...] = ()
    if cur.peek() is not None and cur.peek().value == "(":
        ref_columns = cur.identifier_list()
    return {"ref_table": ref_table, "ref_columns": ref_columns}


def _parse_column(cur: _Cursor, pending: list[_PendingConstraint]) -> Column:
    name = cur.identifier()
    data_type = _parse_type(cur)
    nullable, default = True, None
    while not cur.at_end() and cur.peek().value not in (",", ")"):
        constraint_name = cur.identifier() if cur.accept("CONSTRAINT") else None
        if cur.accept("NOT", "NULL"):
            nullable = False
        elif cur.accept("NULL"):
            nullable = True
        elif cur.accept("DEFAULT"):
            default = _render(cur.until_clause_end(_COLUMN_CLAUSE_WORDS))
            if not default:
                raise DDLParseError(f"column {name!r} has an empty DEFAULT")
        elif cur.accept("PRIMARY", "KEY"):
            nullable = False
            pending.append(_PendingConstraint(constraint_name, PRIMARY_KEY, columns=(name,)))
        elif cur.accept("UNIQUE"):
            pending.append(_PendingConstraint(constraint_name, UNIQUE, columns=(name,)))
        elif cur.accept("REFERENCES"):
            refs = _parse_references(cur)
            pending.append(_PendingConstraint(constraint_name, FOREIGN_KEY, columns=(name,), **refs))
        elif cur.accept("CHECK"):
            expression = _render(cur.balanced())
            pending.append(_PendingConstraint(constraint_name, CHECK, expression=expression))
        else:
            raise DDLParseError(f"unsupported clause {cur.peek().value!r} on column {name!r}")
    return Column(name, data_type, nullable, default)


def _parse_table_constraint(cur: _Cursor) -> _PendingConstraint:
    name = cur.identifier() if cur.accept("CONSTRAINT") else None
    if cur.accept("PRIMARY", "KEY"):
        return _PendingConstraint(name, PRIMARY_KEY, columns=cur.identifier_list())
    if cur.accept("UNIQUE"):
        return _PendingConstraint(name, UNIQUE, columns=cur.identifier_list())
    if cur.accept("FOREIGN", "KEY"):
        columns = cur.identifier_list()
        cur.expect("REFERENCES")
        return _PendingConstraint(name, FOREIGN_KEY, columns=columns, **_parse_references(cur))
    if cur.accept("CHECK"):
        return _PendingConstraint(name, CHECK, expression=_render(cur.balanced()))
    raise DDLParseError(f"unsupported table constraint near {cur.peek()!r}")


def _parse_create_table(cur: _Cursor) -> Table:
    cur.accept("IF", "NOT", "EXISTS")
    name = cur.identifier()
    cur.expect("(")
    columns: list[Column] = []
    pending: list[_PendingConstraint] = []
    while True:
        token = cur.peek()
        if token is not None and token.upper in _TABLE_CONSTRAINT_WORDS:
            pending.append(_parse_table_constraint(cur))
        else:
            columns.append(_parse_column(cur, pending))
        if cur.next().value == ")":
            break
    if not cur.at_end():
        raise DDLParseError(f"unexpected {cur.peek().value!r} after CREATE TABLE {name}")
    pk_columns = {c for p in pending if p.kind == PRIMARY_KEY for c in p.fields["columns"]}
    columns = [
        Column(c.name, c.data_type, False, c.default) if c.name in pk_columns else c
        for c in columns
    ]
    return Table(name, tuple(columns), tuple(_name_constraints(name, pending)))


def _name_constraints(table: str, pending: list[_PendingConstraint]) -> list[Constraint]:
    explicit = {p.name for p in pending if p.name}
    used: set[str] = set()
    constraints = []
    for p in pending:
        name = p.name
        if name is None:
            stem = _constraint_name(table, p.kind, p.fields.get("columns", ()))
            name, suffix = stem, 0
            while name in used or name in explicit:
                suffix += 1
                name = f"{stem}{suffix}"
        used.add(name)
        constraints.append(Constraint(name, p.kind, **p.fields))
    return constraints


def _parse_create_index(cur: _Cursor, unique: bool) -> Index:
    cur.accept("IF", "NOT", "EXISTS")
    name = cur.identifier()
    cur.expect("ON")
    table = cur.identifier()
    columns = cur.identifier_list()
    if not cur.at_end():
        raise DDLParseError(f"unsupported clause {cur.peek().value!r} on index {name}")
    return Index(name, table, columns, unique)


def parse_ddl(sql: str) -> Schema:
    """Parse ``sql`` into a validated :class:`Schema`."""
    tables: list[Table] = []
    indexes: list[Index] = []
    for statement in _split_statements(_tokenize(sql)):
        cur = _Cursor(statement)
        if cur.accept("CREATE", "TABLE"):
            tables.append(_parse_create_table(cur))
        elif cur.accept("CREATE", "UNIQUE", "INDEX"):
            indexes.append(_parse_create_index(cur, unique=True))
        elif cur.accept("CREATE", "INDEX"):
            indexes.append(_parse_create_index(cur, unique=False))
        else:
            words = " ".join(t.value for t in statement[:3])
            raise DDLParseError(f"unsupported statement starting with {words!r}")
    schema = Schema(tuple(tables), tuple(indexes))
    validate_schema(schema)
    return schema


# --- validation ------------------------------------------------------------


def _require_columns(table: Table, columns: tuple[str, ...], owner: str) -> None:
    for column in columns:
        if table.column(column) is None:
            raise SchemaValidationError(
                "unknown_column", f"{owner} references missing column {table.name}.{column}"
            )


def _check_unique(names: list[str], code: str, label: str) -> None:
    seen: set[str] = set()
    for name in names:
        if name in seen:
            raise SchemaValidationError(code, f"{label} {name!r} is defined more than once")
        seen.add(name)


def validate_schema(schema: Schema) -> None:
    """Raise :class:`SchemaValidationError` if ``schema`` is inconsistent."""
    _check_unique([t.name for t in schema.tables], "duplicate_table", "table")
    _check_unique([i.name for i in schema.indexes], "duplicate_index", "index")
    for table in schema.tables:
        _check_unique([c.name for c in table.columns], "duplicate_column", f"column in {table.name}:")
        _check_unique(
            [c.name for c in table.constraints], "duplicate_constraint", f"constraint in {table.name}:"
        )
        if sum(c.kind == PRIMARY_KEY for c in table.constraints) > 1:
            raise SchemaValidationError(
                "multiple_primary_keys", f"table {table.name!r} declares more than one primary key"
            )
        for constraint in table.constraints:
            _require_columns(table, constraint.columns, f"constraint {constraint.name}")
            if constraint.kind == FOREIGN_KEY:
                _validate_foreign_key(schema, table, constraint)
    for index in schema.indexes:
        table = schema.table(index.table)
        if table is None:
            raise SchemaValidationError(
                "unknown_table", f"index {index.name} is on missing table {index.table!r}"
            )
        _require_columns(table, index.columns, f"index {index.name}")


def _validate_foreign_key(schema: Schema, table: Table, fk: Constraint) -> None:
    target = schema.table(fk.ref_table or "")
    if target is None:
        raise SchemaValidationError(
            "invalid_foreign_key", f"{fk.name} on {table.name} references missing table {fk.ref_table!r}"
        )
    ref_columns = fk.ref_columns
    if not ref_columns:
        primary = next((c for c in target.constraints if c.kind == PRIMARY_KEY), None)
        if primary is None:
            raise SchemaValidationError(
                "invalid_foreign_key",
                f"{fk.name} omits target columns but {target.name!r} has no primary key",
            )
        ref_columns = primary.columns
    if len(ref_columns) != len(fk.columns):
        raise SchemaValidationError(
            "invalid_foreign_key",
            f"{fk.name} maps {len(fk.columns)} column(s) onto {len(ref_columns)} target column(s)",
        )
    for column in ref_columns:
        if target.column(column) is None:
            raise SchemaValidationError(
                "invalid_foreign_key", f"{fk.name} references missing column {target.name}.{column}"
            )
