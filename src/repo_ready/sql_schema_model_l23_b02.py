"""Structured DDL parser and normalized SQL schema model.

:func:`parse_schema` turns a script of ``CREATE TABLE`` and ``CREATE [UNIQUE]
INDEX`` statements into an immutable :class:`Schema` of :class:`Table`,
:class:`Column`, :class:`Constraint` and :class:`Index` objects.  The supported
grammar is a deliberately small, portable subset:

- ``CREATE TABLE [IF NOT EXISTS] name (element, ...)`` where each element is a
  column definition or a table constraint;
- column clauses ``NOT NULL``, ``NULL``, ``DEFAULT expr``, ``PRIMARY KEY``,
  ``UNIQUE``, ``CHECK (expr)`` and ``REFERENCES table [(columns)]
  [ON DELETE|UPDATE action]``, each optionally prefixed by
  ``CONSTRAINT name``;
- table constraints ``PRIMARY KEY (...)``, ``UNIQUE (...)``, ``CHECK (...)``
  and ``FOREIGN KEY (...) REFERENCES ...``;
- ``CREATE [UNIQUE] INDEX [IF NOT EXISTS] name ON table (columns)``.

Anything else is rejected with :class:`SchemaParseError` rather than being
silently ignored.  Normalisation makes equivalent definitions compare equal:
unquoted and quoted identifiers are lower-cased, type names are upper-cased
and aliases collapsed (``INT`` -> ``INTEGER``, ``CHARACTER VARYING`` ->
``VARCHAR``), primary-key columns are ``NOT NULL``, ``DEFAULT NULL`` means no
default, and unnamed constraints receive PostgreSQL-style names
(``orders_pkey``, ``orders_user_id_fkey``).

Every parsed schema is checked by :func:`validate_schema`, which raises a
:class:`SchemaValidationError` carrying a machine-readable ``code`` for
duplicate tables, columns, constraints or indexes, unknown columns, and
foreign keys whose target table/columns do not exist or are not backed by a
primary key or unique constraint.  Only the Python standard library is used.
"""

from __future__ import annotations

import re
from collections.abc import Collection, Iterable
from dataclasses import dataclass, replace
from typing import NamedTuple

__all__ = [
    "CHECK",
    "CONSTRAINT_KINDS",
    "FOREIGN_KEY",
    "PRIMARY_KEY",
    "UNIQUE",
    "Column",
    "Constraint",
    "Index",
    "Schema",
    "SchemaError",
    "SchemaParseError",
    "SchemaValidationError",
    "Table",
    "parse_schema",
    "quote_ident",
    "validate_schema",
]

PRIMARY_KEY = "primary_key"
UNIQUE = "unique"
CHECK = "check"
FOREIGN_KEY = "foreign_key"
CONSTRAINT_KINDS = (PRIMARY_KEY, UNIQUE, CHECK, FOREIGN_KEY)

_TYPE_ALIASES = {
    "INT": "INTEGER",
    "INT2": "SMALLINT",
    "INT4": "INTEGER",
    "INT8": "BIGINT",
    "BOOL": "BOOLEAN",
    "DECIMAL": "NUMERIC",
    "CHARACTER": "CHAR",
    "CHARACTER VARYING": "VARCHAR",
    "FLOAT4": "REAL",
    "FLOAT8": "DOUBLE PRECISION",
}
# Words allowed after the first word of a type, e.g. ``TIMESTAMP WITH TIME ZONE``.
_TYPE_CONTINUATION_WORDS = frozenset({"PRECISION", "VARYING", "WITH", "WITHOUT", "TIME", "ZONE"})
_COLUMN_CLAUSE_WORDS = frozenset(
    {"CONSTRAINT", "NOT", "NULL", "DEFAULT", "PRIMARY", "UNIQUE", "CHECK", "REFERENCES"}
)
_TABLE_CONSTRAINT_WORDS = frozenset({"CONSTRAINT", "PRIMARY", "UNIQUE", "CHECK", "FOREIGN"})
_RESERVED_WORDS = frozenset(
    {
        "CHECK",
        "CONSTRAINT",
        "DEFAULT",
        "FOREIGN",
        "FROM",
        "GROUP",
        "NOT",
        "NULL",
        "ORDER",
        "PRIMARY",
        "REFERENCES",
        "SELECT",
        "TABLE",
        "UNIQUE",
        "USER",
        "WHERE",
    }
)
_PLAIN_IDENT_RE = re.compile(r"[a-z_][a-z0-9_$]*")
_TOKEN_RE = re.compile(
    r"""
      (?P<space>\s+|--[^\n]*|/\*.*?\*/)
    | (?P<string>'(?:[^']|'')*')
    | (?P<quoted>"(?:[^"]|"")*"|`[^`]*`|\[[^\]]*\])
    | (?P<word>[A-Za-z_][A-Za-z0-9_$]*)
    | (?P<number>\d+(?:\.\d+)?)
    | (?P<punct>[(),;.])
    | (?P<op>[^\s\w'"`\[(),;.]+)
    """,
    re.VERBOSE | re.DOTALL,
)


class SchemaError(ValueError):
    """Base class for every schema parsing or validation failure."""


class SchemaParseError(SchemaError):
    """The DDL text uses syntax outside the supported subset."""


class SchemaValidationError(SchemaError):
    """The schema is structurally invalid; ``code`` names the rule broken."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code


def quote_ident(name: str) -> str:
    """Render ``name`` as an SQL identifier, quoting it only when required."""
    if _PLAIN_IDENT_RE.fullmatch(name) and name.upper() not in _RESERVED_WORDS:
        return name
    return '"' + name.replace('"', '""') + '"'


def _ident_list(names: Iterable[str]) -> str:
    return ", ".join(quote_ident(name) for name in names)


@dataclass(frozen=True)
class Column:
    name: str
    data_type: str
    nullable: bool = True
    default: str | None = None

    def sql(self) -> str:
        parts = [quote_ident(self.name), self.data_type]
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
    actions: str = ""

    def definition_sql(self) -> str:
        if self.kind == PRIMARY_KEY:
            return f"PRIMARY KEY ({_ident_list(self.columns)})"
        if self.kind == UNIQUE:
            return f"UNIQUE ({_ident_list(self.columns)})"
        if self.kind == CHECK:
            return f"CHECK ({self.expression})"
        sql = (
            f"FOREIGN KEY ({_ident_list(self.columns)}) REFERENCES "
            f"{quote_ident(self.ref_table or '')} ({_ident_list(self.ref_columns)})"
        )
        return f"{sql} {self.actions}" if self.actions else sql

    def sql(self) -> str:
        return f"CONSTRAINT {quote_ident(self.name)} {self.definition_sql()}"


@dataclass(frozen=True)
class Index:
    name: str
    table: str
    columns: tuple[str, ...]
    unique: bool = False

    def create_sql(self) -> str:
        unique = "UNIQUE " if self.unique else ""
        return (
            f"CREATE {unique}INDEX {quote_ident(self.name)} "
            f"ON {quote_ident(self.table)} ({_ident_list(self.columns)})"
        )

    def drop_sql(self) -> str:
        return f"DROP INDEX {quote_ident(self.name)}"


def _constraint_sort_key(constraint: Constraint) -> tuple[int, str]:
    return CONSTRAINT_KINDS.index(constraint.kind), constraint.name


@dataclass(frozen=True)
class Table:
    name: str
    columns: tuple[Column, ...]
    constraints: tuple[Constraint, ...] = ()
    indexes: tuple[Index, ...] = ()

    def column(self, name: str) -> Column | None:
        return next((column for column in self.columns if column.name == name), None)

    @property
    def column_names(self) -> tuple[str, ...]:
        return tuple(column.name for column in self.columns)

    @property
    def foreign_keys(self) -> tuple[Constraint, ...]:
        return tuple(c for c in self.constraints if c.kind == FOREIGN_KEY)

    def unique_keys(self) -> set[frozenset[str]]:
        """Column sets guaranteed unique by a primary key, unique constraint or index."""
        keys = {frozenset(c.columns) for c in self.constraints if c.kind in (PRIMARY_KEY, UNIQUE)}
        keys.update(frozenset(index.columns) for index in self.indexes if index.unique)
        return keys

    def create_sql(self, omit_constraints: Collection[str] = ()) -> str:
        """Render ``CREATE TABLE`` with inline constraints, minus ``omit_constraints``."""
        elements = [column.sql() for column in self.columns]
        elements.extend(
            constraint.sql()
            for constraint in sorted(self.constraints, key=_constraint_sort_key)
            if constraint.name not in omit_constraints
        )
        return f"CREATE TABLE {quote_ident(self.name)} ({', '.join(elements)})"

    def drop_sql(self) -> str:
        return f"DROP TABLE {quote_ident(self.name)}"


@dataclass(frozen=True)
class Schema:
    tables: tuple[Table, ...] = ()

    def table(self, name: str) -> Table | None:
        return next((table for table in self.tables if table.name == name), None)

    @property
    def table_names(self) -> tuple[str, ...]:
        return tuple(table.name for table in self.tables)

    @property
    def indexes(self) -> tuple[Index, ...]:
        return tuple(sorted((ix for t in self.tables for ix in t.indexes), key=lambda ix: ix.name))


# --------------------------------------------------------------------------- tokens


class _Token(NamedTuple):
    kind: str
    text: str
    start: int
    end: int


def _tokenize(sql: str) -> list[_Token]:
    tokens: list[_Token] = []
    pos = 0
    while pos < len(sql):
        match = _TOKEN_RE.match(sql, pos)
        if match is None:
            raise SchemaParseError(f"unexpected character {sql[pos]!r} at offset {pos}")
        if match.lastgroup != "space":
            tokens.append(_Token(match.lastgroup or "", match.group(), match.start(), match.end()))
        pos = match.end()
    return tokens


def _split_statements(tokens: list[_Token]) -> list[list[_Token]]:
    statements: list[list[_Token]] = [[]]
    for token in tokens:
        if token.kind == "punct" and token.text == ";":
            statements.append([])
        else:
            statements[-1].append(token)
    return [statement for statement in statements if statement]


def _render(tokens: list[_Token]) -> str:
    """Re-join expression tokens, collapsing any run of whitespace to one space."""
    parts: list[str] = []
    for previous, token in zip([None, *tokens], tokens):
        if previous is not None and token.start > previous.end:
            parts.append(" ")
        parts.append(token.text)
    return "".join(parts)


def _normalize_type(words: list[str], args: list[str], suffix: list[str]) -> str:
    base = " ".join(words)
    data_type = _TYPE_ALIASES.get(base, base)
    if args:
        data_type += f"({', '.join(args)})"
    if suffix:
        data_type += " " + " ".join(suffix)
    return data_type


# --------------------------------------------------------------------------- parser


@dataclass
class _TableDraft:
    name: str
    columns: list[Column]
    constraints: list[Constraint]


class _Parser:
    """Recursive-descent parser for one DDL statement."""

    def __init__(self, tokens: list[_Token]) -> None:
        self._tokens = tokens
        self._pos = 0

    def statement(self) -> _TableDraft | Index:
        self._expect_word("CREATE")
        if self._accept_word("TABLE"):
            return self._create_table()
        unique = self._accept_word("UNIQUE")
        self._expect_word("INDEX")
        return self._create_index(unique)

    # -- token helpers

    def _error(self, expected: str) -> SchemaParseError:
        if self._pos < len(self._tokens):
            token = self._tokens[self._pos]
            found = f"{token.text!r} at offset {token.start}"
        else:
            found = "end of statement"
        return SchemaParseError(f"expected {expected}, found {found}")

    def _peek(self, kind: str) -> str | None:
        """Return the next token's text (upper-cased for words) if it has ``kind``."""
        if self._pos < len(self._tokens) and self._tokens[self._pos].kind == kind:
            text = self._tokens[self._pos].text
            return text.upper() if kind == "word" else text
        return None

    def _accept_word(self, word: str) -> bool:
        if self._peek("word") == word:
            self._pos += 1
            return True
        return False

    def _expect_word(self, word: str) -> None:
        if not self._accept_word(word):
            raise self._error(word)

    def _expect_one_of(self, *words: str) -> str:
        word = self._peek("word")
        if word not in words:
            raise self._error(" or ".join(words))
        self._pos += 1
        return word

    def _accept_punct(self, punct: str) -> bool:
        if self._peek("punct") == punct:
            self._pos += 1
            return True
        return False

    def _expect_punct(self, punct: str) -> None:
        if not self._accept_punct(punct):
            raise self._error(repr(punct))

    def _expect_end(self) -> None:
        if self._pos < len(self._tokens):
            raise self._error("end of statement")

    def _identifier(self) -> str:
        if self._peek("word") is not None:
            text = self._tokens[self._pos].text
        elif self._peek("quoted") is not None:
            raw = self._tokens[self._pos].text
            text = raw[1:-1].replace('""', '"') if raw[0] == '"' else raw[1:-1]
        else:
            raise self._error("an identifier")
        self._pos += 1
        return text.lower()

    def _identifier_list(self) -> tuple[str, ...]:
        self._expect_punct("(")
        names = [self._identifier()]
        while self._accept_punct(","):
            names.append(self._identifier())
        self._expect_punct(")")
        return tuple(names)

    def _number(self) -> str:
        text = self._peek("number")
        if text is None or not text.isdigit():
            raise self._error("an integer")
        self._pos += 1
        return text

    def _group(self) -> str:
        """Consume a parenthesised group and return its rendered contents."""
        self._expect_punct("(")
        start, depth = self._pos, 1
        while depth:
            if self._pos >= len(self._tokens):
                raise self._error("')'")
            token = self._tokens[self._pos]
            if token.kind == "punct":
                depth += {"(": 1, ")": -1}.get(token.text, 0)
            self._pos += 1
        inner = self._tokens[start : self._pos - 1]
        if not inner:
            raise SchemaParseError("empty parenthesised expression")
        return _render(inner)

    def _accept_if_not_exists(self) -> None:
        if self._accept_word("IF"):
            self._expect_word("NOT")
            self._expect_word("EXISTS")

    # -- statements

    def _create_table(self) -> _TableDraft:
        self._accept_if_not_exists()
        draft = _TableDraft(self._identifier(), [], [])
        self._expect_punct("(")
        while True:
            if self._peek("word") in _TABLE_CONSTRAINT_WORDS:
                draft.constraints.append(self._table_constraint())
            else:
                self._column(draft)
            if self._accept_punct(")"):
                break
            self._expect_punct(",")
        self._expect_end()
        return draft

    def _create_index(self, unique: bool) -> Index:
        self._accept_if_not_exists()
        name = self._identifier()
        self._expect_word("ON")
        table = self._identifier()
        columns = self._identifier_list()
        self._expect_end()
        return Index(name, table, columns, unique)

    def _table_constraint(self) -> Constraint:
        name = self._identifier() if self._accept_word("CONSTRAINT") else ""
        if self._accept_word("PRIMARY"):
            self._expect_word("KEY")
            return Constraint(name, PRIMARY_KEY, self._identifier_list())
        if self._accept_word("UNIQUE"):
            return Constraint(name, UNIQUE, self._identifier_list())
        if self._accept_word("CHECK"):
            return Constraint(name, CHECK, expression=self._group())
        self._expect_word("FOREIGN")
        self._expect_word("KEY")
        columns = self._identifier_list()
        self._expect_word("REFERENCES")
        return self._references(name, columns)

    def _references(self, name: str, columns: tuple[str, ...]) -> Constraint:
        ref_table = self._identifier()
        ref_columns = self._identifier_list() if self._peek("punct") == "(" else ()
        actions = []
        while self._accept_word("ON"):
            event = self._expect_one_of("DELETE", "UPDATE")
            action = self._expect_one_of("CASCADE", "RESTRICT", "SET", "NO")
            if action == "SET":
                action += " " + self._expect_one_of("NULL", "DEFAULT")
            elif action == "NO":
                action += " " + self._expect_one_of("ACTION")
            actions.append(f"ON {event} {action}")
        return Constraint(name, FOREIGN_KEY, columns, ref_table, ref_columns, actions=" ".join(actions))

    def _column(self, draft: _TableDraft) -> None:
        name = self._identifier()
        data_type = self._data_type()
        nullable, default = True, None
        while self._peek("punct") not in (",", ")"):
            constraint_name = self._identifier() if self._accept_word("CONSTRAINT") else ""
            if self._accept_word("NOT"):
                self._expect_word("NULL")
                nullable = False
            elif self._accept_word("NULL"):
                nullable = True
            elif self._accept_word("DEFAULT"):
                default = self._default_expression()
            elif self._accept_word("PRIMARY"):
                self._expect_word("KEY")
                draft.constraints.append(Constraint(constraint_name, PRIMARY_KEY, (name,)))
            elif self._accept_word("UNIQUE"):
                draft.constraints.append(Constraint(constraint_name, UNIQUE, (name,)))
            elif self._accept_word("CHECK"):
                draft.constraints.append(
                    Constraint(constraint_name, CHECK, (name,), expression=self._group())
                )
            elif self._accept_word("REFERENCES"):
                draft.constraints.append(self._references(constraint_name, (name,)))
            else:
                raise self._error("a column constraint")
        draft.columns.append(Column(name, data_type, nullable, default))

    def _data_type(self) -> str:
        first = self._peek("word")
        if first is None or first in _COLUMN_CLAUSE_WORDS:
            raise self._error("a data type")
        self._pos += 1
        words, args, suffix = [first, *self._type_words()], [], []
        if self._accept_punct("("):
            args.append(self._number())
            while self._accept_punct(","):
                args.append(self._number())
            self._expect_punct(")")
            suffix = self._type_words()
        return _normalize_type(words, args, suffix)

    def _type_words(self) -> list[str]:
        words = []
        while (word := self._peek("word")) in _TYPE_CONTINUATION_WORDS:
            words.append(word)
            self._pos += 1
        return words

    def _default_expression(self) -> str | None:
        start, depth = self._pos, 0
        while self._pos < len(self._tokens):
            token = self._tokens[self._pos]
            if token.kind == "punct" and token.text in ",)" and depth == 0:
                break
            if depth == 0 and self._pos > start and self._peek("word") in _COLUMN_CLAUSE_WORDS:
                break
            if token.kind == "punct":
                depth += {"(": 1, ")": -1}.get(token.text, 0)
            self._pos += 1
        if self._pos == start:
            raise self._error("a default expression")
        rendered = _render(self._tokens[start : self._pos])
        return None if rendered.upper() == "NULL" else rendered


# --------------------------------------------------------------------------- assembly


def _default_constraint_name(table: str, constraint: Constraint) -> str:
    if constraint.kind == PRIMARY_KEY:
        return f"{table}_pkey"
    suffix = {UNIQUE: "key", CHECK: "check", FOREIGN_KEY: "fkey"}[constraint.kind]
    return "_".join([table, *constraint.columns, suffix])


def _name_constraints(table: str, constraints: list[Constraint]) -> list[Constraint]:
    used = {constraint.name for constraint in constraints if constraint.name}
    named = []
    for constraint in constraints:
        if not constraint.name:
            stem = _default_constraint_name(table, constraint)
            name, counter = stem, 0
            while name in used:
                counter += 1
                name = f"{stem}{counter}"
            used.add(name)
            constraint = replace(constraint, name=name)
        named.append(constraint)
    return named


def _primary_key_columns(constraints: Iterable[Constraint]) -> tuple[str, ...]:
    return next((c.columns for c in constraints if c.kind == PRIMARY_KEY), ())


def _reject_duplicates(names: Iterable[str], code: str, what: str) -> None:
    seen: set[str] = set()
    for name in names:
        if name in seen:
            raise SchemaValidationError(code, f"duplicate {what} {name!r}")
        seen.add(name)


def parse_schema(sql: str) -> Schema:
    """Parse a DDL script into a validated, normalised :class:`Schema`."""
    drafts: list[_TableDraft] = []
    indexes: list[Index] = []
    for tokens in _split_statements(_tokenize(sql)):
        parsed = _Parser(tokens).statement()
        if isinstance(parsed, Index):
            indexes.append(parsed)
        else:
            drafts.append(parsed)

    _reject_duplicates((draft.name for draft in drafts), "duplicate_table", "table")
    by_name = {draft.name: draft for draft in drafts}
    table_indexes: dict[str, list[Index]] = {name: [] for name in by_name}
    for index in indexes:
        if index.table not in by_name:
            raise SchemaValidationError(
                "unknown_table", f"index {index.name!r} targets unknown table {index.table!r}"
            )
        table_indexes[index.table].append(index)

    tables = []
    for draft in drafts:
        constraints = []
        for constraint in _name_constraints(draft.name, draft.constraints):
            if constraint.kind == FOREIGN_KEY and not constraint.ref_columns:
                target = by_name.get(constraint.ref_table or "")
                if target is not None:
                    constraint = replace(
                        constraint, ref_columns=_primary_key_columns(target.constraints)
                    )
            constraints.append(constraint)
        key_columns = set(_primary_key_columns(constraints))
        columns = tuple(
            replace(column, nullable=False) if column.name in key_columns else column
            for column in draft.columns
        )
        tables.append(
            Table(
                draft.name,
                columns,
                tuple(sorted(constraints, key=_constraint_sort_key)),
                tuple(sorted(table_indexes[draft.name], key=lambda index: index.name)),
            )
        )
    schema = Schema(tuple(sorted(tables, key=lambda table: table.name)))
    validate_schema(schema)
    return schema


# --------------------------------------------------------------------------- validation


def validate_schema(schema: Schema) -> None:
    """Raise :class:`SchemaValidationError` on the first structural problem found."""
    _reject_duplicates(schema.table_names, "duplicate_table", "table")
    for table in schema.tables:
        _validate_table(table)
    _reject_duplicates((index.name for index in schema.indexes), "duplicate_index", "index")
    tables = {table.name: table for table in schema.tables}
    for table in schema.tables:
        for foreign_key in table.foreign_keys:
            _validate_foreign_key(table, foreign_key, tables)


def _validate_table(table: Table) -> None:
    if not table.columns:
        raise SchemaValidationError("empty_table", f"table {table.name!r} has no columns")
    _reject_duplicates(table.column_names, "duplicate_column", f"column in table {table.name!r}")
    _reject_duplicates(
        (c.name for c in table.constraints),
        "duplicate_constraint",
        f"constraint in table {table.name!r}",
    )
    if sum(c.kind == PRIMARY_KEY for c in table.constraints) > 1:
        raise SchemaValidationError(
            "duplicate_primary_key", f"table {table.name!r} declares more than one primary key"
        )
    columns = set(table.column_names)
    for owner, owner_columns in [
        *((f"constraint {c.name!r}", c.columns) for c in table.constraints),
        *((f"index {ix.name!r}", ix.columns) for ix in table.indexes),
    ]:
        for column in owner_columns:
            if column not in columns:
                raise SchemaValidationError(
                    "unknown_column",
                    f"{owner} references unknown column {table.name}.{column}",
                )
    for index in table.indexes:
        if index.table != table.name:
            raise SchemaValidationError(
                "unknown_table", f"index {index.name!r} is attached to table {table.name!r}"
            )


def _validate_foreign_key(table: Table, foreign_key: Constraint, tables: dict[str, Table]) -> None:
    def invalid(reason: str) -> SchemaValidationError:
        return SchemaValidationError(
            "invalid_foreign_key", f"foreign key {table.name}.{foreign_key.name} {reason}"
        )

    target = tables.get(foreign_key.ref_table or "")
    if target is None:
        raise invalid(f"references unknown table {foreign_key.ref_table!r}")
    if not foreign_key.ref_columns:
        raise invalid(f"names no columns and {target.name!r} has no primary key")
    if len(foreign_key.ref_columns) != len(foreign_key.columns):
        raise invalid("has mismatched column counts")
    for column in foreign_key.ref_columns:
        if target.column(column) is None:
            raise invalid(f"references unknown column {target.name}.{column}")
    if frozenset(foreign_key.ref_columns) not in target.unique_keys():
        raise invalid(
            f"target {target.name}({', '.join(foreign_key.ref_columns)}) "
            "is not a primary key or unique constraint"
        )
