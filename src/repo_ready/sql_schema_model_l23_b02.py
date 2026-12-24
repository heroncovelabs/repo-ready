"""Structured DDL parser and normalized SQL schema model.

The parser understands a deliberately small, deterministic subset of SQL DDL:

* ``CREATE TABLE [IF NOT EXISTS] name (column-defs, table-constraints)``
* ``CREATE [UNIQUE] INDEX [IF NOT EXISTS] name ON table [USING m] (cols) [WHERE expr]``

Column definitions accept ``NOT NULL``, ``NULL``, ``DEFAULT expr``,
``PRIMARY KEY``, ``UNIQUE``, ``REFERENCES t [(cols)] [ON DELETE|UPDATE action]``,
``CHECK (expr)`` and ``CONSTRAINT name`` prefixes.  Table constraints accept
``PRIMARY KEY``, ``UNIQUE``, ``FOREIGN KEY`` and ``CHECK``.  Anything else is
rejected with :class:`DDLParseError` instead of being silently ignored.

Unquoted identifiers are folded to lower case, quoted identifiers keep their
spelling.  Types are upper-cased, whitespace-collapsed and common aliases are
canonicalised (``INT`` -> ``INTEGER``, ``CHARACTER VARYING`` -> ``VARCHAR`` ...).
Expressions (defaults, checks, partial-index predicates) are re-rendered from
tokens so that formatting differences never produce spurious diffs.

:func:`build_schema` validates the model and fails closed with
:class:`SchemaValidationError` on duplicate tables, columns, indexes or
constraints, unknown columns and invalid foreign-key targets.
"""

from __future__ import annotations

import dataclasses
import re
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "CheckConstraint",
    "Column",
    "DDLParseError",
    "ForeignKey",
    "Index",
    "Schema",
    "SchemaValidationError",
    "Table",
    "UniqueConstraint",
    "ValidationIssue",
    "build_schema",
    "normalize_type",
    "parse_ddl",
    "quote_ident",
]


class DDLParseError(ValueError):
    """Raised when DDL text cannot be parsed into the supported subset."""


@dataclass(frozen=True)
class ValidationIssue:
    code: str
    message: str


class SchemaValidationError(ValueError):
    """Typed, fail-closed validation error carrying every detected issue."""

    def __init__(self, issues: Iterable[ValidationIssue]) -> None:
        ordered = tuple(sorted(set(issues), key=lambda i: (i.code, i.message)))
        if not ordered:
            raise ValueError("SchemaValidationError requires at least one issue")
        self.issues = ordered
        self.codes = tuple(sorted({issue.code for issue in ordered}))
        self.code = ordered[0].code
        super().__init__(
            "; ".join(f"{issue.code}: {issue.message}" for issue in ordered)
        )


# --------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Column:
    name: str
    data_type: str
    nullable: bool = True
    default: str | None = None


@dataclass(frozen=True)
class UniqueConstraint:
    name: str
    columns: tuple[str, ...]


@dataclass(frozen=True)
class CheckConstraint:
    name: str
    expression: str


@dataclass(frozen=True)
class ForeignKey:
    name: str
    columns: tuple[str, ...]
    ref_table: str
    ref_columns: tuple[str, ...] = ()
    on_delete: str | None = None
    on_update: str | None = None


@dataclass(frozen=True)
class Table:
    name: str
    columns: tuple[Column, ...]
    primary_key: tuple[str, ...] = ()
    primary_key_name: str | None = None
    uniques: tuple[UniqueConstraint, ...] = ()
    checks: tuple[CheckConstraint, ...] = ()
    foreign_keys: tuple[ForeignKey, ...] = ()

    def column(self, name: str) -> Column | None:
        for column in self.columns:
            if column.name == name:
                return column
        return None

    @property
    def column_names(self) -> tuple[str, ...]:
        return tuple(column.name for column in self.columns)

    @property
    def pk_constraint_name(self) -> str:
        return self.primary_key_name or f"{self.name}_pkey"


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
        return tuple(col.split(" ")[0] for col in self.columns)


@dataclass(frozen=True)
class Schema:
    """Validated schema.  ``tables`` and ``indexes`` are sorted by name."""

    tables: tuple[Table, ...] = ()
    indexes: tuple[Index, ...] = ()

    def table(self, name: str) -> Table | None:
        for table in self.tables:
            if table.name == name:
                return table
        return None

    def index(self, name: str) -> Index | None:
        for index in self.indexes:
            if index.name == name:
                return index
        return None

    @property
    def table_names(self) -> tuple[str, ...]:
        return tuple(table.name for table in self.tables)

    def indexes_for(self, table: str) -> tuple[Index, ...]:
        return tuple(index for index in self.indexes if index.table == table)


# --------------------------------------------------------------------------
# Identifiers and types
# --------------------------------------------------------------------------

_SIMPLE_IDENT_RE = re.compile(r"^[a-z_][a-z0-9_$]*$")
_RESERVED = frozenset(
    {
        "all", "and", "as", "asc", "by", "check", "column", "constraint",
        "create", "default", "desc", "distinct", "drop", "foreign", "from",
        "group", "in", "index", "key", "not", "null", "on", "or", "order",
        "primary", "references", "select", "table", "to", "unique", "user",
        "where",
    }
)


def quote_ident(name: str) -> str:
    """Render a normalized identifier, quoting it only when required."""
    parts = name.split(".")
    rendered = []
    for part in parts:
        if _SIMPLE_IDENT_RE.match(part) and part not in _RESERVED:
            rendered.append(part)
        else:
            rendered.append('"' + part.replace('"', '""') + '"')
    return ".".join(rendered)


_TYPE_ALIASES = {
    "INT": "INTEGER",
    "INT4": "INTEGER",
    "INT8": "BIGINT",
    "INT2": "SMALLINT",
    "BOOL": "BOOLEAN",
    "CHARACTER VARYING": "VARCHAR",
    "CHARACTER": "CHAR",
    "DECIMAL": "NUMERIC",
    "FLOAT8": "DOUBLE PRECISION",
    "FLOAT4": "REAL",
    "TIMESTAMPTZ": "TIMESTAMP WITH TIME ZONE",
    "TIMESTAMP WITHOUT TIME ZONE": "TIMESTAMP",
}


def normalize_type(text: str) -> str:
    """Canonicalise a SQL type spelling (case, whitespace, common aliases)."""
    collapsed = re.sub(r"\s+", " ", text.strip()).upper()
    collapsed = re.sub(r"\s*\(\s*", "(", collapsed)
    collapsed = re.sub(r"\s*\)", ")", collapsed)
    collapsed = re.sub(r"\s*,\s*", ",", collapsed)
    if not collapsed:
        raise DDLParseError("empty column type")
    match = re.match(r"^([A-Z][A-Z0-9_ ]*?)(\(.*\))?$", collapsed)
    if not match:
        return collapsed
    base, args = match.group(1).strip(), match.group(2) or ""
    base = _TYPE_ALIASES.get(base, base)
    return base + args


# --------------------------------------------------------------------------
# Tokenizer
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class _Token:
    kind: str  # word, qid, str, num, punct, op
    text: str
    pos: int

    @property
    def upper(self) -> str:
        return self.text.upper() if self.kind == "word" else ""


_TOKEN_RE = re.compile(
    r"""
    (?P<ws>\s+)
  | (?P<lcomment>--[^\n]*)
  | (?P<bcomment>/\*.*?\*/)
  | (?P<str>'(?:[^']|'')*')
  | (?P<dq>"(?:[^"]|"")*")
  | (?P<bq>`(?:[^`]|``)*`)
  | (?P<br>\[[^\]]*\])
  | (?P<num>\d+(?:\.\d+)?)
  | (?P<word>[A-Za-z_][A-Za-z0-9_$]*)
  | (?P<punct>[(),;.])
  | (?P<op>::|<>|<=|>=|!=|\|\||[=<>+\-*/%])
    """,
    re.VERBOSE | re.DOTALL,
)


def _tokenize(text: str) -> list[_Token]:
    tokens: list[_Token] = []
    pos = 0
    while pos < len(text):
        match = _TOKEN_RE.match(text, pos)
        if not match:
            raise DDLParseError(
                f"unexpected character {text[pos]!r} at offset {pos}"
            )
        kind = match.lastgroup
        value = match.group(0)
        if kind in ("dq", "bq"):
            quote = value[0]
            tokens.append(
                _Token("qid", value[1:-1].replace(quote * 2, quote), pos)
            )
        elif kind == "br":
            tokens.append(_Token("qid", value[1:-1], pos))
        elif kind not in ("ws", "lcomment", "bcomment"):
            tokens.append(_Token(kind, value, pos))
        pos = match.end()
    return tokens


def _render_expression(tokens: list[_Token]) -> str:
    """Render expression tokens canonically (lower-case words, tight parens)."""
    out: list[str] = []
    prev: _Token | None = None
    unary = False
    for index, token in enumerate(tokens):
        if token.kind == "word":
            text = token.text.lower()
        elif token.kind == "qid":
            text = quote_ident(token.text)
        else:
            text = token.text
        if prev is None or unary:
            out.append(text)
        elif text in (")", ",", ".") or (prev.text in ("(", ".")):
            out.append(text)
        elif text == "(" and prev.kind in ("word", "qid"):
            out.append(text)
        elif token.text == "::" or prev.text == "::":
            out.append(text)
        else:
            out.append(" " + text)
        before = tokens[index - 1] if index else None
        unary = token.kind == "op" and token.text in ("+", "-") and (
            before is None or before.kind == "op"
            or (before.kind == "punct" and before.text in ("(", ","))
        )
        prev = token
    return "".join(out)


# --------------------------------------------------------------------------
# Parser
# --------------------------------------------------------------------------

_COLUMN_CONSTRAINT_WORDS = frozenset(
    {"NOT", "NULL", "DEFAULT", "PRIMARY", "UNIQUE", "REFERENCES", "CHECK",
     "CONSTRAINT"}
)
_TYPE_CONTINUATION_WORDS = frozenset(
    {"PRECISION", "VARYING", "WITH", "WITHOUT", "TIME", "ZONE", "UNSIGNED"}
)
_FK_ACTIONS = ("CASCADE", "RESTRICT", "NO ACTION", "SET NULL", "SET DEFAULT")


class _Parser:
    def __init__(self, tokens: list[_Token]) -> None:
        self.tokens = tokens
        self.i = 0

    # -- primitives -------------------------------------------------------
    def peek(self, offset: int = 0) -> _Token | None:
        j = self.i + offset
        return self.tokens[j] if j < len(self.tokens) else None

    def at_end(self) -> bool:
        return self.i >= len(self.tokens)

    def next(self) -> _Token:
        token = self.peek()
        if token is None:
            raise DDLParseError("unexpected end of statement")
        self.i += 1
        return token

    def is_word(self, *words: str, offset: int = 0) -> bool:
        token = self.peek(offset)
        return token is not None and token.upper in words

    def is_punct(self, text: str) -> bool:
        token = self.peek()
        return token is not None and token.kind == "punct" and token.text == text

    def accept_word(self, word: str) -> bool:
        if self.is_word(word):
            self.i += 1
            return True
        return False

    def expect_word(self, word: str) -> None:
        token = self.next()
        if token.upper != word:
            raise DDLParseError(
                f"expected {word} at offset {token.pos}, found {token.text!r}"
            )

    def expect_punct(self, text: str) -> None:
        token = self.next()
        if token.kind != "punct" or token.text != text:
            raise DDLParseError(
                f"expected {text!r} at offset {token.pos}, found {token.text!r}"
            )

    def ident(self) -> str:
        token = self.next()
        if token.kind == "word":
            name = token.text.lower()
        elif token.kind == "qid":
            name = token.text
        else:
            raise DDLParseError(
                f"expected identifier at offset {token.pos}, found {token.text!r}"
            )
        if not name:
            raise DDLParseError(f"empty identifier at offset {token.pos}")
        return name

    def qualified_ident(self) -> str:
        parts = [self.ident()]
        while self.is_punct("."):
            self.i += 1
            parts.append(self.ident())
        return ".".join(parts)

    def ident_list(self) -> tuple[str, ...]:
        self.expect_punct("(")
        names = [self.ident()]
        while self.is_punct(","):
            self.i += 1
            names.append(self.ident())
        self.expect_punct(")")
        return tuple(names)

    def balanced(self) -> list[_Token]:
        """Consume ``( ... )`` and return the inner tokens."""
        self.expect_punct("(")
        depth = 1
        inner: list[_Token] = []
        while True:
            token = self.next()
            if token.kind == "punct" and token.text == "(":
                depth += 1
            elif token.kind == "punct" and token.text == ")":
                depth -= 1
                if depth == 0:
                    return inner
            inner.append(token)

    def until(self, stop_words: frozenset[str]) -> list[_Token]:
        """Consume tokens up to a depth-0 comma/close paren or stop word."""
        depth = 0
        collected: list[_Token] = []
        while not self.at_end():
            token = self.peek()
            assert token is not None
            if token.kind == "punct" and token.text == "(":
                depth += 1
            elif token.kind == "punct" and token.text == ")":
                if depth == 0:
                    break
                depth -= 1
            elif depth == 0 and token.kind == "punct" and token.text == ",":
                break
            elif depth == 0 and token.upper in stop_words:
                break
            collected.append(token)
            self.i += 1
        return collected

    def fail_unexpected(self) -> None:
        token = self.peek()
        if token is None:
            raise DDLParseError("unexpected end of statement")
        raise DDLParseError(
            f"unsupported or unexpected token {token.text!r} at offset {token.pos}"
        )

    # -- statements -------------------------------------------------------
    def statement(self, tables: list[Table], indexes: list[Index]) -> None:
        self.expect_word("CREATE")
        if self.accept_word("TABLE"):
            tables.append(self.create_table())
        elif self.is_word("UNIQUE", "INDEX"):
            unique = self.accept_word("UNIQUE")
            self.expect_word("INDEX")
            indexes.append(self.create_index(unique))
        else:
            self.fail_unexpected()
        if not self.at_end():
            self.fail_unexpected()

    def if_not_exists(self) -> None:
        if self.is_word("IF"):
            self.i += 1
            self.expect_word("NOT")
            self.expect_word("EXISTS")

    def create_index(self, unique: bool) -> Index:
        self.if_not_exists()
        name = self.qualified_ident()
        self.expect_word("ON")
        table = self.qualified_ident()
        method = None
        if self.accept_word("USING"):
            method = self.ident().lower()
        self.expect_punct("(")
        columns: list[str] = []
        while True:
            column = self.ident()
            if self.accept_word("DESC"):
                column += " DESC"
            else:
                self.accept_word("ASC")
            columns.append(column)
            if self.is_punct(","):
                self.i += 1
                continue
            break
        self.expect_punct(")")
        where = None
        if self.accept_word("WHERE"):
            where_tokens = list(self.tokens[self.i:])
            self.i = len(self.tokens)
            if not where_tokens:
                raise DDLParseError(f"empty WHERE clause for index {name!r}")
            where = _render_expression(where_tokens)
        return Index(
            name=name,
            table=table,
            columns=tuple(columns),
            unique=unique,
            method=method,
            where=where,
        )

    def create_table(self) -> Table:
        self.if_not_exists()
        name = self.qualified_ident()
        self.expect_punct("(")
        columns: list[Column] = []
        pk: list[tuple[str | None, tuple[str, ...]]] = []
        uniques: list[tuple[str | None, tuple[str, ...]]] = []
        checks: list[tuple[str | None, str]] = []
        fks: list[ForeignKey] = []
        while True:
            if self.is_word("CONSTRAINT", "PRIMARY", "UNIQUE", "FOREIGN", "CHECK"):
                self.table_constraint(name, pk, uniques, checks, fks)
            else:
                columns.append(self.column_def(name, pk, uniques, checks, fks))
            if self.is_punct(","):
                self.i += 1
                continue
            break
        self.expect_punct(")")
        return _assemble_table(name, columns, pk, uniques, checks, fks)

    def fk_tail(
        self, table: str, name: str | None, columns: tuple[str, ...]
    ) -> ForeignKey:
        ref_table = self.qualified_ident()
        ref_columns: tuple[str, ...] = ()
        if self.is_punct("("):
            ref_columns = self.ident_list()
        on_delete = on_update = None
        while self.is_word("ON"):
            self.i += 1
            if self.accept_word("DELETE"):
                which = "delete"
            elif self.accept_word("UPDATE"):
                which = "update"
            else:
                self.fail_unexpected()
            action = self.fk_action()
            if which == "delete":
                on_delete = action
            else:
                on_update = action
        return ForeignKey(
            name=name or f"fk_{_flat(table)}_{'_'.join(columns)}",
            columns=columns,
            ref_table=ref_table,
            ref_columns=ref_columns,
            on_delete=on_delete,
            on_update=on_update,
        )

    def fk_action(self) -> str:
        first = self.next().upper
        if first in ("CASCADE", "RESTRICT"):
            return first
        if first == "NO" and self.accept_word("ACTION"):
            return "NO ACTION"
        if first == "SET":
            second = self.next().upper
            if second in ("NULL", "DEFAULT"):
                return f"SET {second}"
        raise DDLParseError(
            f"unsupported foreign key action; expected one of {', '.join(_FK_ACTIONS)}"
        )

    def table_constraint(self, table, pk, uniques, checks, fks) -> None:
        cname = None
        if self.accept_word("CONSTRAINT"):
            cname = self.ident()
        if self.accept_word("PRIMARY"):
            self.expect_word("KEY")
            pk.append((cname, self.ident_list()))
        elif self.accept_word("UNIQUE"):
            uniques.append((cname, self.ident_list()))
        elif self.accept_word("FOREIGN"):
            self.expect_word("KEY")
            columns = self.ident_list()
            self.expect_word("REFERENCES")
            fks.append(self.fk_tail(table, cname, columns))
        elif self.accept_word("CHECK"):
            checks.append((cname, _render_expression(self.balanced())))
        else:
            self.fail_unexpected()

    def column_def(self, table, pk, uniques, checks, fks) -> Column:
        name = self.ident()
        type_tokens = self.until(_COLUMN_CONSTRAINT_WORDS)
        if not type_tokens:
            raise DDLParseError(f"column {name!r} in {table!r} has no type")
        type_text = ""
        for position, token in enumerate(type_tokens):
            if token.kind not in ("word", "num", "punct") or (
                position
                and token.kind == "word"
                and token.upper not in _TYPE_CONTINUATION_WORDS
            ):
                raise DDLParseError(
                    f"invalid type token {token.text!r} for column {name!r}"
                )
            type_text += token.text if token.kind == "punct" else " " + token.text
        data_type = normalize_type(type_text)
        nullable = True
        default = None
        while not self.at_end() and not self.is_punct(",") and not self.is_punct(")"):
            cname = None
            if self.accept_word("CONSTRAINT"):
                cname = self.ident()
            if self.accept_word("NOT"):
                self.expect_word("NULL")
                nullable = False
            elif self.accept_word("NULL"):
                nullable = True
            elif self.accept_word("DEFAULT"):
                if self.is_word("NULL"):
                    expr = [self.next()]
                else:
                    expr = self.until(_COLUMN_CONSTRAINT_WORDS)
                if not expr:
                    raise DDLParseError(f"empty DEFAULT for column {name!r}")
                default = _render_expression(expr)
            elif self.accept_word("PRIMARY"):
                self.expect_word("KEY")
                pk.append((cname, (name,)))
            elif self.accept_word("UNIQUE"):
                uniques.append((cname, (name,)))
            elif self.accept_word("REFERENCES"):
                fks.append(self.fk_tail(table, cname, (name,)))
            elif self.accept_word("CHECK"):
                checks.append((cname, _render_expression(self.balanced())))
            else:
                self.fail_unexpected()
        return Column(name=name, data_type=data_type, nullable=nullable, default=default)


def _flat(name: str) -> str:
    return name.replace(".", "_")


def _assemble_table(name, columns, pk, uniques, checks, fks) -> Table:
    if len(pk) > 1:
        raise SchemaValidationError(
            [ValidationIssue("multiple_primary_keys", f"table {name!r} declares {len(pk)} primary keys")]
        )
    pk_name, pk_cols = pk[0] if pk else (None, ())
    pk_set = set(pk_cols)
    columns = tuple(
        dataclasses.replace(column, nullable=False) if column.name in pk_set else column
        for column in columns
    )
    return Table(
        name=name,
        columns=columns,
        primary_key=tuple(pk_cols),
        primary_key_name=pk_name,
        uniques=tuple(
            UniqueConstraint(cname or f"uq_{_flat(name)}_{'_'.join(cols)}", tuple(cols))
            for cname, cols in uniques
        ),
        checks=tuple(
            CheckConstraint(cname or f"ck_{_flat(name)}_{n}", expr)
            for n, (cname, expr) in enumerate(checks, start=1)
        ),
        foreign_keys=tuple(fks),
    )


def _split_statements(tokens: list[_Token]) -> list[list[_Token]]:
    statements: list[list[_Token]] = []
    current: list[_Token] = []
    depth = 0
    for token in tokens:
        if token.kind == "punct" and token.text == "(":
            depth += 1
        elif token.kind == "punct" and token.text == ")":
            depth -= 1
            if depth < 0:
                raise DDLParseError(f"unbalanced ')' at offset {token.pos}")
        if token.kind == "punct" and token.text == ";" and depth == 0:
            if current:
                statements.append(current)
            current = []
            continue
        current.append(token)
    if depth != 0:
        raise DDLParseError("unbalanced parentheses")
    if current:
        statements.append(current)
    return statements


def parse_ddl(text: str) -> Schema:
    """Parse DDL text into a validated, normalized :class:`Schema`."""
    if not isinstance(text, str):
        raise TypeError("parse_ddl expects a string")
    tables: list[Table] = []
    indexes: list[Index] = []
    for statement in _split_statements(_tokenize(text)):
        _Parser(statement).statement(tables, indexes)
    return build_schema(tables, indexes)


# --------------------------------------------------------------------------
# Validation
# --------------------------------------------------------------------------


def _duplicates(names: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    dups: set[str] = set()
    for name in names:
        if name in seen:
            dups.add(name)
        seen.add(name)
    return sorted(dups)


def build_schema(
    tables: Iterable[Table], indexes: Iterable[Index] = ()
) -> Schema:
    """Validate tables and indexes, resolve FK targets, return a Schema."""
    tables = list(tables)
    indexes = list(indexes)
    issues: list[ValidationIssue] = []

    for dup in _duplicates(t.name for t in tables):
        issues.append(ValidationIssue("duplicate_table", f"table {dup!r} is defined more than once"))
    by_name: dict[str, Table] = {}
    for table in tables:
        by_name.setdefault(table.name, table)

    for table in tables:
        if not table.columns:
            issues.append(ValidationIssue("empty_table", f"table {table.name!r} has no columns"))
        for dup in _duplicates(table.column_names):
            issues.append(ValidationIssue("duplicate_column", f"column {dup!r} is defined more than once in table {table.name!r}"))
        known = set(table.column_names)
        constraint_names = [table.pk_constraint_name] if table.primary_key else []
        groups: list[tuple[str, tuple[str, ...]]] = []
        if table.primary_key:
            groups.append(("primary key", table.primary_key))
        for unique in table.uniques:
            groups.append((f"unique constraint {unique.name!r}", unique.columns))
            constraint_names.append(unique.name)
        for fk in table.foreign_keys:
            groups.append((f"foreign key {fk.name!r}", fk.columns))
            constraint_names.append(fk.name)
        constraint_names.extend(check.name for check in table.checks)
        for label, cols in groups:
            if not cols:
                issues.append(ValidationIssue("empty_constraint", f"{label} on {table.name!r} has no columns"))
            for dup in _duplicates(cols):
                issues.append(ValidationIssue("duplicate_constraint_column", f"{label} on {table.name!r} lists {dup!r} twice"))
            for col in cols:
                if col not in known:
                    issues.append(ValidationIssue("unknown_column", f"{label} on {table.name!r} references unknown column {col!r}"))
        for dup in _duplicates(constraint_names):
            issues.append(ValidationIssue("duplicate_constraint", f"constraint {dup!r} is defined more than once on table {table.name!r}"))

    resolved_tables: list[Table] = []
    for table in tables:
        resolved_fks: list[ForeignKey] = []
        for fk in table.foreign_keys:
            target = by_name.get(fk.ref_table)
            label = f"foreign key {fk.name!r} on {table.name!r}"
            if target is None:
                issues.append(ValidationIssue("invalid_foreign_key_table", f"{label} references unknown table {fk.ref_table!r}"))
                resolved_fks.append(fk)
                continue
            ref_columns = fk.ref_columns or target.primary_key
            if not ref_columns:
                issues.append(ValidationIssue("invalid_foreign_key_target", f"{label} omits referenced columns but {target.name!r} has no primary key"))
                resolved_fks.append(fk)
                continue
            missing = [c for c in ref_columns if c not in target.column_names]
            if missing:
                issues.append(ValidationIssue("invalid_foreign_key_column", f"{label} references unknown column(s) {', '.join(repr(m) for m in missing)} of {target.name!r}"))
            elif len(ref_columns) != len(fk.columns):
                issues.append(ValidationIssue("invalid_foreign_key_arity", f"{label} maps {len(fk.columns)} column(s) to {len(ref_columns)}"))
            else:
                keys = {frozenset(target.primary_key)} if target.primary_key else set()
                keys.update(frozenset(u.columns) for u in target.uniques)
                keys.update(
                    frozenset(i.column_names) for i in indexes
                    if i.unique and i.where is None and i.table == target.name
                )
                if frozenset(ref_columns) not in keys:
                    issues.append(ValidationIssue("invalid_foreign_key_target", f"{label} references {target.name!r}({', '.join(ref_columns)}) which is not a primary key or unique"))
                else:
                    for col, ref in zip(fk.columns, ref_columns):
                        local = table.column(col)
                        remote = target.column(ref)
                        if local and remote and local.data_type != remote.data_type:
                            issues.append(ValidationIssue("invalid_foreign_key_type", f"{label} column {col!r} ({local.data_type}) does not match {target.name!r}.{ref!r} ({remote.data_type})"))
            resolved_fks.append(dataclasses.replace(fk, ref_columns=tuple(ref_columns)))
        resolved_tables.append(dataclasses.replace(table, foreign_keys=tuple(resolved_fks)))

    for dup in _duplicates(i.name for i in indexes):
        issues.append(ValidationIssue("duplicate_index", f"index {dup!r} is defined more than once"))
    for index in indexes:
        target = by_name.get(index.table)
        if target is None:
            issues.append(ValidationIssue("unknown_index_table", f"index {index.name!r} targets unknown table {index.table!r}"))
            continue
        for dup in _duplicates(index.column_names):
            issues.append(ValidationIssue("duplicate_constraint_column", f"index {index.name!r} lists {dup!r} twice"))
        for col in index.column_names:
            if col not in target.column_names:
                issues.append(ValidationIssue("unknown_index_column", f"index {index.name!r} references unknown column {col!r} of {index.table!r}"))

    if issues:
        raise SchemaValidationError(issues)
    return Schema(
        tables=tuple(sorted(resolved_tables, key=lambda t: t.name)),
        indexes=tuple(sorted(indexes, key=lambda i: i.name)),
    )
