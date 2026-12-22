"""Summarize the structural differences between two SQL table definitions.

Pure standard library: no database, network or file access, so it behaves the
same in a public repo and in a private repo.  :func:`diff_table_definitions`
takes two normalized PostgreSQL ``CREATE TABLE`` statements (one per input)
and returns one :class:`SchemaChange` per difference, and
:func:`summarize_changes` renders those changes as text.

Both definitions are reduced to a canonical form before they are compared:

* comments, whitespace and the case of unquoted words are ignored, while
  string literals and case-sensitive quoted identifiers are preserved;
* common type aliases are unified (``int4`` and ``integer``, ``varchar`` and
  ``character varying``, ``timestamptz`` and ``timestamp with time zone``);
* column-level ``PRIMARY KEY``, ``UNIQUE``, ``CHECK`` and ``REFERENCES``
  clauses become the equivalent table constraints;
* primary key and identity columns are ``NOT NULL``.

Constraints that differ only in that one side leaves them unnamed are equal.
Columns are matched by name, so a renamed column is reported as one removed
and one added column.  Expressions are compared token by token, not by
meaning: ``(a > 0)`` and ``((a > 0))`` differ.  Table names are compared as
written, so adding a schema qualifier is reported as a rename.

Anything that cannot be compared faithfully (``LIKE``, ``INHERITS``,
partitioning, storage options, several statements, ...) raises
:class:`ValueError` instead of being silently dropped.

Maintained by The Ormas team.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import asdict, dataclass, replace

__all__ = [
    "CHANGE_KINDS",
    "Column",
    "Constraint",
    "SchemaChange",
    "TableDefinition",
    "diff_table_definitions",
    "parse_table_definition",
    "summarize_changes",
]

#: Kinds of change, in the order they are reported.
CHANGE_KINDS = (
    "table_renamed",
    "column_added",
    "column_removed",
    "column_type_changed",
    "column_nullability_changed",
    "column_default_changed",
    "column_collation_changed",
    "column_generation_changed",
    "columns_reordered",
    "constraint_added",
    "constraint_removed",
    "constraint_changed",
    "constraint_renamed",
)
_KIND_ORDER = {kind: index for index, kind in enumerate(CHANGE_KINDS)}


@dataclass(frozen=True)
class Column:
    """One column in canonical form; absent clauses are ``None``."""

    name: str
    data_type: str
    nullable: bool = True
    default: str | None = None
    collation: str | None = None
    generated: str | None = None


@dataclass(frozen=True)
class Constraint:
    """One table constraint; ``kind`` is e.g. ``"primary key"`` or ``"check"``."""

    name: str | None
    kind: str
    definition: str


@dataclass(frozen=True)
class TableDefinition:
    """A parsed table: columns in declared order, constraints sorted."""

    name: str
    columns: tuple[Column, ...]
    constraints: tuple[Constraint, ...]


@dataclass(frozen=True)
class SchemaChange:
    """One structural difference between two table definitions.

    ``target`` names the table, column or constraint concerned (an unnamed
    constraint is named by its definition).  ``before`` is ``None`` for
    additions and ``after`` is ``None`` for removals.
    """

    kind: str
    target: str
    before: str | None
    after: str | None
    message: str

    def to_dict(self) -> dict[str, str | None]:
        return asdict(self)


# --- Tokenizing -------------------------------------------------------------

_TOKEN_RE = re.compile(
    r"""
    (?P<space>\s+|--[^\n]*)
    |(?P<comment>/\*)
    |(?P<string>[Ee]'(?:\\.|''|[^'\\])*'|(?:[BbXxNn]|[Uu]&)?'(?:''|[^'])*')
    |(?P<quoted>"(?:""|[^"])+")
    |(?P<dollar>(?P<tag>\$(?:[^\W\d]\w*)?\$).*?(?P=tag))
    |(?P<word>[^\W\d][\w$]*)
    |(?P<number>(?:\d+(?:\.\d*)?|\.\d+)(?:[Ee][+-]?\d+)?|\$\d+)
    |(?P<punct>::|[()\[\],;.:])
    |(?P<operator>(?:(?!--|/\*)[+\-*/<>=~!@\#%^&|`?])+)
    """,
    re.VERBOSE | re.DOTALL,
)
_COMMENT_EDGE_RE = re.compile(r"/\*|\*/")
_PLAIN_IDENTIFIER_RE = re.compile(r"[a-z_][a-z0-9_$]*\Z")
# Quoted identifiers that would change meaning if their quotes were dropped.
_KEEP_QUOTED = frozenset(
    "all and any array as case char check collate column constraint current_date "
    "current_time current_timestamp current_user default else end false for "
    "foreign from in localtime localtimestamp not null on or order primary "
    "references select session_user table then to true unique user when where".split()
)


@dataclass(frozen=True)
class _Token:
    kind: str
    text: str

    def is_word(self, *words: str) -> bool:
        return self.kind == "word" and self.text in words


def _skip_comment(sql: str, position: int) -> int:
    """Return the end of the (possibly nested) block comment at ``position``."""
    depth = 0
    for edge in _COMMENT_EDGE_RE.finditer(sql, position):
        depth += 1 if edge.group() == "/*" else -1
        if depth == 0:
            return edge.end()
    raise ValueError("unterminated block comment")


def _tokenize(sql: str) -> list[_Token]:
    tokens: list[_Token] = []
    position = 0
    while position < len(sql):
        match = _TOKEN_RE.match(sql, position)
        if match is None:
            raise ValueError(f"unexpected or unterminated input at offset {position}")
        kind, text = match.lastgroup, match.group()
        position = match.end()
        if kind == "space":
            continue
        if kind == "comment":
            position = _skip_comment(sql, match.start())
            continue
        if kind == "word":
            text = text.lower()
        elif kind == "quoted":
            inner = text[1:-1]
            if _PLAIN_IDENTIFIER_RE.match(inner) and inner not in _KEEP_QUOTED:
                kind, text = "name", inner
        elif kind == "operator" and len(text) > 1 and not set(text) & set("~!@#^&|`?%"):
            # As in PostgreSQL, "=-1" is "=" followed by "-1".
            trimmed = text.rstrip("+-") or text[0]
            position -= len(text) - len(trimmed)
            text = trimmed
        tokens.append(_Token(kind, text))
    return tokens


_SPACE_BEFORE_PAREN = frozenset(
    "all and any array as by check distinct else exclude exists in key not or "
    "then unique using when where with".split()
)


def _render(tokens: list[_Token]) -> str:
    """Join tokens with canonical spacing."""
    parts: list[str] = []
    for index, token in enumerate(tokens):
        if index:
            previous = tokens[index - 1]
            earlier = tokens[index - 2] if index > 1 else None
            unary = previous.text in ("-", "+") and (
                earlier is None or earlier.kind == "operator" or earlier.text in ("(", ",")
            )
            call = token.text == "(" and (
                previous.kind in ("name", "quoted")
                or (previous.kind == "word" and previous.text not in _SPACE_BEFORE_PAREN)
            )
            if not (
                unary
                or call
                or previous.text in ("(", "[", ".", "::")
                or token.text in (")", "]", "[", ",", ".", "::")
            ):
                parts.append(" ")
        parts.append(token.text)
    return "".join(parts)


# --- Parsing ----------------------------------------------------------------


class _Cursor:
    def __init__(self, tokens: list[_Token]) -> None:
        self.tokens = tokens
        self.position = 0

    def done(self) -> bool:
        return self.position >= len(self.tokens)

    def peek(self, offset: int = 0) -> _Token:
        index = self.position + offset
        return self.tokens[index] if index < len(self.tokens) else _Token("end", "")

    def take(self) -> _Token:
        if self.done():
            raise ValueError("unexpected end of definition")
        self.position += 1
        return self.tokens[self.position - 1]

    def accept(self, *words: str) -> bool:
        """Consume ``words`` if they come next, in order."""
        if not all(self.peek(i).is_word(word) for i, word in enumerate(words)):
            return False
        self.position += len(words)
        return True

    def expect(self, *words: str) -> None:
        if not self.accept(*words):
            raise ValueError(f"expected {' '.join(words).upper()} near {self.peek().text!r}")

    def group(self) -> list[_Token]:
        """Consume a balanced parenthesized group, including its parentheses."""
        if self.peek().text != "(":
            raise ValueError(f"expected '(' near {self.peek().text!r}")
        start, depth = self.position, 0
        while True:
            text = self.take().text
            depth += (text == "(") - (text == ")")
            if depth == 0:
                return self.tokens[start : self.position]

    def identifier(self) -> str:
        token = self.take()
        if token.kind not in ("word", "name", "quoted"):
            raise ValueError(f"expected an identifier, got {token.text!r}")
        return token.text

    def qualified_name(self) -> str:
        parts = [self.identifier()]
        while self.peek().text == ".":
            self.take()
            parts.append(self.identifier())
        return ".".join(parts)


def _split_elements(tokens: list[_Token]) -> list[list[_Token]]:
    """Split the inside of the table's parentheses at top-level commas."""
    if not tokens:
        return []
    elements: list[list[_Token]] = [[]]
    depth = 0
    for token in tokens:
        depth += (token.text in ("(", "[")) - (token.text in (")", "]"))
        if token.text == "," and depth == 0:
            elements.append([])
        else:
            elements[-1].append(token)
    if not all(elements):
        raise ValueError("empty column or constraint definition")
    return elements


_TYPE_ALIASES = {
    "int": "integer",
    "int4": "integer",
    "int8": "bigint",
    "int2": "smallint",
    "bool": "boolean",
    "varchar": "character varying",
    "char": "character",
    "bpchar": "character",
    "decimal": "numeric",
    "float8": "double precision",
    "float4": "real",
    "varbit": "bit varying",
    "serial4": "serial",
    "serial8": "bigserial",
}
_TYPE_RE = re.compile(
    r"(?P<base>[^(\[]+?)(?P<args>\([^)]*\))?"
    r"(?P<zone> with(?:out)? time zone)?(?P<array>(?:\[\d*\]| array.*)*)\Z"
)


def _canonical_type(rendered: str) -> str:
    match = _TYPE_RE.match(rendered)
    if match is None:
        return rendered
    base, args, zone, array = (match.group(g) or "" for g in ("base", "args", "zone", "array"))
    if base in ("timestamptz", "timetz"):
        base, zone = base[:-2], " with time zone"
    elif base in ("timestamp", "time") and not zone:
        zone = " without time zone"
    return _TYPE_ALIASES.get(base, base) + args + zone + array


_COLUMN_CLAUSES = (
    "constraint", "not", "null", "default", "primary", "unique", "check",
    "references", "collate", "generated", "deferrable", "initially",
)


def _default_expression(cursor: _Cursor) -> str:
    """Consume a ``DEFAULT`` expression up to the next column clause."""
    start = cursor.position
    depth = 0
    first = cursor.take()
    depth += (first.text == "(") + first.is_word("case")
    while not cursor.done():
        token = cursor.peek()
        if depth == 0 and token.is_word(*_COLUMN_CLAUSES):
            previous = cursor.tokens[cursor.position - 1]
            if token.text == "not":
                if cursor.peek(1).is_word("null", "deferrable") and not previous.is_word("is"):
                    break
            elif not (token.text == "null" and previous.is_word("is", "not")):
                break
        depth += (token.text in ("(", "[")) + token.is_word("case")
        depth -= (token.text in (")", "]")) + token.is_word("end")
        cursor.take()
    return _render(cursor.tokens[start : cursor.position])


def _deferral(cursor: _Cursor) -> None:
    while True:
        if cursor.accept("deferrable") or cursor.accept("not", "deferrable"):
            continue
        if cursor.accept("initially"):
            cursor.take()
            continue
        return


def _skip_reference(cursor: _Cursor) -> None:
    """Consume what follows ``REFERENCES`` in a column clause."""
    cursor.qualified_name()
    if cursor.peek().text == "(":
        cursor.group()
    while True:
        _deferral(cursor)
        if cursor.accept("match"):
            cursor.take()
        elif cursor.accept("on", "delete") or cursor.accept("on", "update"):
            if cursor.accept("set", "null") or cursor.accept("set", "default"):
                if cursor.peek().text == "(":
                    cursor.group()
            elif not (cursor.accept("cascade") or cursor.accept("restrict")):
                cursor.expect("no", "action")
        else:
            return


def _parse_column(element: list[_Token]) -> tuple[Column, list[Constraint]]:
    cursor = _Cursor(element)
    name = cursor.identifier()
    start, depth = cursor.position, 0
    while not cursor.done():
        token = cursor.peek()
        if depth == 0 and token.is_word(*_COLUMN_CLAUSES):
            break
        if token.is_word("storage", "compression"):
            raise ValueError(f"column {name}: {token.text.upper()} is not supported")
        depth += (token.text in ("(", "[")) - (token.text in (")", "]"))
        cursor.take()
    data_type = _canonical_type(_render(element[start : cursor.position]))
    if not data_type:
        raise ValueError(f"column {name}: missing data type")

    nullable, default, collation, generated = True, None, None, None
    constraints: list[Constraint] = []
    constraint_name: str | None = None
    # Constraint clauses render as if they had been written at table level.
    columns = f"({name})"
    while not cursor.done():
        if cursor.accept("constraint"):
            constraint_name = cursor.identifier()
            continue
        start = cursor.position
        kind = prefix = None
        if cursor.accept("not", "null"):
            nullable = False
        elif cursor.accept("null"):
            pass
        elif cursor.accept("default"):
            default = _default_expression(cursor)
        elif cursor.accept("collate"):
            collation = cursor.qualified_name()
        elif cursor.accept("generated"):
            if not cursor.accept("always"):
                cursor.expect("by", "default")
            cursor.expect("as")
            if not cursor.accept("identity"):
                cursor.group()
                cursor.expect("stored")
            else:
                nullable = False
                if cursor.peek().text == "(":
                    cursor.group()
            generated = _render(element[start + 1 : cursor.position])
        elif cursor.accept("primary", "key"):
            nullable = False
            _deferral(cursor)
            kind, prefix = "primary key", f"primary key {columns}"
            start += 2
        elif cursor.accept("unique"):
            nulls = ""
            if cursor.accept("nulls", "not", "distinct"):
                nulls = " nulls not distinct"
            else:
                cursor.accept("nulls", "distinct")
            start = cursor.position
            _deferral(cursor)
            kind, prefix = "unique", f"unique{nulls} {columns}"
        elif cursor.accept("check"):
            cursor.group()
            cursor.accept("no", "inherit")
            kind, prefix = "check", "check"
            start += 1
        elif cursor.accept("references"):
            _skip_reference(cursor)
            kind, prefix = "foreign key", f"foreign key {columns}"
        else:
            raise ValueError(f"column {name}: unsupported clause near {cursor.peek().text!r}")
        if kind is not None:
            suffix = _render(element[start : cursor.position])
            definition = f"{prefix} {suffix}" if suffix else prefix
            constraints.append(Constraint(constraint_name, kind, definition))
        constraint_name = None
    return Column(name, data_type, nullable, default, collation, generated), constraints


def _is_table_constraint(element: list[_Token]) -> bool:
    cursor = _Cursor(element)
    if cursor.peek().is_word("exclude"):
        return cursor.peek(1).text == "(" or cursor.peek(1).is_word("using")
    return cursor.peek().is_word("constraint", "primary", "unique", "check", "foreign")


def _parse_constraint(element: list[_Token]) -> tuple[Constraint, list[str]]:
    """Parse a table constraint, also returning any primary key columns."""
    cursor = _Cursor(element)
    name = cursor.identifier() if cursor.accept("constraint") else None
    start = cursor.position
    key_columns: list[str] = []
    if cursor.accept("primary", "key"):
        kind = "primary key"
        key_columns = [t.text for t in cursor.group()[1:-1] if t.text != ","]
    elif cursor.accept("foreign", "key"):
        kind = "foreign key"
    else:
        kind = cursor.identifier()
        if kind not in ("unique", "check", "exclude"):
            raise ValueError(f"unsupported table constraint {kind!r}")
    return Constraint(name, kind, _render(element[start:])), key_columns


def parse_table_definition(ddl: str) -> TableDefinition:
    """Parse one ``CREATE TABLE`` statement into its canonical form.

    Raises:
        TypeError: When ``ddl`` is not a string.
        ValueError: When the statement is malformed or uses an unsupported
            feature, repeats a column or constraint name, declares two primary
            keys or a primary key over an unknown column.
    """
    if not isinstance(ddl, str):
        raise TypeError(f"table definition must be a string, got {type(ddl).__name__}")
    cursor = _Cursor(_tokenize(ddl))
    cursor.expect("create", "table")
    cursor.accept("if", "not", "exists")
    table = cursor.qualified_name()
    elements = _split_elements(cursor.group()[1:-1])
    if cursor.peek().text == ";":
        cursor.take()
    if not cursor.done():
        raise ValueError(f"unsupported text after table body near {cursor.peek().text!r}")

    columns: dict[str, Column] = {}
    constraints: list[Constraint] = []
    key_columns: list[str] = []
    for element in elements:
        if element[0].is_word("like"):
            raise ValueError("LIKE clauses are not supported")
        if _is_table_constraint(element):
            constraint, keys = _parse_constraint(element)
            constraints.append(constraint)
            key_columns += keys
            continue
        column, inline = _parse_column(element)
        if column.name in columns:
            raise ValueError(f"duplicate column {column.name!r}")
        columns[column.name] = column
        constraints += inline

    names = [c.name for c in constraints if c.name is not None]
    if len(names) != len(set(names)):
        raise ValueError("duplicate constraint name")
    if sum(c.kind == "primary key" for c in constraints) > 1:
        raise ValueError("multiple primary keys")
    for key in key_columns:
        if key not in columns:
            raise ValueError(f"primary key names unknown column {key!r}")
        columns[key] = replace(columns[key], nullable=False)
    return TableDefinition(
        table, tuple(columns.values()), tuple(sorted(constraints, key=_constraint_key))
    )


# --- Diffing ----------------------------------------------------------------


def _constraint_key(constraint: Constraint) -> tuple[str, str, str]:
    return constraint.kind, constraint.definition, constraint.name or ""


def _describe(constraint: Constraint) -> str:
    if constraint.name is None:
        return constraint.definition
    return f"constraint {constraint.name} {constraint.definition}"


def _change(
    kind: str, target: str, before: str | None, after: str | None, message: str
) -> SchemaChange:
    return SchemaChange(kind, target, before, after, message)


def _diff_column(old: Column, new: Column) -> Iterable[SchemaChange]:
    def nullability(column: Column) -> str:
        return "null" if column.nullable else "not null"

    for kind, label, before, after in (
        ("column_type_changed", "type", old.data_type, new.data_type),
        ("column_nullability_changed", "nullability", nullability(old), nullability(new)),
        ("column_default_changed", "default", old.default, new.default),
        ("column_collation_changed", "collation", old.collation, new.collation),
        ("column_generation_changed", "generation", old.generated, new.generated),
    ):
        if before != after:
            shown_before = "none" if before is None else before
            shown_after = "none" if after is None else after
            yield _change(
                kind, old.name, before, after,
                f"column {old.name}: {label} changed from {shown_before} to {shown_after}",
            )


def _diff_columns(old: TableDefinition, new: TableDefinition) -> Iterable[SchemaChange]:
    old_columns = {c.name: c for c in old.columns}
    new_columns = {c.name: c for c in new.columns}
    for name, column in new_columns.items():
        if name not in old_columns:
            detail = column.data_type + ("" if column.nullable else " not null")
            if column.default is not None:
                detail += f" default {column.default}"
            yield _change(
                "column_added", name, None, detail, f"column {name} added: {detail}"
            )
    for name, column in old_columns.items():
        if name not in new_columns:
            yield _change(
                "column_removed", name, column.data_type, None,
                f"column {name} removed (was {column.data_type})",
            )
        else:
            yield from _diff_column(column, new_columns[name])
    old_order = ", ".join(n for n in old_columns if n in new_columns)
    new_order = ", ".join(n for n in new_columns if n in old_columns)
    if old_order != new_order:
        yield _change(
            "columns_reordered", old.name, old_order, new_order,
            f"columns reordered from ({old_order}) to ({new_order})",
        )


def _pair(
    old: list[Constraint], new: list[Constraint], matches
) -> list[tuple[Constraint, Constraint]]:
    """Remove and return the pairs from ``old`` and ``new`` that ``matches``."""
    pairs = []
    for before in list(old):
        for after in new:
            if matches(before, after):
                pairs.append((before, after))
                old.remove(before)
                new.remove(after)
                break
    return pairs


def _diff_constraints(
    old_constraints: tuple[Constraint, ...], new_constraints: tuple[Constraint, ...]
) -> Iterable[SchemaChange]:
    old, new = list(old_constraints), list(new_constraints)

    def same_body(a: Constraint, b: Constraint) -> bool:
        return (a.kind, a.definition) == (b.kind, b.definition)

    _pair(old, new, lambda a, b: a == b)
    for a, b in _pair(old, new, lambda a, b: a.name is not None and a.name == b.name):
        yield _change(
            "constraint_changed", a.name, a.definition, b.definition,
            f"constraint {a.name} changed from {a.definition} to {b.definition}",
        )
    # An unnamed constraint equals its named twin; two names mean a rename.
    _pair(old, new, lambda a, b: same_body(a, b) and None in (a.name, b.name))
    for a, b in _pair(old, new, same_body):
        yield _change(
            "constraint_renamed", a.name, a.name, b.name,
            f"constraint {a.name} renamed to {b.name}",
        )
    for constraint in new:
        yield _change(
            "constraint_added", constraint.name or constraint.definition,
            None, constraint.definition, f"{_describe(constraint)} added",
        )
    for constraint in old:
        yield _change(
            "constraint_removed", constraint.name or constraint.definition,
            constraint.definition, None, f"{_describe(constraint)} removed",
        )


def diff_table_definitions(before: str, after: str) -> list[SchemaChange]:
    """Return the structural changes from table ``before`` to table ``after``.

    The result is sorted by kind (in :data:`CHANGE_KINDS` order), then target
    and values, so it depends only on the two definitions.  An empty list means
    they are structurally identical.

    Raises:
        TypeError: When a definition is not a string.
        ValueError: See :func:`parse_table_definition`.
    """
    old = parse_table_definition(before)
    new = parse_table_definition(after)
    changes: list[SchemaChange] = []
    if old.name != new.name:
        changes.append(
            _change(
                "table_renamed", old.name, old.name, new.name,
                f"table {old.name} renamed to {new.name}",
            )
        )
    changes += _diff_columns(old, new)
    changes += _diff_constraints(old.constraints, new.constraints)
    return sorted(
        changes,
        key=lambda c: (_KIND_ORDER[c.kind], c.target, c.before or "", c.after or ""),
    )


def summarize_changes(changes: Iterable[SchemaChange]) -> str:
    """Render ``changes`` as a short signed text report, one line per change."""
    lines = [f"- {change.message}" for change in changes]
    if not lines:
        header = "No structural changes."
    else:
        noun = "change" if len(lines) == 1 else "changes"
        header = f"{len(lines)} structural {noun}:"
    return "\n".join([header, *lines, "", "Summary by The Ormas team."]) + "\n"
