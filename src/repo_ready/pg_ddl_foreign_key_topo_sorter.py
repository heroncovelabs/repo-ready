"""Order PostgreSQL tables so every table is created after the tables it references.

``foreign_key_graph`` reads PostgreSQL DDL and returns a table -> referenced
tables mapping built from ``CREATE TABLE`` statements (inline column
``REFERENCES`` clauses and ``FOREIGN KEY`` table constraints) and from
``ALTER TABLE ... ADD [CONSTRAINT ...] FOREIGN KEY`` statements.  Other
statements are ignored.  String literals, dollar-quoted bodies and comments
are skipped, so a ``REFERENCES`` inside a default value or comment never
creates an edge.

Identifiers follow PostgreSQL rules: unquoted names fold to lower case and
double-quoted names keep their case.  Names qualified with ``default_schema``
(``public`` unless overridden) are reported unqualified, so ``public.users``
and ``users`` are the same table.  A name part that would need quoting to
round-trip (upper case, spaces, dots) is rendered in double quotes.

``sort_tables`` turns the graph into a ``TableOrder``:

- ``order``: a creation order, referenced tables first, ties broken by name;
- ``cycles``: circular foreign-key references, each a sorted group of tables;
- ``blocked``: tables in or depending on a cycle, which ``order`` omits;
- ``self_referencing``: tables with a foreign key to themselves, which is
  valid in PostgreSQL and does not affect the order;
- ``undeclared``: tables that are referenced or altered but never created in
  the DDL, for example ones that live in another migration.

``TableOrder.require_acyclic`` returns the order or raises
``CircularForeignKeyError`` naming every cycle.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

from .migration_dependency_graph import plan_migration

_WORD = re.compile(r"[A-Za-z_][A-Za-z0-9_$]*")
_DOLLAR_TAG = re.compile(r"\$(?:[A-Za-z_][A-Za-z0-9_]*)?\$")
_TABLE_PREFIXES = frozenset({"GLOBAL", "LOCAL", "TEMP", "TEMPORARY", "UNLOGGED"})


class CircularForeignKeyError(ValueError):
    """Raised when foreign keys form a cycle, so no creation order exists."""

    def __init__(self, cycles: tuple[tuple[str, ...], ...]) -> None:
        self.cycles = cycles
        listed = "; ".join(" <-> ".join(cycle) for cycle in cycles)
        super().__init__(f"circular foreign-key references: {listed}")


@dataclass(frozen=True)
class TableOrder:
    """Foreign-key creation order plus the circular references preventing a full one."""

    order: tuple[str, ...]
    cycles: tuple[tuple[str, ...], ...]
    blocked: tuple[str, ...]
    self_referencing: tuple[str, ...]
    undeclared: tuple[str, ...]

    @property
    def is_acyclic(self) -> bool:
        """True when every table could be ordered."""
        return not self.cycles

    @property
    def drop_order(self) -> tuple[str, ...]:
        """The reverse of ``order``: dependents are dropped before what they reference."""
        return self.order[::-1]

    def require_acyclic(self) -> tuple[str, ...]:
        """Return ``order``, raising ``CircularForeignKeyError`` if any cycle exists."""
        if self.cycles:
            raise CircularForeignKeyError(self.cycles)
        return self.order


@dataclass(frozen=True)
class _Token:
    kind: str  # "word" (unquoted), "ident" (double-quoted) or "punct"
    text: str


def sort_tables(ddl: str, *, default_schema: str | None = "public") -> TableOrder:
    """Return the foreign-key creation order of the tables in ``ddl``.

    Errors are those of :func:`foreign_key_graph`.
    """
    graph, declared = _parse(ddl, default_schema)
    order = sort_table_graph(graph)
    return TableOrder(
        order=order.order,
        cycles=order.cycles,
        blocked=order.blocked,
        self_referencing=order.self_referencing,
        undeclared=tuple(sorted(set(graph) - declared)),
    )


def sort_table_graph(graph: Mapping[str, Iterable[str]]) -> TableOrder:
    """Order an already-built table -> referenced tables mapping.

    Every table named as a key or as a reference is ordered; ``undeclared``
    is always empty because a mapping carries no ``CREATE TABLE`` statements.
    Raises ``TypeError`` if a table name is not a string or a reference list is
    a bare string, and ``ValueError`` if a table name is empty.
    """
    materialized: dict[str, tuple[str, ...]] = {}
    for table, references in graph.items():
        if isinstance(references, str):
            raise TypeError("references must be an iterable of table names, not a string")
        materialized[table] = tuple(references)
    plan = plan_migration(materialized)
    return TableOrder(
        order=plan.order,
        cycles=plan.cycles,
        blocked=plan.blocked,
        self_referencing=tuple(sorted(table for table, refs in materialized.items() if table in refs)),
        undeclared=(),
    )


def foreign_key_graph(ddl: str, *, default_schema: str | None = "public") -> dict[str, tuple[str, ...]]:
    """Return every table in ``ddl`` mapped to the sorted tables it references.

    Raises ``TypeError`` if ``ddl`` or ``default_schema`` has the wrong type and
    ``ValueError`` for an empty ``default_schema``, an unterminated string,
    quoted identifier or block comment, or a statement missing a table name.
    """
    graph, _ = _parse(ddl, default_schema)
    return graph


def _parse(ddl: str, default_schema: str | None) -> tuple[dict[str, tuple[str, ...]], set[str]]:
    if not isinstance(ddl, str):
        raise TypeError("ddl must be a string")
    if default_schema is not None:
        if not isinstance(default_schema, str):
            raise TypeError("default_schema must be a string or None")
        if not default_schema:
            raise ValueError("default_schema must be non-empty")

    edges: dict[str, set[str]] = {}
    declared: set[str] = set()
    for statement in _statements(_tokenize(ddl)):
        parsed = _table_statement(statement, default_schema)
        if parsed is None:
            continue
        table, rest, is_create = parsed
        references = {
            _qualified_name(rest, position + 1, default_schema)[0]
            for position, token in enumerate(rest)
            if _is_keyword(token, "REFERENCES")
        }
        if is_create:
            declared.add(table)
        elif not references:
            continue
        edges.setdefault(table, set()).update(references)
        for referenced in references:
            edges.setdefault(referenced, set())
    return {table: tuple(sorted(edges[table])) for table in sorted(edges)}, declared


def _table_statement(
    tokens: list[_Token], default_schema: str | None
) -> tuple[str, list[_Token], bool] | None:
    """Return (table, remaining tokens, is_create) for CREATE/ALTER TABLE, else None."""
    if not tokens:
        return None
    position = 1
    if _is_keyword(tokens[0], "CREATE"):
        while position < len(tokens) and tokens[position].kind == "word" and (
            tokens[position].text.upper() in _TABLE_PREFIXES
        ):
            position += 1
        if not _keywords_at(tokens, position, "TABLE"):
            return None
        position += 1
        if _keywords_at(tokens, position, "IF", "NOT", "EXISTS"):
            position += 3
        is_create = True
    elif _is_keyword(tokens[0], "ALTER") and _keywords_at(tokens, 1, "TABLE"):
        position = 2
        if _keywords_at(tokens, position, "IF", "EXISTS"):
            position += 2
        if _keywords_at(tokens, position, "ONLY"):
            position += 1
        is_create = False
    else:
        return None
    table, position = _qualified_name(tokens, position, default_schema)
    return table, tokens[position:], is_create


def _qualified_name(tokens: list[_Token], position: int, default_schema: str | None) -> tuple[str, int]:
    """Read ``name[.name[.name]]`` starting at ``position``; return it and the next position."""
    parts = [_identifier(tokens, position)]
    position += 1
    while position + 1 < len(tokens) and tokens[position] == _Token("punct", "."):
        parts.append(_identifier(tokens, position + 1))
        position += 2
    if len(parts) > 3:
        raise ValueError(f"table name has too many parts: {'.'.join(parts)}")
    if len(parts) >= 2 and parts[-2] == default_schema:
        parts = parts[-1:]
    return ".".join(_render(part) for part in parts), position


def _identifier(tokens: list[_Token], position: int) -> str:
    if position >= len(tokens) or tokens[position].kind == "punct":
        raise ValueError("expected a table name")
    token = tokens[position]
    if token.kind == "ident":
        if not token.text:
            raise ValueError("quoted identifiers must be non-empty")
        return token.text
    return token.text.lower()


def _render(part: str) -> str:
    if _WORD.fullmatch(part) and part == part.lower():
        return part
    return '"' + part.replace('"', '""') + '"'


def _is_keyword(token: _Token, keyword: str) -> bool:
    return token.kind == "word" and token.text.upper() == keyword


def _keywords_at(tokens: list[_Token], position: int, *keywords: str) -> bool:
    if position + len(keywords) > len(tokens):
        return False
    return all(_is_keyword(tokens[position + offset], word) for offset, word in enumerate(keywords))


def _statements(tokens: Iterable[_Token]) -> Iterable[list[_Token]]:
    statement: list[_Token] = []
    for token in tokens:
        if token == _Token("punct", ";"):
            yield statement
            statement = []
        else:
            statement.append(token)
    yield statement


def _tokenize(ddl: str) -> list[_Token]:
    """Split DDL into words, quoted identifiers and punctuation, dropping literals and comments."""
    tokens: list[_Token] = []
    position = 0
    length = len(ddl)
    while position < length:
        char = ddl[position]
        if char.isspace():
            position += 1
        elif ddl.startswith("--", position):
            newline = ddl.find("\n", position)
            position = length if newline == -1 else newline + 1
        elif ddl.startswith("/*", position):
            position = _skip_block_comment(ddl, position)
        elif char in "eE" and ddl.startswith("'", position + 1):
            position = _skip_string(ddl, position + 1, backslash_escapes=True)
        elif char == "'":
            position = _skip_string(ddl, position, backslash_escapes=False)
        elif char == '"':
            text, position = _read_quoted_identifier(ddl, position)
            tokens.append(_Token("ident", text))
        elif char == "$" and (tag := _DOLLAR_TAG.match(ddl, position)):
            end = ddl.find(tag.group(), tag.end())
            if end == -1:
                raise ValueError("unterminated dollar-quoted string")
            position = end + len(tag.group())
        elif word := _WORD.match(ddl, position):
            tokens.append(_Token("word", word.group()))
            position = word.end()
        else:
            tokens.append(_Token("punct", char))
            position += 1
    return tokens


def _skip_block_comment(ddl: str, position: int) -> int:
    depth = 0
    while position < len(ddl):
        if ddl.startswith("/*", position):
            depth += 1
            position += 2
        elif ddl.startswith("*/", position):
            depth -= 1
            position += 2
            if depth == 0:
                return position
        else:
            position += 1
    raise ValueError("unterminated block comment")


def _skip_string(ddl: str, position: int, *, backslash_escapes: bool) -> int:
    position += 1
    while position < len(ddl):
        char = ddl[position]
        if backslash_escapes and char == "\\":
            position += 2
        elif char == "'":
            if not ddl.startswith("''", position):
                return position + 1
            position += 2
        else:
            position += 1
    raise ValueError("unterminated string literal")


def _read_quoted_identifier(ddl: str, position: int) -> tuple[str, int]:
    parts: list[str] = []
    position += 1
    while position < len(ddl):
        end = ddl.find('"', position)
        if end == -1:
            break
        parts.append(ddl[position:end])
        if not ddl.startswith('""', end):
            return '"'.join(parts), end + 1
        position = end + 2
    raise ValueError("unterminated quoted identifier")
