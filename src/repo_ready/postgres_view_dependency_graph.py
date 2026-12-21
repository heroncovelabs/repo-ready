"""Order PostgreSQL ``CREATE VIEW`` statements so every view follows the views it reads.

``parse_view_definitions`` scans a SQL script (for example the schema dump of a
public repo or private repo) for ``CREATE [OR REPLACE] [TEMP] [RECURSIVE]
[MATERIALIZED] VIEW`` statements and records the relations each view reads in
its ``FROM`` / ``JOIN`` items and ``TABLE`` commands.  Comments, string
literals and dollar-quoted bodies are skipped, function calls such as
``generate_series(...)`` and ``EXTRACT(... FROM ...)`` are not relations, and
common table expression names are not treated as dependencies.

Names are normalized the way PostgreSQL resolves them: unquoted identifiers
are lower-cased, quoted identifiers keep their case, and unqualified names are
qualified with ``default_schema`` (``public`` unless given).

``build_view_dependency_graph`` turns the views into a ``ViewDependencyGraph``:

- ``dependencies``: each view mapped to the views defined in the script it reads;
- ``external``: relations read but not defined as views (tables, foreign views);
- ``order``: a topological creation order, dependencies first;
- ``cycles``: circular view references, each a strongly connected component
  (or a single non-recursive view reading itself);
- ``blocked``: views that cannot be created because they sit in a cycle or
  depend, directly or transitively, on one.

Ties are broken by view name and every tuple is sorted, so the result depends
only on the script's views, never on statement order.  ``creation_order``
returns the order directly and raises ``CircularViewError`` when it is
incomplete.
"""

from __future__ import annotations

import heapq
import re
from collections.abc import Iterator
from dataclasses import dataclass, field

_WORD = "word"
_NAME = "name"
_SYMBOL = "symbol"
_LITERAL = "literal"

_Token = tuple[str, str]

_OPEN: _Token = (_SYMBOL, "(")
_CLOSE: _Token = (_SYMBOL, ")")
_COMMA: _Token = (_SYMBOL, ",")
_DOT: _Token = (_SYMBOL, ".")
_SEMICOLON: _Token = (_SYMBOL, ";")

_TOKEN = re.compile(
    r"""
      (?P<space>\s+)
    | (?P<comment>--[^\n]*)
    | (?P<escape_string>[Ee]'(?:[^'\\]|\\.|'')*')
    | (?P<string>[BbXxNn]?'(?:[^']|'')*')
    | (?P<quoted>"(?:[^"]|"")*")
    | (?P<word>[^\W\d][\w$]*)
    | (?P<number>(?:\d+\.?\d*|\.\d+)(?:[Ee][+-]?\d+)?)
    | (?P<dollar>\$(?:[^\W\d]\w*)?\$)
    | (?P<param>\$\d+)
    | (?P<symbol>.)
    """,
    re.VERBOSE | re.DOTALL,
)

_VIEW_MODIFIERS = frozenset({"temp", "temporary", "recursive", "materialized"})
_QUERY_START = frozenset({"select", "with", "values", "table"})
_RELATION_PREFIXES = frozenset({"from", "join", "lateral", "only"})
_FROM_LIST_END = frozenset(
    {"where", "group", "having", "window", "order", "limit", "offset", "fetch",
     "union", "intersect", "except", "for", "with"}
)


@dataclass(frozen=True)
class ViewDefinition:
    """One ``CREATE VIEW`` statement and the relations its query reads."""

    name: str
    references: tuple[str, ...]
    materialized: bool = False
    recursive: bool = False


@dataclass(frozen=True)
class ViewDependencyGraph:
    """Topological view creation order plus the circular references preventing a full one."""

    views: tuple[ViewDefinition, ...]
    dependencies: dict[str, tuple[str, ...]] = field(hash=False)
    external: tuple[str, ...]
    order: tuple[str, ...]
    cycles: tuple[tuple[str, ...], ...]
    blocked: tuple[str, ...]

    @property
    def is_acyclic(self) -> bool:
        """True when every view could be ordered."""
        return not self.blocked


class CircularViewError(ValueError):
    """Raised by ``creation_order`` when views reference each other circularly."""

    def __init__(self, cycles: tuple[tuple[str, ...], ...], blocked: tuple[str, ...]) -> None:
        self.cycles = cycles
        self.blocked = blocked
        described = "; ".join(" <-> ".join(cycle) for cycle in cycles)
        super().__init__(f"circular view references: {described}")


def parse_view_definitions(sql: str, *, default_schema: str = "public") -> tuple[ViewDefinition, ...]:
    """Return the views created by ``sql`` in the order they are first defined.

    A later ``CREATE OR REPLACE`` replaces an earlier definition and a later
    ``IF NOT EXISTS`` keeps it.  Raises ``TypeError`` for non-string input and
    ``ValueError`` for unterminated literals or comments, unbalanced
    parentheses, a view without a name or query, or a view defined twice.
    """
    if not isinstance(sql, str):
        raise TypeError("sql must be a string")
    if not isinstance(default_schema, str):
        raise TypeError("default_schema must be a string")
    if not default_schema:
        raise ValueError("default_schema must be non-empty")

    views: dict[str, ViewDefinition] = {}
    for statement in _statements(_tokenize(sql)):
        parsed = _parse_create_view(statement, default_schema)
        if parsed is None:
            continue
        view, replace, if_not_exists = parsed
        if view.name in views and not replace:
            if if_not_exists:
                continue
            raise ValueError(f"view {view.name} is defined more than once")
        views[view.name] = view
    return tuple(views.values())


def build_view_dependency_graph(sql: str, *, default_schema: str = "public") -> ViewDependencyGraph:
    """Return the dependency graph of the views created by ``sql``.

    Errors are those of :func:`parse_view_definitions`.
    """
    views = parse_view_definitions(sql, default_schema=default_schema)
    names = {view.name for view in views}
    graph = {
        view.name: {
            ref for ref in view.references
            if ref in names and not (view.recursive and ref == view.name)
        }
        for view in views
    }
    dependents: dict[str, set[str]] = {name: set() for name in graph}
    for name, deps in graph.items():
        for dep in deps:
            dependents[dep].add(name)

    pending = {name: len(deps) for name, deps in graph.items()}
    ready = [name for name, count in pending.items() if count == 0]
    heapq.heapify(ready)
    order: list[str] = []
    while ready:
        name = heapq.heappop(ready)
        order.append(name)
        for dependent in dependents[name]:
            pending[dependent] -= 1
            if pending[dependent] == 0:
                heapq.heappush(ready, dependent)

    return ViewDependencyGraph(
        views=views,
        dependencies={name: tuple(sorted(graph[name])) for name in sorted(graph)},
        external=tuple(sorted({ref for view in views for ref in view.references} - names)),
        order=tuple(order),
        cycles=_find_cycles(graph),
        blocked=tuple(sorted(names - set(order))),
    )


def creation_order(sql: str, *, default_schema: str = "public") -> tuple[str, ...]:
    """Return the order in which to create the views of ``sql``.

    Raises ``CircularViewError`` if any view is blocked by a circular reference,
    otherwise the errors of :func:`parse_view_definitions`.
    """
    graph = build_view_dependency_graph(sql, default_schema=default_schema)
    if not graph.is_acyclic:
        raise CircularViewError(graph.cycles, graph.blocked)
    return graph.order


def _tokenize(sql: str) -> list[_Token]:
    tokens: list[_Token] = []
    pos = 0
    while pos < len(sql):
        if sql.startswith("/*", pos):
            pos = _skip_block_comment(sql, pos)
            continue
        match = _TOKEN.match(sql, pos)
        assert match is not None  # the symbol alternative matches any character
        kind, text = match.lastgroup, match.group()
        pos = match.end()
        if kind == "dollar":
            end = sql.find(text, pos)
            if end < 0:
                raise ValueError(f"unterminated dollar-quoted string {text}")
            pos = end + len(text)
            tokens.append((_LITERAL, ""))
        elif kind == "word":
            tokens.append((_WORD, text.lower()))
        elif kind == "quoted":
            if text == '""':
                raise ValueError("zero-length quoted identifier")
            tokens.append((_NAME, text[1:-1].replace('""', '"')))
        elif kind == "symbol":
            if text in "'\"":
                raise ValueError("unterminated quoted string or identifier")
            tokens.append((_SYMBOL, text))
        elif kind not in ("space", "comment"):
            tokens.append((_LITERAL, ""))
    return tokens


def _skip_block_comment(sql: str, pos: int) -> int:
    """Return the position after the (possibly nested) block comment starting at ``pos``."""
    depth = 0
    while pos < len(sql):
        if sql.startswith("/*", pos):
            depth += 1
            pos += 2
        elif sql.startswith("*/", pos):
            depth -= 1
            pos += 2
            if depth == 0:
                return pos
        else:
            pos += 1
    raise ValueError("unterminated block comment")


def _statements(tokens: list[_Token]) -> Iterator[list[_Token]]:
    statement: list[_Token] = []
    depth = 0
    for token in tokens:
        if token == _SEMICOLON and depth == 0:
            if statement:
                yield statement
            statement = []
            continue
        if token == _OPEN:
            depth += 1
        elif token == _CLOSE:
            depth -= 1
            if depth < 0:
                raise ValueError("unbalanced parentheses: unexpected ')'")
        statement.append(token)
    if depth:
        raise ValueError("unbalanced parentheses: missing ')'")
    if statement:
        yield statement


def _parse_create_view(
    tokens: list[_Token], default_schema: str
) -> tuple[ViewDefinition, bool, bool] | None:
    """Parse a ``CREATE ... VIEW`` statement into (view, or_replace, if_not_exists)."""
    if not _is_word(tokens, 0, "create"):
        return None
    pos = 1
    replace = _is_word(tokens, pos, "or") and _is_word(tokens, pos + 1, "replace")
    if replace:
        pos += 2
    modifiers: set[str] = set()
    while _is_word(tokens, pos, *_VIEW_MODIFIERS):
        modifiers.add(tokens[pos][1])
        pos += 1
    if not _is_word(tokens, pos, "view"):
        return None
    pos += 1
    if_not_exists = (
        _is_word(tokens, pos, "if") and _is_word(tokens, pos + 1, "not") and _is_word(tokens, pos + 2, "exists")
    )
    if if_not_exists:
        pos += 3
    parts, pos = _read_name(tokens, pos)
    if not parts or (parts == ("as",) and tokens[pos - 1][0] == _WORD):  # unquoted AS is reserved
        raise ValueError("CREATE VIEW statement without a view name")
    name = _qualify(parts, default_schema)

    depth = 0
    while pos < len(tokens) and not (depth == 0 and _is_word(tokens, pos, "as")):
        depth += (tokens[pos] == _OPEN) - (tokens[pos] == _CLOSE)
        pos += 1
    body = tokens[pos + 1:]
    if not body:
        raise ValueError(f"view {name} has no AS query")

    ctes = _cte_names(body)
    references = {
        _qualify(ref, default_schema)
        for ref in _relation_references(body)
        if not (len(ref) == 1 and ref[0] in ctes)
    }
    view = ViewDefinition(
        name=name,
        references=tuple(sorted(references)),
        materialized="materialized" in modifiers,
        recursive="recursive" in modifiers,
    )
    return view, replace, if_not_exists


def _relation_references(body: list[_Token]) -> Iterator[tuple[str, ...]]:
    """Yield the name parts of every relation read by FROM/JOIN items or TABLE commands."""
    query_groups = [True]  # per parenthesis depth: does the group hold a query or FROM item?
    from_lists = [False]  # per parenthesis depth: is a FROM list open, so commas start items?
    for pos, token in enumerate(body):
        if token == _OPEN:
            in_from = query_groups[-1] and (
                _is_word(body, pos - 1, *_RELATION_PREFIXES) or (from_lists[-1] and body[pos - 1] == _COMMA)
            )
            starts_query = _is_word(body, pos + 1, *_QUERY_START)
            query_groups.append(in_from or starts_query)
            from_lists.append(in_from and not starts_query)
            if in_from and not starts_query:
                yield from _relation_at(body, pos + 1)
        elif token == _CLOSE:
            query_groups.pop()
            from_lists.pop()
        elif not query_groups[-1]:
            continue
        elif _is_word(body, pos, "from", "join") and not _is_word(body, pos - 1, "distinct"):
            from_lists[-1] = True
            yield from _relation_at(body, pos + 1)
        elif _is_word(body, pos, "table"):
            yield from _relation_at(body, pos + 1)
        elif token == _COMMA and from_lists[-1]:
            yield from _relation_at(body, pos + 1)
        elif _is_word(body, pos, *_FROM_LIST_END):
            from_lists[-1] = False


def _relation_at(body: list[_Token], pos: int) -> Iterator[tuple[str, ...]]:
    """Yield the relation named at ``pos`` unless it is a subquery or function call."""
    while _is_word(body, pos, "only", "lateral"):
        pos += 1
    if _is_word(body, pos, *_QUERY_START):
        return
    parts, end = _read_name(body, pos)
    if parts and not (end < len(body) and body[end] == _OPEN):
        yield parts


def _cte_names(body: list[_Token]) -> set[str]:
    """Return the names bound by ``WITH name [(columns)] AS [NOT] [MATERIALIZED] (...)``."""
    names: set[str] = set()
    for pos, token in enumerate(body):
        if not (_is_word(body, pos, "with", "recursive") or token == _COMMA):
            continue
        if not _is_identifier(body, pos + 1):
            continue
        after = _skip_group(body, pos + 2)
        if not _is_word(body, after, "as"):
            continue
        after += 1
        if _is_word(body, after, "not"):
            after += 1
        if _is_word(body, after, "materialized"):
            after += 1
        if after < len(body) and body[after] == _OPEN:
            names.add(body[pos + 1][1])
    return names


def _skip_group(tokens: list[_Token], pos: int) -> int:
    """Return the position after the parenthesized group at ``pos``, or ``pos`` if there is none."""
    if pos >= len(tokens) or tokens[pos] != _OPEN:
        return pos
    depth = 0
    for index in range(pos, len(tokens)):
        depth += (tokens[index] == _OPEN) - (tokens[index] == _CLOSE)
        if depth == 0:
            return index + 1
    return len(tokens)


def _read_name(tokens: list[_Token], pos: int) -> tuple[tuple[str, ...], int]:
    """Read a dotted name at ``pos``; return its parts (empty if absent) and the next position."""
    if not _is_identifier(tokens, pos):
        return (), pos
    parts = [tokens[pos][1]]
    pos += 1
    while pos + 1 < len(tokens) and tokens[pos] == _DOT and _is_identifier(tokens, pos + 1):
        parts.append(tokens[pos + 1][1])
        pos += 2
    return tuple(parts), pos


def _qualify(parts: tuple[str, ...], default_schema: str) -> str:
    """Return ``schema.name``, dropping a database prefix and defaulting the schema."""
    if len(parts) == 1:
        return f"{default_schema}.{parts[0]}"
    return ".".join(parts[-2:])


def _is_identifier(tokens: list[_Token], pos: int) -> bool:
    return 0 <= pos < len(tokens) and tokens[pos][0] in (_WORD, _NAME)


def _is_word(tokens: list[_Token], pos: int, *words: str) -> bool:
    return 0 <= pos < len(tokens) and tokens[pos][0] == _WORD and tokens[pos][1] in words


def _find_cycles(graph: dict[str, set[str]]) -> tuple[tuple[str, ...], ...]:
    """Return strongly connected components that form cycles, including self-references (iterative Tarjan)."""
    index: dict[str, int] = {}
    lowlink: dict[str, int] = {}
    stack: list[str] = []
    on_stack: set[str] = set()
    cycles: list[tuple[str, ...]] = []

    for start in sorted(graph):
        if start in index:
            continue
        index[start] = lowlink[start] = len(index)
        stack.append(start)
        on_stack.add(start)
        work = [(start, iter(sorted(graph[start])))]
        while work:
            node, children = work[-1]
            child = next(children, None)
            if child is not None:
                if child not in index:
                    index[child] = lowlink[child] = len(index)
                    stack.append(child)
                    on_stack.add(child)
                    work.append((child, iter(sorted(graph[child]))))
                elif child in on_stack:
                    lowlink[node] = min(lowlink[node], index[child])
                continue
            work.pop()
            if work:
                parent = work[-1][0]
                lowlink[parent] = min(lowlink[parent], lowlink[node])
            if lowlink[node] == index[node]:
                component: list[str] = []
                while True:
                    member = stack.pop()
                    on_stack.discard(member)
                    component.append(member)
                    if member == node:
                        break
                if len(component) > 1 or node in graph[node]:
                    cycles.append(tuple(sorted(component)))
    return tuple(sorted(cycles))
