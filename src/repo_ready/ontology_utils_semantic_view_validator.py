"""Validate declarative, read-only SQL view definitions for a semantic layer.

A :class:`ViewDefinition` pairs a view name with the ``SELECT`` statement that
defines it.  :func:`validate_view` checks one definition against a set of
allowed base tables and a set of banned keywords; :func:`validate_views`
checks a batch and also reports duplicate view names.  The same rules apply
whether the views live in a public repo or a private repo.

Each definition is tokenized (comments removed; string literals and quoted
identifiers kept as single tokens so their contents never trigger rules) and
reported with these issue codes:

- ``empty_sql``: the definition holds no SQL besides whitespace or comments;
- ``unterminated_literal``: a string, quoted identifier or block comment is
  never closed;
- ``unbalanced_parentheses``: a ``(`` or ``)`` has no partner;
- ``not_select``: the statement does not start with ``SELECT`` or ``WITH``;
- ``multiple_statements``: SQL follows a ``;`` (one trailing ``;`` is fine);
- ``banned_keyword``: an unquoted banned keyword (``CREATE``, ``DROP``,
  ``INSERT``, ``INTO`` ...) appears anywhere in the statement;
- ``unknown_table``: a ``FROM`` / ``JOIN`` source is neither an allowed base
  table nor a common table expression defined by the statement's ``WITH``;
- ``table_function``: a ``FROM`` / ``JOIN`` source is a function call, which
  cannot be proven to read only allowed tables;
- ``duplicate_view``: the same view name is defined more than once.

Table and view names compare case-insensitively and qualified names must
match exactly (``sales.orders`` does not allow ``orders``).  Only the Python
standard library is used and results are fully deterministic.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "DEFAULT_BANNED_KEYWORDS",
    "ISSUE_CODES",
    "ViewDefinition",
    "ViewIssue",
    "ViewValidationError",
    "ViewValidationReport",
    "validate_view",
    "validate_views",
]

ISSUE_CODES = (
    "empty_sql",
    "unterminated_literal",
    "unbalanced_parentheses",
    "not_select",
    "multiple_statements",
    "banned_keyword",
    "unknown_table",
    "table_function",
    "duplicate_view",
)

DEFAULT_BANNED_KEYWORDS = frozenset(
    {
        "ALTER",
        "ATTACH",
        "CALL",
        "COPY",
        "CREATE",
        "DELETE",
        "DETACH",
        "DROP",
        "EXEC",
        "EXECUTE",
        "GRANT",
        "INSERT",
        "INTO",
        "MERGE",
        "PRAGMA",
        "RENAME",
        "REVOKE",
        "TRUNCATE",
        "UPDATE",
        "VACUUM",
    }
)

# Words that end a FROM source instead of naming its alias.
_CLAUSE_WORDS = frozenset(
    {
        "CROSS", "EXCEPT", "FETCH", "FOR", "FULL", "GROUP", "HAVING", "INNER",
        "INTERSECT", "JOIN", "LEFT", "LIMIT", "NATURAL", "OFFSET", "ON", "ORDER",
        "OUTER", "QUALIFY", "RIGHT", "UNION", "USING", "WHERE", "WINDOW",
    }
)
_SOURCE_PREFIXES = frozenset({"LATERAL", "ONLY"})
_CODE_ORDER = {code: index for index, code in enumerate(ISSUE_CODES)}

_WORD = "word"
_QUOTED = "quoted"
_STRING = "string"
_NUMBER = "number"
_SYMBOL = "symbol"
_QUOTE_CLOSERS = {'"': '"', "`": "`"}


class ViewValidationError(ValueError):
    """Raised for malformed inputs such as non-string names or table lists."""


class _UnterminatedError(Exception):
    """Internal signal that a literal or comment never closes."""


@dataclass(frozen=True)
class ViewDefinition:
    """A named, read-only view and the SQL statement that defines it."""

    name: str
    sql: str

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ViewValidationError("view name must be a non-empty string")
        if not isinstance(self.sql, str):
            raise ViewValidationError(f"view {self.name!r}: sql must be a string")
        object.__setattr__(self, "name", self.name.strip())


@dataclass(frozen=True, order=True)
class ViewIssue:
    """One problem found in a view definition."""

    view: str
    code: str
    detail: str

    def describe(self) -> str:
        return f"{self.view}: {self.code}: {self.detail}"


@dataclass(frozen=True)
class ViewValidationReport:
    """Outcome of validating a batch of view definitions."""

    views_checked: int
    issues: tuple[ViewIssue, ...]

    @property
    def ok(self) -> bool:
        return not self.issues

    def to_dict(self) -> dict[str, object]:
        return {
            "views_checked": self.views_checked,
            "ok": self.ok,
            "issues": [
                {"view": issue.view, "code": issue.code, "detail": issue.detail}
                for issue in self.issues
            ],
        }


@dataclass(frozen=True)
class _Token:
    kind: str
    value: str

    @property
    def upper(self) -> str:
        return self.value.upper()

    def is_word(self, *words: str) -> bool:
        return self.kind == _WORD and self.upper in words

    def is_symbol(self, symbol: str) -> bool:
        return self.kind == _SYMBOL and self.value == symbol

    @property
    def is_identifier(self) -> bool:
        return self.kind in (_WORD, _QUOTED)


def validate_view(
    view: ViewDefinition,
    allowed_tables: Iterable[str],
    banned_keywords: Iterable[str] = DEFAULT_BANNED_KEYWORDS,
) -> tuple[ViewIssue, ...]:
    """Return the sorted issues found in ``view`` (empty when it is valid)."""
    if not isinstance(view, ViewDefinition):
        raise ViewValidationError("view must be a ViewDefinition")
    allowed = _normalize_names(allowed_tables, "allowed_tables")
    banned = frozenset(name.upper() for name in _normalize_names(banned_keywords, "banned_keywords"))
    return tuple(sorted(set(_check(view, allowed, banned)), key=_issue_key))


def validate_views(
    views: Iterable[ViewDefinition],
    allowed_tables: Iterable[str],
    banned_keywords: Iterable[str] = DEFAULT_BANNED_KEYWORDS,
) -> ViewValidationReport:
    """Validate every view and report duplicate view names."""
    if isinstance(views, (str, ViewDefinition)):
        raise ViewValidationError("views must be an iterable of ViewDefinition")
    batch = tuple(views)
    allowed = tuple(_normalize_names(allowed_tables, "allowed_tables"))
    banned = tuple(_normalize_names(banned_keywords, "banned_keywords"))
    issues: list[ViewIssue] = []
    seen: dict[str, str] = {}
    for view in batch:
        issues.extend(validate_view(view, allowed, banned))
        key = view.name.lower()
        if key in seen:
            issues.append(ViewIssue(view.name, "duplicate_view", f"also defined as {seen[key]!r}"))
        else:
            seen[key] = view.name
    return ViewValidationReport(len(batch), tuple(sorted(issues, key=_issue_key)))


def _issue_key(issue: ViewIssue) -> tuple[str, int, str]:
    return (issue.view.lower(), _CODE_ORDER[issue.code], issue.detail)


def _normalize_names(names: Iterable[str], label: str) -> frozenset[str]:
    if isinstance(names, str):
        raise ViewValidationError(f"{label} must be an iterable of strings, not a string")
    try:
        items = tuple(names)
    except TypeError:
        raise ViewValidationError(f"{label} must be an iterable of strings") from None
    normalized = set()
    for item in items:
        if not isinstance(item, str) or not item.strip():
            raise ViewValidationError(f"{label} entries must be non-empty strings")
        normalized.add(".".join(part.strip() for part in item.strip().lower().split(".")))
    return frozenset(normalized)


def _check(view: ViewDefinition, allowed: frozenset[str], banned: frozenset[str]) -> list[ViewIssue]:
    def issue(code: str, detail: str) -> ViewIssue:
        return ViewIssue(view.name, code, detail)

    try:
        tokens = _tokenize(view.sql)
    except _UnterminatedError as exc:
        return [issue("unterminated_literal", str(exc))]
    if not tokens:
        return [issue("empty_sql", "definition contains no SQL")]
    partners = _match_parentheses(tokens)
    if partners is None:
        return [issue("unbalanced_parentheses", "parentheses do not balance")]

    issues: list[ViewIssue] = []
    if not tokens[0].is_word("SELECT", "WITH"):
        issues.append(issue("not_select", f"statement starts with {tokens[0].value!r}"))
    for index, token in enumerate(tokens):
        if token.is_symbol(";") and index + 1 < len(tokens):
            issues.append(issue("multiple_statements", "SQL follows a ';'"))
            break
    for index, token in enumerate(tokens):
        after_dot = index > 0 and tokens[index - 1].is_symbol(".")
        if token.kind == _WORD and token.upper in banned and not after_dot:
            issues.append(issue("banned_keyword", token.upper))

    cte_names = _cte_names(tokens, partners)
    for index in _source_clause_indexes(tokens):
        for name, is_function in _read_sources(tokens, partners, index + 1):
            if is_function:
                issues.append(issue("table_function", name))
            elif name not in allowed and name not in cte_names:
                issues.append(issue("unknown_table", name))
    return issues


def _tokenize(sql: str) -> list[_Token]:
    tokens: list[_Token] = []
    index, length = 0, len(sql)
    while index < length:
        char = sql[index]
        if char.isspace():
            index += 1
        elif sql.startswith("--", index):
            newline = sql.find("\n", index)
            index = length if newline == -1 else newline + 1
        elif sql.startswith("/*", index):
            end = sql.find("*/", index + 2)
            if end == -1:
                raise _UnterminatedError("block comment is never closed")
            index = end + 2
        elif char == "'":
            value, index = _read_quoted(sql, index, "'", "string literal")
            tokens.append(_Token(_STRING, value))
        elif char in _QUOTE_CLOSERS:
            value, index = _read_quoted(sql, index, _QUOTE_CLOSERS[char], "quoted identifier")
            tokens.append(_Token(_QUOTED, value))
        elif char.isalpha() or char == "_":
            end = index + 1
            while end < length and (sql[end].isalnum() or sql[end] in "_$"):
                end += 1
            tokens.append(_Token(_WORD, sql[index:end]))
            index = end
        elif char.isdigit():
            end = index + 1
            while end < length and (sql[end].isalnum() or sql[end] == "."):
                end += 1
            tokens.append(_Token(_NUMBER, sql[index:end]))
            index = end
        else:
            tokens.append(_Token(_SYMBOL, char))
            index += 1
    return tokens


def _read_quoted(sql: str, start: int, closer: str, label: str) -> tuple[str, int]:
    """Read a quoted token starting at ``start``; a doubled closer is an escape."""
    parts: list[str] = []
    index = start + 1
    while True:
        end = sql.find(closer, index)
        if end == -1:
            raise _UnterminatedError(f"{label} is never closed")
        parts.append(sql[index:end])
        if sql.startswith(closer * 2, end):
            parts.append(closer)
            index = end + 2
        else:
            return "".join(parts), end + 1


def _match_parentheses(tokens: list[_Token]) -> dict[int, int] | None:
    partners: dict[int, int] = {}
    stack: list[int] = []
    for index, token in enumerate(tokens):
        if token.is_symbol("("):
            stack.append(index)
        elif token.is_symbol(")"):
            if not stack:
                return None
            partners[stack.pop()] = index
    return None if stack else partners


def _source_clause_indexes(tokens: list[_Token]) -> list[int]:
    """Indexes of FROM / JOIN keywords that introduce row sources.

    A FROM only counts inside a query: at a parenthesis level where SELECT or
    WITH has appeared.  This skips ``EXTRACT(YEAR FROM ts)`` and similar
    function syntax, as well as ``IS [NOT] DISTINCT FROM``.
    """
    indexes: list[int] = []
    query_levels = [False]
    for index, token in enumerate(tokens):
        if token.is_symbol("("):
            query_levels.append(False)
        elif token.is_symbol(")"):
            query_levels.pop()
        elif token.is_word("SELECT", "WITH"):
            query_levels[-1] = True
        elif token.is_word("JOIN"):
            indexes.append(index)
        elif token.is_word("FROM") and query_levels[-1] and not _is_distinct_from(tokens, index):
            indexes.append(index)
    return indexes


def _is_distinct_from(tokens: list[_Token], index: int) -> bool:
    return (
        index >= 2
        and tokens[index - 1].is_word("DISTINCT")
        and tokens[index - 2].is_word("IS", "NOT")
    )


def _read_name(tokens: list[_Token], index: int) -> tuple[str, int]:
    """Read a dotted identifier at ``index``; return it lowercased and the next index."""
    parts = [tokens[index].value.lower()]
    index += 1
    while (
        index + 1 < len(tokens)
        and tokens[index].is_symbol(".")
        and tokens[index + 1].is_identifier
    ):
        parts.append(tokens[index + 1].value.lower())
        index += 2
    return ".".join(parts), index


def _read_sources(
    tokens: list[_Token], partners: dict[int, int], index: int
) -> list[tuple[str, bool]]:
    """Read a comma-separated source list; return ``(name, is_function)`` pairs.

    Parenthesized subqueries are skipped here because their own FROM clauses
    are visited separately.
    """
    sources: list[tuple[str, bool]] = []
    while index < len(tokens):
        while index < len(tokens) and tokens[index].is_word(*_SOURCE_PREFIXES):
            index += 1
        if index >= len(tokens):
            break
        token = tokens[index]
        if token.is_symbol("("):
            index = partners[index] + 1
        elif token.is_identifier:
            name, index = _read_name(tokens, index)
            if index < len(tokens) and tokens[index].is_symbol("("):
                sources.append((name, True))
                index = partners[index] + 1
            else:
                sources.append((name, False))
        else:
            break
        index = _skip_alias(tokens, partners, index)
        if index < len(tokens) and tokens[index].is_symbol(","):
            index += 1
        else:
            break
    return sources


def _skip_alias(tokens: list[_Token], partners: dict[int, int], index: int) -> int:
    if index < len(tokens) and tokens[index].is_word("AS"):
        index += 1
    if index < len(tokens) and tokens[index].is_identifier and tokens[index].upper not in _CLAUSE_WORDS:
        index += 1
        if index < len(tokens) and tokens[index].is_symbol("("):
            index = partners[index] + 1
    return index


def _cte_names(tokens: list[_Token], partners: dict[int, int]) -> frozenset[str]:
    """Names defined by every ``WITH`` clause in the statement."""
    names: set[str] = set()
    for start, token in enumerate(tokens):
        if not token.is_word("WITH"):
            continue
        index = start + 1
        if index < len(tokens) and tokens[index].is_word("RECURSIVE"):
            index += 1
        while index < len(tokens) and tokens[index].is_identifier:
            names.add(tokens[index].value.lower())
            index += 1
            if index < len(tokens) and tokens[index].is_symbol("("):
                index = partners[index] + 1
            if index < len(tokens) and tokens[index].is_word("AS"):
                index += 1
            while index < len(tokens) and tokens[index].is_word("NOT", "MATERIALIZED"):
                index += 1
            if index < len(tokens) and tokens[index].is_symbol("("):
                index = partners[index] + 1
            if index < len(tokens) and tokens[index].is_symbol(","):
                index += 1
            else:
                break
    return frozenset(names)
