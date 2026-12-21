"""Audit SQL text for percent signs that psycopg would misread as placeholders.

When a query is executed with parameters, psycopg scans the *whole* query
string for ``%`` sequences without understanding SQL: a ``%`` inside a string
literal, a quoted identifier, a comment or a dollar-quoted block is still
treated as the start of a placeholder. Literal percent signs must therefore be
written as ``%%`` everywhere in a parameterized query.

:func:`audit_percent_escapes` splits the query into regions (SQL code,
``'single-quoted'`` and ``E'escape'`` strings, ``"quoted identifiers"``,
``--`` line comments, nested ``/* block */`` comments and ``$tag$`` blocks)
and reports each problem with one rule:

- ``unescaped_percent`` (error): a lone ``%`` inside a quote, comment or
  dollar-quoted block; it must be written as ``%%``;
- ``placeholder_in_literal`` (error): a ``%s``, ``%b``, ``%t`` or
  ``%(name)s`` placeholder inside a quote, comment or dollar-quoted block,
  where psycopg would splice a quoted value into the literal text;
- ``invalid_placeholder`` (error): a ``%`` in SQL code that is neither a
  placeholder nor ``%%`` (for example the modulo operator written as ``%``);
- ``unterminated_region`` (error): a quote, block comment or dollar-quoted
  block that is never closed;
- ``needless_escape`` (warning): a ``%%`` in a query executed *without*
  parameters, which psycopg sends unchanged so both signs reach the server.

Only the Python standard library is used and findings are sorted by offset
and rule, so results are fully deterministic.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass

__all__ = [
    "CONTEXTS",
    "RULES",
    "SEVERITIES",
    "PercentEscapeFinding",
    "audit_percent_escapes",
]

ERROR = "error"
WARNING = "warning"

# Severities from most to least severe.
SEVERITIES = (ERROR, WARNING)

# Rule identifiers in the order findings at the same offset are reported.
RULES = (
    "unterminated_region",
    "unescaped_percent",
    "placeholder_in_literal",
    "invalid_placeholder",
    "needless_escape",
)

# Region kinds a percent sign can be found in; every kind but ``code`` is literal text.
CODE = "code"
SINGLE_QUOTE = "single_quote"
DOUBLE_QUOTE = "double_quote"
LINE_COMMENT = "line_comment"
BLOCK_COMMENT = "block_comment"
DOLLAR_QUOTE = "dollar_quote"
CONTEXTS = (CODE, SINGLE_QUOTE, DOUBLE_QUOTE, LINE_COMMENT, BLOCK_COMMENT, DOLLAR_QUOTE)

_RULE_ORDER = {rule: index for index, rule in enumerate(RULES)}

_DOLLAR_TAG = re.compile(r"\$(?:[A-Za-z_][A-Za-z0-9_]*)?\$")
_PLACEHOLDER = re.compile(r"%(?:\([^()%]*\))?[sbt]")
_IDENT_CHAR = re.compile(r"[A-Za-z0-9_$]")


@dataclass(frozen=True)
class PercentEscapeFinding:
    """One percent-escaping problem.

    ``offset`` is the 0-based character index of the problem in the query;
    ``line`` and ``column`` are its 1-based position. ``context`` is the
    region kind (one of :data:`CONTEXTS`) the problem was found in and
    ``snippet`` is the offending text.
    """

    offset: int
    line: int
    column: int
    rule: str
    severity: str
    context: str
    snippet: str
    message: str

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class _Region:
    kind: str
    start: int
    end: int
    terminated: bool


def _is_ident_char(sql: str, index: int) -> bool:
    return index >= 0 and _IDENT_CHAR.match(sql[index]) is not None


def _scan_quoted(sql: str, start: int, quote: str, backslash_escapes: bool) -> tuple[int, bool]:
    """Return the end offset of the quoted region opened at ``start``."""
    index = start + 1
    while index < len(sql):
        char = sql[index]
        if backslash_escapes and char == "\\":
            index += 2
            continue
        if char == quote:
            if sql.startswith(quote, index + 1):
                index += 2
                continue
            return index + 1, True
        index += 1
    return len(sql), False


def _scan_block_comment(sql: str, start: int) -> tuple[int, bool]:
    """Return the end offset of the (possibly nested) block comment at ``start``."""
    depth = 1
    index = start + 2
    while index < len(sql):
        if sql.startswith("/*", index):
            depth += 1
            index += 2
        elif sql.startswith("*/", index):
            depth -= 1
            index += 2
            if depth == 0:
                return index, True
        else:
            index += 1
    return len(sql), False


def _split_regions(sql: str) -> list[_Region]:
    """Split ``sql`` into contiguous regions covering the whole string."""
    regions: list[_Region] = []
    code_start = 0
    index = 0
    while index < len(sql):
        char = sql[index]
        kind: str | None = None
        if char == "'":
            escape_prefix = (
                index >= 1 and sql[index - 1] in "eE" and not _is_ident_char(sql, index - 2)
            )
            kind = SINGLE_QUOTE
            end, terminated = _scan_quoted(sql, index, "'", escape_prefix)
        elif char == '"':
            kind = DOUBLE_QUOTE
            end, terminated = _scan_quoted(sql, index, '"', False)
        elif sql.startswith("--", index):
            kind = LINE_COMMENT
            newline = sql.find("\n", index)
            end, terminated = (len(sql) if newline == -1 else newline), True
        elif sql.startswith("/*", index):
            kind = BLOCK_COMMENT
            end, terminated = _scan_block_comment(sql, index)
        elif char == "$" and not _is_ident_char(sql, index - 1):
            tag = _DOLLAR_TAG.match(sql, index)
            if tag is not None:
                kind = DOLLAR_QUOTE
                close = sql.find(tag.group(), tag.end())
                if close == -1:
                    end, terminated = len(sql), False
                else:
                    end, terminated = close + len(tag.group()), True
        if kind is None:
            index += 1
            continue
        if code_start < index:
            regions.append(_Region(CODE, code_start, index, True))
        regions.append(_Region(kind, index, end, terminated))
        code_start = index = end
    if code_start < len(sql):
        regions.append(_Region(CODE, code_start, len(sql), True))
    return regions


def _position(sql: str, offset: int) -> tuple[int, int]:
    line = sql.count("\n", 0, offset) + 1
    column = offset - (sql.rfind("\n", 0, offset) + 1) + 1
    return line, column


def _finding(
    sql: str, offset: int, length: int, rule: str, severity: str, context: str, message: str
) -> PercentEscapeFinding:
    line, column = _position(sql, offset)
    return PercentEscapeFinding(
        offset=offset,
        line=line,
        column=column,
        rule=rule,
        severity=severity,
        context=context,
        snippet=sql[offset : offset + length],
        message=message,
    )


def _region_findings(sql: str, region: _Region, parameterized: bool) -> list[PercentEscapeFinding]:
    findings: list[PercentEscapeFinding] = []
    literal = region.kind != CODE
    if not region.terminated:
        findings.append(
            _finding(
                sql, region.start, 1, "unterminated_region", ERROR, region.kind,
                f"{region.kind.replace('_', ' ')} opened here is never closed",
            )
        )
    index = sql.find("%", region.start, region.end)
    while index != -1:
        if sql.startswith("%%", index) and index + 1 < region.end:
            if not parameterized:
                findings.append(
                    _finding(
                        sql, index, 2, "needless_escape", WARNING, region.kind,
                        "'%%' in a query run without parameters is sent unchanged; write '%'",
                    )
                )
            length = 2
        elif not parameterized:
            length = 1
        else:
            placeholder = _PLACEHOLDER.match(sql, index, region.end)
            if placeholder is not None:
                length = len(placeholder.group())
                if literal:
                    findings.append(
                        _finding(
                            sql, index, length, "placeholder_in_literal", ERROR, region.kind,
                            f"placeholder {placeholder.group()!r} inside a {region.kind.replace('_', ' ')} "
                            "would be replaced by a quoted value; write '%%' for a literal percent sign",
                        )
                    )
            else:
                length = 1
                if literal:
                    findings.append(
                        _finding(
                            sql, index, 1, "unescaped_percent", ERROR, region.kind,
                            f"literal '%' inside a {region.kind.replace('_', ' ')} must be written as '%%'",
                        )
                    )
                else:
                    findings.append(
                        _finding(
                            sql, index, 1, "invalid_placeholder", ERROR, region.kind,
                            "'%' in SQL code is not a placeholder; write '%%' for a literal percent sign",
                        )
                    )
        index = sql.find("%", index + length, region.end)
    return findings


def audit_percent_escapes(sql: str, *, parameterized: bool = True) -> list[PercentEscapeFinding]:
    """Return the percent-escaping findings for one psycopg query.

    ``parameterized`` states whether the query is executed with parameters
    (the default); psycopg only interprets ``%`` sequences in that case.
    Raises :class:`TypeError` when ``sql`` is not a string or
    ``parameterized`` is not a bool.
    """
    if not isinstance(sql, str):
        raise TypeError(f"sql must be a str, got {type(sql).__name__}")
    if not isinstance(parameterized, bool):
        raise TypeError(f"parameterized must be a bool, got {type(parameterized).__name__}")
    findings: list[PercentEscapeFinding] = []
    for region in _split_regions(sql):
        findings.extend(_region_findings(sql, region, parameterized))
    return sorted(findings, key=lambda finding: (finding.offset, _RULE_ORDER[finding.rule]))
