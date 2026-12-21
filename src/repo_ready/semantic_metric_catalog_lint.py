"""Lint a semantic metric catalog before it is published from the private repo.

``lint_metric_catalog(metrics, allowed_owner_roles, forbidden_columns)``
inspects an injected catalog of metric definitions -- nothing is read from
disk or executed -- and returns :class:`MetricLintFinding` records for:

- ``duplicate-metric`` (error): a metric name defined more than once, one
  finding per repeated definition (names compare case-insensitively);
- ``missing-sql`` (error): a metric without a SQL definition, or with a blank
  one;
- ``non-canonical-sql`` (error): a SQL definition that is not exactly one
  ``SELECT`` (or ``WITH ... SELECT``) statement, or that contains an
  unterminated string literal, quoted identifier or block comment;
- ``missing-owner`` (error): a metric without an owner role, or with a blank
  one;
- ``owner-not-allowed`` (error): an owner role outside the allowlist;
- ``forbidden-column`` (error): the SQL references a private repo column that
  must never reach the public repo, one finding per distinct forbidden entry.

Catalog shape
-------------
``metrics`` is an iterable of mappings, one per metric:

- ``name`` (required): the metric name, a non-blank string;
- ``sql``: the canonical SQL definition, a string or ``None`` (default
  ``None``);
- ``owner_role``: the owning role, a string or ``None`` (default ``None``).

Forbidden columns
-----------------
Each forbidden entry is ``column`` or a dotted ``table.column`` path.  A SQL
column reference matches an entry when the trailing parts of the reference
equal the entry, compared case-insensitively with double quotes removed: the
entry ``ssn`` matches ``ssn``, ``u.ssn`` and ``"SSN"``, while ``users.ssn``
matches ``users.ssn`` and ``db.users.ssn`` but not ``accounts.ssn``.  Text
inside string literals and comments is ignored.

Findings are reported in catalog order and, within one metric, in the order
of the list above, so the result depends only on the input.

Errors
------
``TypeError`` for wrongly typed inputs (including bare strings where an
iterable of names is expected) and ``ValueError`` for a missing or blank name,
a blank allowlist entry, a blank or non-identifier forbidden entry, or an
unknown key.  Error messages name the kind of value at fault, never the value
itself.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

__all__ = [
    "MetricLintFinding",
    "lint_metric_catalog",
]

_METRIC_KEYS = frozenset({"name", "sql", "owner_role"})
_IDENTIFIER = r'(?:"[^"]+"|[A-Za-z_][A-Za-z0-9_$]*)'
_REFERENCE_RE = re.compile(rf"{_IDENTIFIER}(?:\s*\.\s*{_IDENTIFIER})*")
_PART_RE = re.compile(_IDENTIFIER)
_LEADING_KEYWORD_RE = re.compile(r"\s*\(*\s*([A-Za-z]+)")
_CANONICAL_KEYWORDS = frozenset({"select", "with"})


@dataclass(frozen=True)
class MetricLintFinding:
    """One lint problem found for a metric definition."""

    code: str
    severity: str
    metric: str
    message: str

    def to_dict(self) -> dict[str, str]:
        """Return a JSON-ready view of the finding."""
        return {
            "code": self.code,
            "severity": self.severity,
            "metric": self.metric,
            "message": self.message,
        }


@dataclass(frozen=True)
class _Metric:
    """A validated metric definition."""

    name: str
    sql: str | None
    owner_role: str | None


class _UnterminatedSqlError(ValueError):
    """Raised internally when SQL text has an unterminated token."""


def lint_metric_catalog(
    metrics: Iterable[Mapping[str, object]],
    allowed_owner_roles: Iterable[str],
    forbidden_columns: Iterable[str] = (),
) -> list[MetricLintFinding]:
    """Return the lint findings for the metric catalog ``metrics``.

    Raises ``TypeError`` for wrongly typed inputs and ``ValueError`` for
    missing or blank names, blank allowlist or forbidden entries, or unknown
    keys.
    """
    definitions = [_normalize_metric(entry) for entry in _iterable(metrics, "metrics")]
    allowed = frozenset(
        _check_name(role, "owner role")
        for role in _iterable(allowed_owner_roles, "allowed_owner_roles")
    )
    forbidden = _unique(
        _forbidden_path(column)
        for column in _iterable(forbidden_columns, "forbidden_columns")
    )

    findings: list[MetricLintFinding] = []
    seen: set[str] = set()
    for metric in definitions:
        key = metric.name.casefold()
        if key in seen:
            findings.append(
                _finding("duplicate-metric", metric, "metric name is already defined")
            )
        seen.add(key)
        findings.extend(_sql_findings(metric, forbidden))
        if metric.owner_role is None or not metric.owner_role.strip():
            findings.append(_finding("missing-owner", metric, "metric has no owner role"))
        elif metric.owner_role not in allowed:
            findings.append(
                _finding(
                    "owner-not-allowed",
                    metric,
                    f"owner role '{metric.owner_role}' is not in the allowlist",
                )
            )
    return findings


def _sql_findings(
    metric: _Metric, forbidden: tuple[tuple[str, ...], ...]
) -> list[MetricLintFinding]:
    """Return the SQL findings for ``metric``: definition, then column checks."""
    if metric.sql is None or not metric.sql.strip():
        return [_finding("missing-sql", metric, "metric has no SQL definition")]
    try:
        code = _strip_literals_and_comments(metric.sql)
    except _UnterminatedSqlError as error:
        return [_finding("non-canonical-sql", metric, str(error))]

    findings: list[MetricLintFinding] = []
    problem = _canonical_problem(code)
    if problem is not None:
        findings.append(_finding("non-canonical-sql", metric, problem))
    references = {_column_path(match.group(0)) for match in _REFERENCE_RE.finditer(code)}
    for column in forbidden:
        if any(reference[-len(column) :] == column for reference in references):
            findings.append(
                _finding(
                    "forbidden-column",
                    metric,
                    f"SQL references forbidden private repo column '{'.'.join(column)}'",
                )
            )
    return findings


def _canonical_problem(code: str) -> str | None:
    """Describe why stripped SQL ``code`` is not canonical, or return ``None``."""
    statements = [part for part in code.split(";") if part.strip()]
    if len(statements) > 1:
        return "SQL definition must be a single statement"
    leading = _LEADING_KEYWORD_RE.match(statements[0]) if statements else None
    if leading is None or leading.group(1).lower() not in _CANONICAL_KEYWORDS:
        return "SQL definition must be a SELECT query"
    return None


def _strip_literals_and_comments(sql: str) -> str:
    """Blank out string literals and comments, keeping quoted identifiers."""
    out: list[str] = []
    index = 0
    length = len(sql)
    while index < length:
        char = sql[index]
        if sql.startswith("--", index):
            end = sql.find("\n", index)
            index = length if end == -1 else end
            out.append(" ")
        elif sql.startswith("/*", index):
            end = sql.find("*/", index + 2)
            if end == -1:
                raise _UnterminatedSqlError("SQL definition has an unterminated comment")
            index = end + 2
            out.append(" ")
        elif char == "'":
            index = _closing_quote(sql, index, "'", "string literal") + 1
            out.append(" ")
        elif char == '"':
            end = _closing_quote(sql, index, '"', "quoted identifier")
            out.append(sql[index : end + 1])
            index = end + 1
        else:
            out.append(char)
            index += 1
    return "".join(out)


def _closing_quote(sql: str, start: int, quote: str, what: str) -> int:
    """Return the index of the quote closing the one at ``start``.

    A doubled quote inside the token is an escaped quote character.
    """
    index = start + 1
    while True:
        index = sql.find(quote, index)
        if index == -1:
            raise _UnterminatedSqlError(f"SQL definition has an unterminated {what}")
        if sql.startswith(quote * 2, index):
            index += 2
            continue
        return index


def _column_path(reference: str) -> tuple[str, ...]:
    """Split a dotted reference into lower-cased parts without quotes."""
    return tuple(part.strip('"').lower() for part in _PART_RE.findall(reference))


def _forbidden_path(column: object) -> tuple[str, ...]:
    """Validate a forbidden ``column`` or ``table.column`` entry and split it."""
    text = _check_name(column, "forbidden column").strip()
    if _REFERENCE_RE.fullmatch(text) is None:
        raise ValueError("forbidden column must be a dotted identifier")
    return _column_path(text)


def _unique(paths: Iterable[tuple[str, ...]]) -> tuple[tuple[str, ...], ...]:
    """Return ``paths`` without duplicates, in first-seen order."""
    return tuple(dict.fromkeys(paths))


def _finding(code: str, metric: _Metric, message: str) -> MetricLintFinding:
    return MetricLintFinding(code=code, severity="error", metric=metric.name, message=message)


def _normalize_metric(entry: object) -> _Metric:
    if not isinstance(entry, Mapping):
        raise TypeError("metric entry must be a mapping")
    if set(entry) - _METRIC_KEYS:
        raise ValueError("metric entry has unknown keys")
    if "name" not in entry:
        raise ValueError("metric entry must have a name")
    name = _check_name(entry["name"], "metric name")
    return _Metric(
        name=name,
        sql=_optional_string(entry.get("sql"), "sql"),
        owner_role=_optional_string(entry.get("owner_role"), "owner_role"),
    )


def _optional_string(value: object, what: str) -> str | None:
    if value is not None and not isinstance(value, str):
        raise TypeError(f"{what} must be a string or None, got {type(value).__name__}")
    return value


def _iterable(value: object, what: str) -> list[object]:
    """Return the entries of ``value``, rejecting bare strings."""
    if isinstance(value, (str, bytes, bytearray)):
        raise TypeError(f"{what} must be an iterable, not a string")
    if not isinstance(value, Iterable):
        raise TypeError(f"{what} must be an iterable")
    return list(value)


def _check_name(name: object, what: str) -> str:
    """Return ``name`` unless it is not a non-blank string."""
    if not isinstance(name, str):
        raise TypeError(f"{what} must be a string, got {type(name).__name__}")
    if not name.strip():
        raise ValueError(f"{what} must not be blank")
    return name
