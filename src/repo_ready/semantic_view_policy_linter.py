"""Lint SQL view definitions so restricted views never project forbidden columns.

Given SQL text and a caller-supplied list of forbidden column names, every
``CREATE [OR REPLACE] VIEW`` statement is checked. Rules:

- ``forbidden_column`` (error): a forbidden column is referenced in a select
  list, including inside expressions or behind an alias;
- ``forbidden_alias`` (error): an output column is named like a forbidden
  column, either by alias or by the view column list;
- ``wildcard_projection`` (error): ``*`` or ``alias.*`` projects columns that
  cannot be verified (only reported when ``allow_wildcards`` is false).

Used by the Graded checks of a private repo or public repo alike. Only the
Python standard library is used and results are fully deterministic.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Iterable

__all__ = ["RULES", "ViewPolicyFinding", "lint_view_policy", "findings_to_dicts"]

RULES = ("forbidden_column", "forbidden_alias", "wildcard_projection")

_CREATE_VIEW = re.compile(
    r"CREATE\s+(?:OR\s+REPLACE\s+)?(?:(?:TEMP|TEMPORARY|MATERIALIZED|RECURSIVE)\s+)*VIEW\s+"
    r"(?:IF\s+NOT\s+EXISTS\s+)?"
    r"(?P<name>(?:\"(?:[^\"]|\"\")+\"|[\w$]+)(?:\s*\.\s*(?:\"(?:[^\"]|\"\")+\"|[\w$]+))*)"
    r"\s*(?P<cols>\([^)]*\))?\s*AS\s+(?P<body>.*)",
    re.IGNORECASE | re.DOTALL,
)
_TOKEN = re.compile(r'"((?:[^"]|"")+)"|([A-Za-z_][\w$]*)|(\*)')
_SET_OP = re.compile(r"\b(?:UNION|INTERSECT|EXCEPT)(?:\s+ALL)?\b", re.IGNORECASE)
_KEYWORDS = frozenset(
    "as case when then else end and or not is null distinct all cast in like between "
    "true false on over partition by order asc desc filter within group interval".split()
)


@dataclass(frozen=True)
class ViewPolicyFinding:
    """One policy violation in a view definition."""

    rule: str
    view: str
    column: str
    message: str

    def to_dict(self) -> dict[str, str]:
        return asdict(self)


def findings_to_dicts(findings: Iterable[ViewPolicyFinding]) -> list[dict[str, str]]:
    """Convert findings to plain dictionaries."""
    return [f.to_dict() for f in findings]


def _clean(sql: str) -> str:
    """Remove comments and blank string literal contents, keeping length-agnostic text."""
    out: list[str] = []
    i, n = 0, len(sql)
    while i < n:
        ch = sql[i]
        if sql.startswith("--", i):
            while i < n and sql[i] != "\n":
                i += 1
        elif sql.startswith("/*", i):
            end = sql.find("*/", i + 2)
            i = n if end < 0 else end + 2
            out.append(" ")
        elif ch == "'":
            i += 1
            while i < n:
                if sql[i] == "'":
                    if i + 1 < n and sql[i + 1] == "'":
                        i += 2
                        continue
                    break
                i += 1
            i += 1
            out.append("''")
        elif ch == '"':
            end = i + 1
            while end < n:
                if sql[end] == '"':
                    if end + 1 < n and sql[end + 1] == '"':
                        end += 2
                        continue
                    break
                end += 1
            out.append(sql[i : end + 1])
            i = end + 1
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def _statements(sql: str) -> list[str]:
    parts: list[str] = []
    cur: list[str] = []
    quote = ""
    for ch in sql:
        if quote:
            if ch == quote:
                quote = ""
        elif ch in "'\"":
            quote = ch
        elif ch == ";":
            parts.append("".join(cur))
            cur = []
            continue
        cur.append(ch)
    parts.append("".join(cur))
    return [p.strip() for p in parts if p.strip()]


def _split_top(text: str, sep: str) -> list[str]:
    parts: list[str] = []
    depth = 0
    quote = False
    cur: list[str] = []
    for ch in text:
        if ch == '"':
            quote = not quote
        if not quote:
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
            elif ch == sep and depth == 0:
                parts.append("".join(cur))
                cur = []
                continue
        cur.append(ch)
    parts.append("".join(cur))
    return parts


def _top_level_matches(text: str, pattern: re.Pattern[str]) -> list[re.Match[str]]:
    found = []
    for m in pattern.finditer(text):
        prefix = text[: m.start()]
        if prefix.count("(") - prefix.count(")") == 0 and prefix.count('"') % 2 == 0:
            found.append(m)
    return found


def _select_lists(body: str) -> list[str]:
    """Return the select-list text of each top-level SELECT in ``body``."""
    select_re = re.compile(r"\bSELECT\b(?:\s+(?:DISTINCT|ALL)\b)?", re.IGNORECASE)
    stop_re = re.compile(r"\bFROM\b|\b(?:UNION|INTERSECT|EXCEPT)\b", re.IGNORECASE)
    lists: list[str] = []
    for sel in select_re.finditer(body):
        rest = body[sel.end() :]
        end = len(rest)
        depth = 0
        for pos, ch in enumerate(rest):
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth < 0:
                    end = pos
                    break
            elif depth == 0 and ch in "FfUuIiEe" and stop_re.match(rest, pos):
                if pos == 0 or not (rest[pos - 1].isalnum() or rest[pos - 1] in "_$"):
                    end = pos
                    break
        lists.append(rest[:end])
    return lists


def _unquote(tok: str) -> str:
    return tok.replace('""', '"')


def _item_refs(item: str) -> tuple[list[str], str | None, bool]:
    """Return (referenced identifiers, output alias, has_wildcard) for one select item."""
    alias: str | None = None
    expr = item
    m = re.search(r'\bAS\s+("(?:[^"]|"")+"|[\w$]+)\s*$', item, re.IGNORECASE)
    if m:
        alias = _unquote(m.group(1).strip('"')) if m.group(1).startswith('"') else m.group(1)
        expr = item[: m.start()]
    refs: list[str] = []
    wildcard = False
    for t in _TOKEN.finditer(expr):
        if t.group(3):
            # '*' only as a projection when the item is bare or qualified, not multiplication
            if re.fullmatch(r"\s*(?:(?:\"[^\"]+\"|[\w$]+)\s*\.\s*)?\*\s*", expr):
                wildcard = True
            continue
        name = _unquote(t.group(1)) if t.group(1) is not None else t.group(2)
        if t.group(2) and (t.group(2).lower() in _KEYWORDS):
            continue
        after = expr[t.end() :].lstrip()
        if t.group(2) and after.startswith("("):
            continue  # function name
        refs.append(name)
    if alias is None and refs and not wildcard:
        # implicit alias: "expr alias" with trailing bare identifier after a complete expression
        im = re.search(r"[\w$\")']\s+([A-Za-z_][\w$]*)\s*$", expr)
        if im and im.group(1).lower() not in _KEYWORDS:
            alias = im.group(1)
            if refs and refs[-1] == alias:
                refs.pop()
    return refs, alias, wildcard


def lint_view_policy(
    sql: str,
    forbidden_columns: Iterable[str],
    *,
    allow_wildcards: bool = False,
) -> list[ViewPolicyFinding]:
    """Lint every view in ``sql`` against ``forbidden_columns`` (case-insensitive).

    Raises ``TypeError`` for non-string SQL or a string passed as the column
    list, and ``ValueError`` for an empty forbidden list or blank entries.
    """
    if not isinstance(sql, str):
        raise TypeError("sql must be a string")
    if isinstance(forbidden_columns, (str, bytes)):
        raise TypeError("forbidden_columns must be an iterable of names, not a string")
    forbidden: dict[str, str] = {}
    for col in forbidden_columns:
        if not isinstance(col, str) or not col.strip():
            raise ValueError("forbidden column names must be non-empty strings")
        forbidden.setdefault(col.strip().lower(), col.strip())
    if not forbidden:
        raise ValueError("forbidden_columns must not be empty")

    findings: list[ViewPolicyFinding] = []
    for stmt in _statements(_clean(sql)):
        m = _CREATE_VIEW.match(stmt)
        if not m:
            continue
        view = re.sub(r"\s+", "", m.group("name"))
        if m.group("cols"):
            for raw in m.group("cols")[1:-1].split(","):
                name = _unquote(raw.strip().strip('"'))
                if name.lower() in forbidden:
                    findings.append(_alias_finding(view, name))
        for select_list in _select_lists(m.group("body")):
            for item in _split_top(select_list, ","):
                if not item.strip():
                    continue
                refs, alias, wildcard = _item_refs(item)
                if wildcard and not allow_wildcards:
                    findings.append(
                        ViewPolicyFinding(
                            "wildcard_projection",
                            view,
                            "*",
                            f"view {view} projects a wildcard that may expose forbidden columns",
                        )
                    )
                for ref in refs:
                    if ref.lower() in forbidden:
                        findings.append(
                            ViewPolicyFinding(
                                "forbidden_column",
                                view,
                                forbidden[ref.lower()],
                                f"view {view} projects forbidden column {forbidden[ref.lower()]}",
                            )
                        )
                if alias and alias.lower() in forbidden:
                    findings.append(_alias_finding(view, alias))
    seen: set[tuple[str, str, str]] = set()
    unique: list[ViewPolicyFinding] = []
    for f in findings:
        key = (f.rule, f.view, f.column.lower())
        if key not in seen:
            seen.add(key)
            unique.append(f)
    return unique


def _alias_finding(view: str, name: str) -> ViewPolicyFinding:
    """Build a ``forbidden_alias`` finding for ``name``."""
    return ViewPolicyFinding(
        "forbidden_alias", view, name, f"view {view} exposes an output column named {name}"
    )
