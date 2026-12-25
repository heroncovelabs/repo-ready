"""CODEOWNERS parser, path matcher and unowned-file coverage auditor.

Semantics follow GitHub: comments start with ``#``; the last matching rule
wins; a pattern containing a ``/`` (other than a trailing one) is anchored at
the repository root, otherwise it matches at any depth; a pattern naming a
directory owns everything beneath it; ``*`` and ``?`` never cross ``/`` while
``**`` does.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field

_USER_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9]){0,38}$")
_TEAM_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9])*/[A-Za-z0-9][A-Za-z0-9_.-]*$")
_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+$")


@dataclass(frozen=True)
class Rule:
    line: int
    pattern: str
    owners: tuple[str, ...]


@dataclass(frozen=True)
class AuditReport:
    total_files: int
    owned_files: int
    unowned_files: tuple[str, ...]
    owner_counts: dict[str, int]
    coverage_percent: float
    dead_rules: tuple[Rule, ...]
    invalid_owners: tuple[tuple[int, str], ...] = field(default_factory=tuple)


def is_valid_owner(owner: str) -> bool:
    """True for ``@user``, ``@org/team`` or an email address."""
    return bool(_USER_RE.match(owner) or _TEAM_RE.match(owner) or _EMAIL_RE.match(owner))


def parse_codeowners(text: str) -> list[Rule]:
    rules: list[Rule] = []
    for number, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        tokens: list[str] = []
        for token in line.split():
            if token.startswith("#"):
                break
            tokens.append(token)
        if not tokens:
            continue
        rules.append(Rule(number, tokens[0], tuple(tokens[1:])))
    return rules


def _translate(pattern: str) -> re.Pattern[str]:
    dir_only = pattern.endswith("/")
    body = pattern.rstrip("/")
    anchored = "/" in body
    body = body.lstrip("/")
    i, n = 0, len(body)
    out: list[str] = []
    while i < n:
        c = body[i]
        if c == "*":
            if body.startswith("**", i):
                j = i
                while j < n and body[j] == "*":
                    j += 1
                if body.startswith("/", j) and (i == 0 or body[i - 1] == "/"):
                    out.append("(?:.*/)?")
                    i = j + 1
                else:
                    out.append(".*")
                    i = j
                continue
            out.append("[^/]*")
        elif c == "?":
            out.append("[^/]")
        elif c == "\\" and i + 1 < n:
            i += 1
            out.append(re.escape(body[i]))
        else:
            out.append(re.escape(c))
        i += 1
    core = "".join(out)
    prefix = "" if anchored else "(?:.*/)?"
    last = body.rsplit("/", 1)[-1]
    if dir_only:
        tail = "/.*"
    elif last in ("*", "**"):
        tail = ""
    else:
        tail = "(?:/.*)?"
    return re.compile("^" + prefix + core + tail + "$", re.DOTALL)


def pattern_matches(pattern: str, path: str) -> bool:
    return bool(_translate(pattern).match(path.lstrip("/")))


def _normalize(path: str) -> str:
    path = path.replace("\\", "/")
    while path.startswith("./"):
        path = path[2:]
    return path.lstrip("/")


def resolve_owners(rules: Iterable[Rule], path: str) -> tuple[str, ...]:
    """Owners of ``path``: the last matching rule wins (may be empty)."""
    path = _normalize(path)
    result: tuple[str, ...] = ()
    for rule in rules:
        if pattern_matches(rule.pattern, path):
            result = rule.owners
    return result


def find_dead_rules(rules: Iterable[Rule], paths: Iterable[str]) -> list[Rule]:
    """Rules that are never the winning rule for any of ``paths``."""
    rules = list(rules)
    files = sorted({_normalize(p) for p in paths})
    winners: set[int] = set()
    for f in files:
        for idx in range(len(rules) - 1, -1, -1):
            if pattern_matches(rules[idx].pattern, f):
                winners.add(idx)
                break
    return [r for i, r in enumerate(rules) if i not in winners]


def audit(codeowners_text: str, paths: Iterable[str]) -> AuditReport:
    rules = parse_codeowners(codeowners_text)
    files = sorted({_normalize(p) for p in paths if _normalize(p)})
    counts: dict[str, int] = {}
    unowned: list[str] = []
    for f in files:
        owners = resolve_owners(rules, f)
        if not owners:
            unowned.append(f)
        for o in owners:
            counts[o] = counts.get(o, 0) + 1
    invalid = tuple((r.line, o) for r in rules for o in r.owners if not is_valid_owner(o))
    total = len(files)
    owned = total - len(unowned)
    pct = round(100.0 * owned / total, 2) if total else 100.0
    return AuditReport(
        total_files=total,
        owned_files=owned,
        unowned_files=tuple(unowned),
        owner_counts=dict(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))),
        coverage_percent=pct,
        dead_rules=tuple(find_dead_rules(rules, files)),
        invalid_owners=invalid,
    )
