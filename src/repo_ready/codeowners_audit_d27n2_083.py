"""CODEOWNERS parser, path matcher and unowned-file coverage auditor.

Rules are ordered; the last matching rule wins. A pattern without a ``/``
(other than a trailing one) matches at any depth, otherwise it is anchored at
the root. ``*`` and ``?`` never cross ``/``; ``**`` spans directories. A
pattern naming a directory owns everything beneath it, except a final ``*``
segment (``docs/*``) which only matches direct children. A rule with no
owners makes matching paths unowned.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

_USER_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9])*$")
_TEAM_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9])*/[A-Za-z0-9][A-Za-z0-9_.-]*$")
_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+$")


def is_valid_owner(owner: str) -> bool:
    """Return True for an ``@user``, ``@org/team`` or email owner handle."""
    if owner.startswith("@") and "/" not in owner:
        return len(owner) <= 40 and bool(_USER_RE.match(owner))
    return bool(_TEAM_RE.match(owner) or _EMAIL_RE.match(owner))


@dataclass(frozen=True)
class Rule:
    line: int
    pattern: str
    owners: tuple[str, ...]

    @property
    def invalid_owners(self) -> tuple[str, ...]:
        return tuple(o for o in self.owners if not is_valid_owner(o))

    def matches(self, path: str) -> bool:
        return _compile(self.pattern).match(_norm(path)) is not None


@dataclass(frozen=True)
class DeadRule:
    """A rule that never decides ownership; reason is 'shadowed' or 'unmatched'."""

    rule: Rule
    reason: str


@dataclass(frozen=True)
class AuditReport:
    owners_by_path: dict[str, tuple[str, ...]]
    unowned: tuple[str, ...]
    dead_rules: tuple[DeadRule, ...]
    invalid_owners: tuple[tuple[int, str], ...]
    owner_counts: dict[str, int]
    total_files: int
    owned_files: int
    coverage_percent: float


def _norm(path: str) -> str:
    path = path.replace("\\", "/")
    while path.startswith("./"):
        path = path[2:]
    return path.lstrip("/")


_cache: dict[str, re.Pattern[str]] = {}


def _compile(pattern: str) -> re.Pattern[str]:
    cached = _cache.get(pattern)
    if cached is not None:
        return cached
    leading = pattern.startswith("/")
    dir_only = pattern.endswith("/")
    body = pattern.strip("/")
    anchored = leading or "/" in body
    last = body.rsplit("/", 1)[-1]
    if body == "**":
        regex = ".*"
        tail = ""
    else:
        out: list[str] = []
        i = 0
        while i < len(body):
            if body.startswith("**/", i) and (i == 0 or body[i - 1] == "/"):
                out.append("(?:.*/)?")
                i += 3
            elif body.startswith("/**", i) and i + 3 == len(body):
                out.append("/.*")
                i += 3
            elif body[i] == "*":
                while i < len(body) and body[i] == "*":
                    i += 1
                out.append("[^/]*")
            elif body[i] == "?":
                out.append("[^/]")
                i += 1
            else:
                out.append(re.escape(body[i]))
                i += 1
        regex = "".join(out)
        if body.endswith("/**"):
            tail = ""
        elif last == "*" and not dir_only:
            tail = ""
        elif dir_only:
            tail = "/.*"
        else:
            tail = "(?:/.*)?"
    prefix = "" if anchored else "(?:.*/)?"
    compiled = re.compile(f"^{prefix}{regex}{tail}$", re.DOTALL)
    _cache[pattern] = compiled
    return compiled


def parse_codeowners(text: str) -> list[Rule]:
    """Parse CODEOWNERS text; comments and blank lines are skipped."""
    rules: list[Rule] = []
    for number, raw in enumerate(text.splitlines(), start=1):
        tokens = raw.split()
        if not tokens or tokens[0].startswith("#"):
            continue
        owners: list[str] = []
        for tok in tokens[1:]:
            if tok.startswith("#"):
                break
            owners.append(tok)
        rules.append(Rule(number, tokens[0], tuple(owners)))
    return rules


def _winner(rules: list[Rule], path: str) -> Rule | None:
    """Last matching rule that has no invalid owners (GitHub skips those)."""
    for rule in reversed(rules):
        if not rule.invalid_owners and rule.matches(path):
            return rule
    return None


def resolve_owners(rules: list[Rule], path: str) -> tuple[str, ...]:
    """Return effective owners of ``path`` (last match wins); () if unowned."""
    rule = _winner(rules, path)
    return rule.owners if rule else ()


def audit_codeowners(rules: list[Rule], files: Iterable[str]) -> AuditReport:
    paths = sorted({_norm(f) for f in files if _norm(f)})
    owners_by_path: dict[str, tuple[str, ...]] = {}
    counts: dict[str, int] = {}
    won: set[int] = set()
    matched: set[int] = set()
    for path in paths:
        winner = _winner(rules, path)
        if winner is not None:
            won.add(winner.line)
        for rule in rules:
            if rule.matches(path):
                matched.add(rule.line)
        owners = winner.owners if winner else ()
        owners_by_path[path] = owners
        for owner in dict.fromkeys(owners):
            counts[owner] = counts.get(owner, 0) + 1
    dead = []
    for rule in rules:
        if rule.invalid_owners or rule.line in won:
            continue
        dead.append(DeadRule(rule, "shadowed" if rule.line in matched else "unmatched"))
    invalid = tuple((r.line, o) for r in rules for o in r.invalid_owners)
    unowned = tuple(p for p in paths if not owners_by_path[p])
    total = len(paths)
    owned = total - len(unowned)
    coverage = round(100.0 * owned / total, 2) if total else 100.0
    return AuditReport(
        owners_by_path=owners_by_path,
        unowned=unowned,
        dead_rules=tuple(dead),
        invalid_owners=invalid,
        owner_counts=dict(sorted(counts.items())),
        total_files=total,
        owned_files=owned,
        coverage_percent=coverage,
    )
