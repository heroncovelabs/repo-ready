"""Self-contained CODEOWNERS parser, matcher and coverage auditor.

Last matching rule wins. A pattern without a ``/`` (other than a trailing one)
matches at any depth; otherwise it is anchored at the repository root. A
trailing ``/`` or a directory name owns everything beneath it, ``*`` and ``?``
never cross ``/``, and ``**`` spans directories.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "Rule",
    "CoverageReport",
    "parse_codeowners",
    "is_valid_owner",
    "rule_matches",
    "resolve_owners",
    "audit_coverage",
]

_USER_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9])*$")
_TEAM_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9])*/[A-Za-z0-9][A-Za-z0-9_.-]*$")
_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+$")


@dataclass(frozen=True)
class Rule:
    line: int
    pattern: str
    owners: tuple[str, ...]

    @property
    def invalid_owners(self) -> tuple[str, ...]:
        return tuple(o for o in self.owners if not is_valid_owner(o))


@dataclass(frozen=True)
class CoverageReport:
    owners_by_path: dict[str, tuple[str, ...]]
    unowned: tuple[str, ...]
    dead_rules: tuple[int, ...]
    invalid_owners: tuple[tuple[int, str], ...]
    owner_counts: tuple[tuple[str, int], ...]
    total: int
    coverage_percent: float


def is_valid_owner(token: str) -> bool:
    """Return True for ``@user``, ``@org/team`` or an email address."""
    if _USER_RE.match(token):
        return len(token) - 1 <= 39
    if _TEAM_RE.match(token):
        return token.index("/") - 1 <= 39
    return bool(_EMAIL_RE.match(token))


def parse_codeowners(content: str) -> tuple[Rule, ...]:
    """Parse text into rules; skip blanks and comments, strip inline comments."""
    rules = []
    for number, raw in enumerate(content.splitlines(), start=1):
        tokens = raw.split()
        if not tokens or tokens[0].startswith("#"):
            continue
        owners = []
        for token in tokens[1:]:
            if token.startswith("#"):
                break
            owners.append(token)
        rules.append(Rule(number, tokens[0], tuple(owners)))
    return tuple(rules)


def _compile(body: str, anchored: bool) -> re.Pattern[str]:
    out = [] if anchored else ["(?:.*/)?"]
    i = 0
    while i < len(body):
        if body.startswith("**/", i) and (i == 0 or body[i - 1] == "/"):
            out.append("(?:.*/)?")
            i += 3
        elif body.startswith("**", i) and i + 2 == len(body) and body[i - 1 : i] == "/":
            out.append(".*")
            i += 2
        elif body[i] == "*":
            out.append("[^/]*")
            i += 1
        elif body[i] == "?":
            out.append("[^/]")
            i += 1
        else:
            out.append(re.escape(body[i]))
            i += 1
    return re.compile("".join(out))


def _norm(path: str) -> str:
    return path.replace("\\", "/").lstrip("/")


def rule_matches(pattern: str, path: str) -> bool:
    """Return True when ``pattern`` matches repository-relative ``path``."""
    path = _norm(path)
    body = pattern[1:] if pattern.startswith("\\#") else pattern
    dir_only = body.endswith("/")
    body = body.strip("/") if dir_only else body.lstrip("/")
    if not body or not path:
        return False
    anchored = pattern.startswith("/") or "/" in body
    regex = _compile(body, anchored)
    parts = path.split("/")
    candidates = ["/".join(parts[:end]) for end in range(1, len(parts))]
    if not dir_only:
        if body == "*" or body.endswith("/*"):
            candidates = []
        candidates.append(path)
    return any(regex.fullmatch(c) for c in candidates)


def _winner(rules: tuple[Rule, ...], path: str) -> Rule | None:
    for rule in reversed(rules):
        if not rule.invalid_owners and rule_matches(rule.pattern, path):
            return rule
    return None


def resolve_owners(rules: Iterable[Rule], path: str) -> tuple[str, ...]:
    """Owners from the last matching valid rule, or ``()``."""
    rule = _winner(tuple(rules), path)
    return rule.owners if rule else ()


def audit_coverage(content: str, files: Iterable[str]) -> CoverageReport:
    """Resolve owners for ``files`` and report unowned, dead and invalid items."""
    rules = parse_codeowners(content)
    paths = sorted({_norm(f) for f in files if _norm(f)})
    owners_by_path: dict[str, tuple[str, ...]] = {}
    unowned = []
    winners: dict[str, Rule | None] = {}
    for path in paths:
        rule = _winner(rules, path)
        winners[path] = rule
        if rule and rule.owners:
            owners_by_path[path] = rule.owners
        else:
            unowned.append(path)

    dead = []
    for rule in rules:
        if rule.invalid_owners:
            continue
        matched = [p for p in paths if rule_matches(rule.pattern, p)]
        if matched and all(winners[p] is not rule for p in matched):
            dead.append(rule.line)

    counts: dict[str, int] = {}
    for owners in owners_by_path.values():
        for owner in set(owners):
            counts[owner] = counts.get(owner, 0) + 1

    invalid = tuple((r.line, o) for r in rules for o in r.invalid_owners)
    total = len(paths)
    percent = 100.0 if not total else round(100 * len(owners_by_path) / total, 2)
    return CoverageReport(
        owners_by_path=owners_by_path,
        unowned=tuple(unowned),
        dead_rules=tuple(dead),
        invalid_owners=invalid,
        owner_counts=tuple(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))),
        total=total,
        coverage_percent=percent,
    )
