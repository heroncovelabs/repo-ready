"""CODEOWNERS parser, path matcher and unowned-file coverage auditor."""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field

_USER_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9])*$")
_TEAM_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9])*/[A-Za-z0-9][A-Za-z0-9_.-]*$")
_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+$")


def is_valid_owner(owner: str) -> bool:
    """Return True for @user, @org/team or email owner handles."""
    if owner.startswith("@") and "/" not in owner:
        return len(owner) <= 40 and bool(_USER_RE.match(owner))
    return bool(_TEAM_RE.match(owner) or _EMAIL_RE.match(owner))


def _compile(pattern: str) -> re.Pattern[str]:
    dir_only = pattern.endswith("/")
    body = pattern.rstrip("/")
    anchored = "/" in body
    body = body.lstrip("/")
    segments = body.split("/")
    direct_only = segments[-1] == "*" and len(segments) > 1
    out = []
    i = 0
    while i < len(body):
        if body.startswith("**/", i):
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
    prefix = "^" if anchored else "^(?:.*/)?"
    if dir_only:
        suffix = "/.*$"
    elif direct_only:
        suffix = "$"
    else:
        suffix = "(?:/.*)?$"
    return re.compile(prefix + "".join(out) + suffix, re.DOTALL)


@dataclass(frozen=True)
class Rule:
    line: int
    pattern: str
    owners: tuple[str, ...]

    @property
    def invalid_owners(self) -> tuple[str, ...]:
        return tuple(o for o in self.owners if not is_valid_owner(o))

    def matches(self, path: str) -> bool:
        return bool(_compile(self.pattern).match(path.lstrip("/")))


@dataclass(frozen=True)
class Issue:
    kind: str  # "invalid-owner" or "dead-rule"
    line: int
    pattern: str
    detail: str


@dataclass(frozen=True)
class AuditReport:
    total: int
    owned: int
    coverage_percent: float
    owner_counts: dict[str, int]
    unowned: tuple[str, ...]
    issues: tuple[Issue, ...] = field(default_factory=tuple)


def parse_codeowners(text: str) -> list[Rule]:
    """Parse CODEOWNERS text; comments (full-line or trailing) are dropped."""
    rules: list[Rule] = []
    for number, raw in enumerate(text.splitlines(), 1):
        line = re.sub(r"(?:^|\s)#.*$", "", raw).strip()
        if not line:
            continue
        parts = line.split()
        rules.append(Rule(number, parts[0], tuple(parts[1:])))
    return rules


def _winner(rules: list[Rule], path: str) -> Rule | None:
    for rule in reversed(rules):
        if rule.invalid_owners:
            continue  # GitHub skips lines with invalid owners
        if rule.matches(path):
            return rule
    return None


def resolve_owners(rules: list[Rule], path: str) -> tuple[str, ...]:
    """Effective owners for path (last valid match wins); empty if unowned."""
    rule = _winner(rules, path)
    return rule.owners if rule else ()


def audit_codeowners(text: str, files: Iterable[str]) -> AuditReport:
    rules = parse_codeowners(text)
    paths = sorted({f.lstrip("/") for f in files if f.strip("/")})
    counts: dict[str, int] = {}
    unowned: list[str] = []
    won: set[int] = set()
    for path in paths:
        rule = _winner(rules, path)
        if rule is not None:
            won.add(rule.line)
        if rule is None or not rule.owners:
            unowned.append(path)
            continue
        for owner in dict.fromkeys(rule.owners):
            counts[owner] = counts.get(owner, 0) + 1
    issues: list[Issue] = []
    for rule in rules:
        for owner in rule.invalid_owners:
            issues.append(Issue("invalid-owner", rule.line, rule.pattern, owner))
        if rule.line not in won and not rule.invalid_owners:
            if any(rule.matches(p) for p in paths):
                issues.append(Issue("dead-rule", rule.line, rule.pattern, "shadowed by later rules"))
    total = len(paths)
    owned = total - len(unowned)
    pct = round(owned * 100 / total, 2) if total else 100.0
    return AuditReport(total, owned, pct, dict(sorted(counts.items())), tuple(unowned), tuple(issues))
