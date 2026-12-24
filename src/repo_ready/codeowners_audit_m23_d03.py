"""CODEOWNERS parser, path matcher and unowned-file coverage auditor."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

_USER_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9])*$")
_TEAM_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9])*/[A-Za-z0-9][A-Za-z0-9_.-]*$")
_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+$")


def is_valid_owner(owner: str) -> bool:
    """Return True for an @user, @org/team or email owner handle."""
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
        return _compile(self.pattern).match(path.lstrip("/")) is not None


def parse_codeowners(text: str) -> list[Rule]:
    """Parse CODEOWNERS text; comments (full line or trailing) are dropped."""
    rules: list[Rule] = []
    for number, raw in enumerate(text.splitlines(), 1):
        tokens = []
        for tok in raw.split():
            if tok.startswith("#"):
                break
            tokens.append(tok)
        if not tokens:
            continue
        rules.append(Rule(number, tokens[0], tuple(tokens[1:])))
    return rules


_cache: dict[str, re.Pattern[str]] = {}


def _compile(pattern: str) -> re.Pattern[str]:
    cached = _cache.get(pattern)
    if cached is not None:
        return cached
    body = pattern
    directory = body.endswith("/")
    anchored = body.startswith("/") or "/" in body.rstrip("/")
    body = body.strip("/") if body.strip("/") else body
    out = []
    i = 0
    while i < len(body):
        if body.startswith("**/", i):
            out.append("(?:.*/)?")
            i += 3
        elif body.startswith("/**", i) and i + 3 == len(body):
            out.append("/.*")
            i += 3
        elif body.startswith("**", i):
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
    regex = "".join(out)
    last = body.rsplit("/", 1)[-1]
    if directory:
        regex += "/.*"
    elif last not in ("*", "**") or "/" not in body:
        regex += "(?:/.*)?"
    if not anchored:
        regex = "(?:.*/)?" + regex
    compiled = re.compile("^" + regex + "$", re.DOTALL)
    _cache[pattern] = compiled
    return compiled


def _effective(rules: list[Rule]) -> list[Rule]:
    # Lines with invalid owners are ignored when resolving, as on GitHub.
    return [r for r in rules if not r.invalid_owners]


def resolve_owner_rule(rules: list[Rule], path: str) -> Rule | None:
    """Return the winning rule for path (last match wins), or None."""
    for rule in reversed(_effective(rules)):
        if rule.matches(path):
            return rule
    return None


def resolve_owners(rules: list[Rule], path: str) -> tuple[str, ...]:
    rule = resolve_owner_rule(rules, path)
    return rule.owners if rule else ()


@dataclass(frozen=True)
class Issue:
    kind: str  # "invalid-owner" or "shadowed"
    line: int
    pattern: str
    detail: str


@dataclass
class AuditReport:
    total_files: int = 0
    owned_files: int = 0
    unowned_files: list[str] = field(default_factory=list)
    owner_counts: dict[str, int] = field(default_factory=dict)
    issues: list[Issue] = field(default_factory=list)
    coverage_percent: float = 100.0


def audit_codeowners(text: str, files: list[str]) -> AuditReport:
    """Audit CODEOWNERS text against a repository file list."""
    rules = parse_codeowners(text)
    paths = sorted({f.strip().lstrip("/") for f in files if f.strip()})
    report = AuditReport(total_files=len(paths))
    wins: dict[int, int] = {}
    matched: set[int] = set()
    counts: dict[str, int] = {}
    for path in paths:
        for rule in _effective(rules):
            if rule.matches(path):
                matched.add(rule.line)
        winner = resolve_owner_rule(rules, path)
        if winner is not None:
            wins[winner.line] = wins.get(winner.line, 0) + 1
        if winner is None or not winner.owners:
            report.unowned_files.append(path)
            continue
        report.owned_files += 1
        for owner in dict.fromkeys(winner.owners):
            counts[owner] = counts.get(owner, 0) + 1
    for rule in rules:
        for owner in rule.invalid_owners:
            report.issues.append(Issue("invalid-owner", rule.line, rule.pattern, owner))
    for rule in _effective(rules):
        if rule.line in matched and rule.line not in wins:
            report.issues.append(
                Issue("shadowed", rule.line, rule.pattern, "every matching file is won by a later rule")
            )
    report.issues.sort(key=lambda i: (i.line, i.kind, i.detail))
    report.owner_counts = dict(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])))
    if paths:
        report.coverage_percent = round(100.0 * report.owned_files / len(paths), 2)
    return report
