"""Self-contained CODEOWNERS parser, matcher and coverage auditor.

Semantics: last matching rule wins; a pattern without a inner ``/`` matches at
any depth, otherwise it is anchored at the root; a directory pattern owns
everything beneath it (``dir/*`` only direct children); ``*`` and ``?`` never
cross ``/``; ``**`` spans directories. Rules with invalid owners are skipped
when resolving.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from fractions import Fraction

__all__ = [
    "CodeownersRule",
    "CodeownersIssue",
    "CoverageReport",
    "audit_coverage",
    "effective_owners",
    "is_valid_owner",
    "parse_codeowners",
    "resolve_owners",
]

_MAX_USERNAME_LENGTH = 39
_USER_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9])*$")
_TEAM_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9])*/[A-Za-z0-9][A-Za-z0-9_.-]*$")
_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+$")


def is_valid_owner(token: str) -> bool:
    """Return True for ``@user``, ``@org/team`` or an email address."""
    if _USER_RE.match(token):
        return len(token) - 1 <= _MAX_USERNAME_LENGTH
    if _TEAM_RE.match(token):
        return token.index("/") - 1 <= _MAX_USERNAME_LENGTH
    return bool(_EMAIL_RE.match(token))


@dataclass(frozen=True)
class CodeownersRule:
    """One ``pattern owner...`` line; ``line`` is 1-based."""

    line: int
    pattern: str
    owners: tuple[str, ...]

    @property
    def invalid_owners(self) -> tuple[str, ...]:
        return tuple(o for o in self.owners if not is_valid_owner(o))

    def matches(self, path: str) -> bool:
        return _matches(self.pattern, path)


@dataclass(frozen=True)
class CodeownersIssue:
    """``kind`` is ``"invalid-owner"`` or ``"shadowed"``."""

    line: int
    kind: str
    message: str


@dataclass(frozen=True)
class CoverageReport:
    """Deterministic audit result."""

    rules: tuple[CodeownersRule, ...]
    issues: tuple[CodeownersIssue, ...]
    owned: tuple[str, ...]
    unowned: tuple[str, ...]
    owner_counts: tuple[tuple[str, int], ...]

    @property
    def total(self) -> int:
        return len(self.owned) + len(self.unowned)

    @property
    def coverage(self) -> Fraction:
        if not self.total:
            return Fraction(1)
        return Fraction(len(self.owned), self.total)

    @property
    def coverage_percent(self) -> float:
        return round(float(self.coverage) * 100, 2)

    @property
    def dead_rules(self) -> tuple[CodeownersIssue, ...]:
        return tuple(i for i in self.issues if i.kind == "shadowed")

    @property
    def invalid_owners(self) -> tuple[CodeownersIssue, ...]:
        return tuple(i for i in self.issues if i.kind == "invalid-owner")


def _norm(path: str) -> str:
    return path.replace("\\", "/").lstrip("/")


def parse_codeowners(content: str) -> tuple[CodeownersRule, ...]:
    """Parse text into rules; comments and blank lines are skipped."""
    rules = []
    for number, raw in enumerate(content.splitlines(), start=1):
        tokens = raw.split()
        if not tokens or tokens[0].startswith("#"):
            continue
        pattern, *rest = tokens
        owners = []
        for token in rest:
            if token.startswith("#"):
                break
            owners.append(token)
        rules.append(CodeownersRule(number, pattern, tuple(owners)))
    return tuple(rules)


def _winning_rule(rules: tuple[CodeownersRule, ...], path: str) -> CodeownersRule | None:
    for rule in reversed(rules):
        if not rule.invalid_owners and rule.matches(path):
            return rule
    return None


def resolve_owners(rules: Iterable[CodeownersRule], path: str) -> tuple[str, ...]:
    """Owners from the last matching valid rule, else ``()``."""
    rule = _winning_rule(tuple(rules), _norm(path))
    return rule.owners if rule else ()


def effective_owners(content: str, path: str) -> tuple[str, ...]:
    """Return owners of ``path`` for CODEOWNERS text ``content``."""
    return resolve_owners(parse_codeowners(content), path)


def audit_coverage(content: str, files: Iterable[str]) -> CoverageReport:
    """Audit ``content`` against ``files``; counts sorted by -count, owner."""
    rules = parse_codeowners(content)
    paths = sorted({_norm(p) for p in files})

    issues = [
        CodeownersIssue(
            r.line,
            "invalid-owner",
            f"{r.pattern}: invalid owner(s) {', '.join(r.invalid_owners)}",
        )
        for r in rules
        if r.invalid_owners
    ]

    owned, unowned = [], []
    winners: dict[str, CodeownersRule] = {}
    counts: dict[str, int] = {}
    for path in paths:
        rule = _winning_rule(rules, path)
        if rule:
            winners[path] = rule
        if rule and rule.owners:
            owned.append(path)
            for owner in set(rule.owners):
                counts[owner] = counts.get(owner, 0) + 1
        else:
            unowned.append(path)

    for rule in rules:
        if rule.invalid_owners:
            continue
        matched = [p for p in paths if rule.matches(p)]
        if matched and all(winners[p] is not rule for p in matched):
            lines = ", ".join(map(str, sorted({winners[p].line for p in matched})))
            issues.append(
                CodeownersIssue(
                    rule.line,
                    "shadowed",
                    f"{rule.pattern}: every matching path is overridden by line(s) {lines}",
                )
            )

    issues.sort(key=lambda i: (i.line, i.kind))
    ordered = tuple(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])))
    return CoverageReport(rules, tuple(issues), tuple(owned), tuple(unowned), ordered)


def _matches(pattern: str, path: str) -> bool:
    body = pattern
    if body.startswith("\\#"):
        body = body[1:]
    dir_only = body.endswith("/")
    body = body.strip("/") if dir_only else body.lstrip("/")
    if not body:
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
