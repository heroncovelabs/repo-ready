"""Self-contained CODEOWNERS parser, matcher and coverage auditor.

Semantics: last matching rule wins; a pattern without an inner ``/`` matches at
any depth, otherwise it is anchored at the root; a trailing ``/`` matches only
directories (everything beneath); a directory name also owns its contents,
except a final ``*`` segment which matches direct children only; ``*`` and
``?`` never cross ``/``; ``**`` spans directories.  A rule with an invalid
owner is skipped when resolving.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from fractions import Fraction

_USER_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9])*$")
_TEAM_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9])*/[A-Za-z0-9][A-Za-z0-9_.-]*$")
_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+$")
_MAX_NAME = 39


@dataclass(frozen=True)
class Rule:
    """One ``pattern owner...`` line; ``line`` is 1-based."""

    line: int
    pattern: str
    owners: tuple[str, ...]

    @property
    def invalid_owners(self) -> tuple[str, ...]:
        return tuple(o for o in self.owners if not is_valid_owner(o))

    def matches(self, path: str) -> bool:
        return matches_pattern(self.pattern, path)


@dataclass(frozen=True)
class Issue:
    """``kind`` is ``"invalid-owner"`` or ``"shadowed"``."""

    line: int
    kind: str
    message: str


@dataclass(frozen=True)
class CoverageReport:
    """Deterministic audit result."""

    rules: tuple[Rule, ...]
    issues: tuple[Issue, ...]
    owned: tuple[str, ...]
    unowned: tuple[str, ...]
    owner_counts: tuple[tuple[str, int], ...]
    coverage_percent: float

    @property
    def dead_rules(self) -> tuple[int, ...]:
        return tuple(i.line for i in self.issues if i.kind == "shadowed")

    @property
    def invalid_owner_lines(self) -> tuple[int, ...]:
        return tuple(i.line for i in self.issues if i.kind == "invalid-owner")


def is_valid_owner(token: str) -> bool:
    """Return True for ``@user``, ``@org/team`` or an email address."""
    if _USER_RE.match(token):
        return len(token) - 1 <= _MAX_NAME
    if _TEAM_RE.match(token):
        return token.index("/") - 1 <= _MAX_NAME
    return bool(_EMAIL_RE.match(token))


def parse_codeowners(content: str) -> tuple[Rule, ...]:
    """Parse text into rules; comments and blank lines are skipped."""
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


def _norm(path: str) -> str:
    return path.replace("\\", "/").lstrip("/")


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


def matches_pattern(pattern: str, path: str) -> bool:
    """Return True when ``pattern`` matches repository-relative ``path``."""
    path = _norm(path)
    body = pattern[1:] if pattern.startswith("\\#") else pattern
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


def _winner(rules: tuple[Rule, ...], path: str) -> Rule | None:
    for rule in reversed(rules):
        if not rule.invalid_owners and rule.matches(path):
            return rule
    return None


def resolve_owners(rules: Iterable[Rule], path: str) -> tuple[str, ...]:
    """Owners from the last matching valid rule, or ``()``."""
    rule = _winner(tuple(rules), _norm(path))
    return rule.owners if rule else ()


def audit_coverage(content: str, files: Iterable[str]) -> CoverageReport:
    """Audit CODEOWNERS ``content`` against ``files``.

    A file with several owners counts once per owner.  Counts are sorted by
    descending count then owner; the percentage is rounded to 2 places and is
    100.0 for an empty file list.
    """
    rules = parse_codeowners(content)
    paths = sorted({_norm(f) for f in files})
    issues = [
        Issue(r.line, "invalid-owner", f"{r.pattern}: invalid owner(s) {', '.join(r.invalid_owners)}")
        for r in rules
        if r.invalid_owners
    ]
    owned: list[str] = []
    unowned: list[str] = []
    winners: dict[str, Rule] = {}
    counts: dict[str, int] = {}
    for path in paths:
        rule = _winner(rules, path)
        if rule:
            winners[path] = rule
        if rule and rule.owners:
            owned.append(path)
            for owner in rule.owners:
                counts[owner] = counts.get(owner, 0) + 1
        else:
            unowned.append(path)
    for rule in rules:
        if rule.invalid_owners:
            continue
        matched = [p for p in paths if rule.matches(p)]
        if matched and all(winners[p] is not rule for p in matched):
            lines = ", ".join(str(n) for n in sorted({winners[p].line for p in matched}))
            issues.append(
                Issue(rule.line, "shadowed", f"{rule.pattern}: every matching path is overridden by line(s) {lines}")
            )
    issues.sort(key=lambda i: (i.line, i.kind))
    pct = 100.0 if not paths else round(float(Fraction(len(owned) * 100, len(paths))), 2)
    ordered = tuple(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])))
    return CoverageReport(rules, tuple(issues), tuple(owned), tuple(unowned), ordered, pct)
