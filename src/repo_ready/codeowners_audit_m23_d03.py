"""CODEOWNERS parser, path matcher and unowned-file coverage auditor."""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field

_USER_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9])*$")
_TEAM_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9])*/[A-Za-z0-9][A-Za-z0-9_.-]*$")
_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+$")


def is_valid_owner(owner: str) -> bool:
    """Return True for an @user, @org/team or email owner handle."""
    if owner.startswith("@") and "/" not in owner:
        return len(owner) <= 40 and bool(_USER_RE.match(owner))
    return bool(_TEAM_RE.match(owner) or _EMAIL_RE.match(owner))


def _strip_comment(line: str) -> str:
    out = []
    escaped = False
    for ch in line:
        if escaped:
            out.append(ch)
            escaped = False
        elif ch == "\\":
            out.append(ch)
            escaped = True
        elif ch == "#":
            break
        else:
            out.append(ch)
    return "".join(out).strip()


def _translate(body: str) -> str:
    i, out = 0, []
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
            continue
        elif body[i] == "?":
            out.append("[^/]")
            i += 1
        elif body[i] == "\\" and i + 1 < len(body):
            out.append(re.escape(body[i + 1]))
            i += 2
        else:
            out.append(re.escape(body[i]))
            i += 1
    return "".join(out)


def _compile(pattern: str) -> tuple[re.Pattern[str], bool]:
    """Return (regex, allow_descendants)."""
    body = pattern
    dir_only = body.endswith("/")
    body = body.rstrip("/")
    anchored = "/" in body
    body = body.lstrip("/")
    prefix = "" if anchored else "(?:.*/)?"
    last = body.rsplit("/", 1)[-1]
    descend = dir_only or last != "*"
    return re.compile("^" + prefix + _translate(body) + "$"), descend


@dataclass(frozen=True)
class Rule:
    line: int
    pattern: str
    owners: tuple[str, ...]

    @property
    def invalid_owners(self) -> tuple[str, ...]:
        return tuple(o for o in self.owners if not is_valid_owner(o))

    def matches(self, path: str) -> bool:
        regex, descend = _compile(self.pattern)
        path = path.strip("/")
        if regex.match(path):
            return True
        if not descend:
            return False
        parts = path.split("/")
        return any(regex.match("/".join(parts[:n])) for n in range(1, len(parts)))


def parse_codeowners(text: str) -> list[Rule]:
    """Parse CODEOWNERS text into ordered rules (comments/blank lines skipped)."""
    rules: list[Rule] = []
    for number, raw in enumerate(text.splitlines(), 1):
        line = _strip_comment(raw)
        if not line:
            continue
        tokens = line.split()
        rules.append(Rule(number, tokens[0], tuple(tokens[1:])))
    return rules


def resolve_owners(rules: Iterable[Rule], path: str) -> tuple[str, ...]:
    """Return owners of ``path``; the last matching valid rule wins."""
    return _winner(list(rules), path)[1]


def _winner(rules: list[Rule], path: str) -> tuple[Rule | None, tuple[str, ...]]:
    for rule in reversed(rules):
        if rule.invalid_owners:
            continue
        if rule.matches(path):
            return rule, rule.owners
    return None, ()


@dataclass(frozen=True)
class AuditReport:
    owner_counts: dict[str, int] = field(default_factory=dict)
    unowned: tuple[str, ...] = ()
    shadowed: tuple[Rule, ...] = ()
    invalid_owners: tuple[tuple[int, str], ...] = ()
    total_files: int = 0
    owned_files: int = 0
    coverage_percent: float = 0.0


def audit_codeowners(text: str, files: Iterable[str]) -> AuditReport:
    """Audit CODEOWNERS ``text`` against a repository file list."""
    rules = parse_codeowners(text)
    paths = sorted({f.strip().lstrip("/") for f in files if f.strip()})
    counts: dict[str, int] = {}
    unowned: list[str] = []
    winners: set[int] = set()
    for path in paths:
        rule, owners = _winner(rules, path)
        if rule is not None:
            winners.add(rule.line)
        if not owners:
            unowned.append(path)
        for owner in owners:
            counts[owner] = counts.get(owner, 0) + 1
    shadowed = []
    for idx, rule in enumerate(rules):
        if rule.invalid_owners:
            continue
        later_same = any(r.pattern == rule.pattern and not r.invalid_owners
                         for r in rules[idx + 1:])
        dead = later_same or (
            rule.line not in winners and any(rule.matches(p) for p in paths)
        )
        if dead:
            shadowed.append(rule)
    invalid = tuple((r.line, o) for r in rules for o in r.invalid_owners)
    total = len(paths)
    owned = total - len(unowned)
    pct = round(owned * 100 / total, 2) if total else 0.0
    return AuditReport(
        owner_counts=dict(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))),
        unowned=tuple(unowned),
        shadowed=tuple(shadowed),
        invalid_owners=invalid,
        total_files=total,
        owned_files=owned,
        coverage_percent=pct,
    )
