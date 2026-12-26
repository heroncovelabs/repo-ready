"""CODEOWNERS parser, path matcher and unowned-file coverage auditor."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

_USER = re.compile(r"@[A-Za-z0-9](?:[A-Za-z0-9-]{0,38})")
_TEAM = re.compile(r"@[A-Za-z0-9](?:[A-Za-z0-9-]{0,38})/[A-Za-z0-9_.-]+")
_EMAIL = re.compile(r"[^@\s/]+@[^@\s/]+\.[^@\s/]+")


@dataclass(frozen=True)
class Rule:
    pattern: str
    owners: tuple[str, ...]
    line: int


@dataclass
class AuditReport:
    owners_by_file: dict[str, tuple[str, ...]]
    unowned: list[str]
    dead_rules: list[Rule]
    unmatched_rules: list[Rule]
    invalid_owners: list[tuple[int, str]]
    owner_counts: dict[str, int] = field(default_factory=dict)
    coverage_percent: float = 100.0


def is_valid_owner(owner: str) -> bool:
    return bool(
        _USER.fullmatch(owner) or _TEAM.fullmatch(owner) or _EMAIL.fullmatch(owner)
    )


def parse_codeowners(text: str) -> list[Rule]:
    """Parse CODEOWNERS text; a pattern with no owners clears ownership."""
    rules: list[Rule] = []
    for no, raw in enumerate(text.splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        tokens: list[str] = []
        for tok in line.split():
            if tok.startswith("#"):
                break
            tokens.append(tok)
        if not tokens:
            continue
        pattern = tokens[0]
        if pattern.startswith("\\#"):
            pattern = pattern[1:]
        rules.append(Rule(pattern, tuple(tokens[1:]), no))
    return rules


def _compile(pattern: str) -> re.Pattern[str]:
    dir_only = pattern.endswith("/")
    body = pattern.rstrip("/")
    anchored = body.startswith("/") or "/" in body
    body = body.lstrip("/")
    out: list[str] = []
    i = 0
    while i < len(body):
        c = body[i]
        if body.startswith("**/", i):
            out.append("(?:.*/)?")
            i += 3
            continue
        if body.startswith("**", i):
            out.append(".*")
            i += 2
            continue
        if c == "*":
            out.append("[^/]*")
        elif c == "?":
            out.append("[^/]")
        else:
            out.append(re.escape(c))
        i += 1
    prefix = "" if anchored else "(?:.*/)?"
    return re.compile(prefix + "".join(out) + "/.*" if dir_only
                      else prefix + "".join(out) + "(?:/.*)?", re.DOTALL)


def matches(pattern: str, path: str) -> bool:
    """True if CODEOWNERS ``pattern`` matches repo-relative ``path``."""
    return _compile(pattern).fullmatch(path.lstrip("/")) is not None


def effective_rule(rules: list[Rule], path: str) -> Rule | None:
    """Last matching rule wins."""
    for rule in reversed(rules):
        if matches(rule.pattern, path):
            return rule
    return None


def resolve_owners(rules: list[Rule], path: str) -> tuple[str, ...]:
    rule = effective_rule(rules, path)
    return rule.owners if rule else ()


def audit(rules: list[Rule], files: list[str]) -> AuditReport:
    paths = sorted({f.lstrip("/") for f in files})
    won: dict[int, int] = {}
    matched: set[int] = set()
    owners_by_file: dict[str, tuple[str, ...]] = {}
    for p in paths:
        winner = None
        for idx, rule in enumerate(rules):
            if matches(rule.pattern, p):
                matched.add(idx)
                winner = idx
        if winner is None:
            owners_by_file[p] = ()
        else:
            won[winner] = won.get(winner, 0) + 1
            owners_by_file[p] = rules[winner].owners
    unowned = [p for p in paths if not owners_by_file[p]]
    counts: dict[str, int] = {}
    for owners in owners_by_file.values():
        for o in set(owners):
            counts[o] = counts.get(o, 0) + 1
    invalid: list[tuple[int, str]] = []
    for r in rules:
        for o in r.owners:
            if not is_valid_owner(o):
                invalid.append((r.line, o))
    coverage = 100.0 if not paths else round(
        100.0 * (len(paths) - len(unowned)) / len(paths), 2)
    return AuditReport(
        owners_by_file=owners_by_file,
        unowned=unowned,
        dead_rules=[r for i, r in enumerate(rules) if i in matched and i not in won],
        unmatched_rules=[r for i, r in enumerate(rules) if i not in matched],
        invalid_owners=invalid,
        owner_counts=dict(sorted(counts.items())),
        coverage_percent=coverage,
    )
