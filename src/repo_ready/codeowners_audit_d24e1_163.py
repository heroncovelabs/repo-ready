"""CODEOWNERS parser, path matcher and unowned-file coverage auditor."""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass

_USER_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9])*$")
_TEAM_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9])*/[A-Za-z0-9][A-Za-z0-9_.-]*$")
_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+$")


@dataclass(frozen=True)
class Rule:
    pattern: str
    owners: tuple[str, ...]
    line: int


@dataclass(frozen=True)
class AuditReport:
    owners_by_file: dict[str, tuple[str, ...]]
    unowned: tuple[str, ...]
    dead_rules: tuple[Rule, ...]
    invalid_owners: tuple[tuple[int, str], ...]
    owner_counts: dict[str, int]
    total_files: int
    coverage_percent: float


def is_valid_owner(owner: str) -> bool:
    return bool(_USER_RE.match(owner) or _TEAM_RE.match(owner) or _EMAIL_RE.match(owner))


def parse_codeowners(text: str) -> list[Rule]:
    """Parse CODEOWNERS text; comments and blank lines are skipped."""
    rules: list[Rule] = []
    for number, raw in enumerate(text.splitlines(), 1):
        parts: list[str] = []
        for token in raw.split():
            if token.startswith("#"):
                break
            parts.append(token)
        if parts:
            rules.append(Rule(parts[0], tuple(parts[1:]), number))
    return rules


def _compile(pattern: str) -> re.Pattern[str]:
    dir_only = pattern.endswith("/")
    body = pattern.rstrip("/")
    anchored = body.startswith("/") or "/" in body
    body = body.lstrip("/")
    out: list[str] = []
    i = 0
    while i < len(body):
        if body.startswith("**/", i):
            out.append("(?:.*/)?")
            i += 3
        elif body.startswith("/**", i) and i + 3 == len(body):
            out.append("/.*")
            i += 3
        elif body[i] == "*":
            while i + 1 < len(body) and body[i + 1] == "*":
                i += 1
            out.append("[^/]*")
            i += 1
        elif body[i] == "?":
            out.append("[^/]")
            i += 1
        else:
            out.append(re.escape(body[i]))
            i += 1
    core = "".join(out)
    prefix = "" if anchored else "(?:.*/)?"
    if dir_only:
        return re.compile(f"^{prefix}{core}/.*$")
    if body.endswith("/**"):
        return re.compile(f"^{prefix}{core}$")
    return re.compile(f"^{prefix}{core}(?:/.*)?$")


def pattern_matches(pattern: str, path: str) -> bool:
    return bool(_compile(pattern).match(path.lstrip("/")))


def resolve_owners(rules: list[Rule], path: str) -> tuple[str, ...]:
    """Last matching rule wins; returns () when unowned."""
    for rule in reversed(rules):
        if pattern_matches(rule.pattern, path):
            return rule.owners
    return ()


def audit_codeowners(text: str, files: list[str]) -> AuditReport:
    rules = parse_codeowners(text)
    paths = sorted({f.lstrip("/") for f in files})
    compiled = [_compile(r.pattern) for r in rules]
    owners_by_file: dict[str, tuple[str, ...]] = {}
    effective: set[int] = set()
    for path in paths:
        owners: tuple[str, ...] = ()
        for idx in range(len(rules) - 1, -1, -1):
            if compiled[idx].match(path):
                effective.add(idx)
                owners = rules[idx].owners
                break
        owners_by_file[path] = owners
    dead = tuple(r for i, r in enumerate(rules) if i not in effective)
    invalid = tuple((r.line, o) for r in rules for o in r.owners if not is_valid_owner(o))
    counts: Counter[str] = Counter()
    for owners in owners_by_file.values():
        counts.update(owners)
    unowned = tuple(p for p in paths if not owners_by_file[p])
    total = len(paths)
    coverage = round(100.0 * (total - len(unowned)) / total, 2) if total else 100.0
    return AuditReport(
        owners_by_file=owners_by_file,
        unowned=unowned,
        dead_rules=dead,
        invalid_owners=invalid,
        owner_counts=dict(sorted(counts.items())),
        total_files=total,
        coverage_percent=coverage,
    )
