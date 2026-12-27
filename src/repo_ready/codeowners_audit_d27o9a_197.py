"""CODEOWNERS parser, path matcher and unowned-file coverage auditor."""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from functools import lru_cache

_USER_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9]){0,38}$")
_TEAM_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9])*/[A-Za-z0-9][A-Za-z0-9_.-]*$")
_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+$")


def is_valid_owner(owner: str) -> bool:
    """Return True for an @user, @org/team or email owner handle."""
    return bool(
        _USER_RE.match(owner) or _TEAM_RE.match(owner) or _EMAIL_RE.match(owner)
    )


@dataclass(frozen=True)
class Rule:
    line: int
    pattern: str
    owners: tuple[str, ...]

    def matches(self, path: str) -> bool:
        return _compile(self.pattern).match(path) is not None


@dataclass(frozen=True)
class Audit:
    total_files: int
    owned_files: int
    coverage_percent: float
    owner_counts: dict[str, int]
    effective: dict[str, tuple[str, ...]]
    unowned: tuple[str, ...]
    shadowed_rules: tuple[Rule, ...]
    unmatched_rules: tuple[Rule, ...]
    invalid_owners: tuple[tuple[int, str], ...]


def parse_codeowners(text: str) -> list[Rule]:
    """Parse CODEOWNERS text; comments (# ...) and blank lines are skipped."""
    rules: list[Rule] = []
    for number, raw in enumerate(text.splitlines(), start=1):
        tokens: list[str] = []
        for tok in raw.split():
            if tok.startswith("#"):
                break
            tokens.append(tok)
        if not tokens:
            continue
        rules.append(Rule(number, tokens[0], tuple(tokens[1:])))
    return rules


@lru_cache(maxsize=1024)
def _compile(pattern: str) -> re.Pattern[str]:
    body = pattern
    anchored = body.startswith("/") or "/" in body.rstrip("/")
    dir_only = body.endswith("/")
    body = body.lstrip("/")
    if dir_only:
        body = body.rstrip("/")
    out: list[str] = []
    i = 0
    n = len(body)
    while i < n:
        if body.startswith("**/", i):
            out.append("(?:.*/)?")
            i += 3
        elif body.startswith("/**", i) and i + 3 == n:
            out.append("/.+")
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
    core = "".join(out)
    last = body.rsplit("/", 1)[-1]
    if dir_only:
        tail = "/.+"
    elif last == "*" or body.endswith("/**") or last == "**":
        tail = ""
    else:
        tail = "(?:/.*)?"
    prefix = "" if anchored else "(?:.*/)?"
    return re.compile("^" + prefix + core + tail + "$", re.DOTALL)


def _norm(path: str) -> str:
    return path.replace("\\", "/").lstrip("/")


def resolve_owner_rule(rules: list[Rule], path: str) -> Rule | None:
    """Return the last matching rule (last match wins), or None."""
    path = _norm(path)
    for rule in reversed(rules):
        if rule.matches(path):
            return rule
    return None


def resolve_owners(rules: list[Rule], path: str) -> tuple[str, ...]:
    """Effective owners of path; empty when unowned."""
    rule = resolve_owner_rule(rules, path)
    return rule.owners if rule else ()


def audit_codeowners(text: str, files: Iterable[str]) -> Audit:
    """Audit CODEOWNERS text against a repository file list."""
    rules = parse_codeowners(text)
    paths = sorted({_norm(f) for f in files})
    counts: dict[str, int] = {}
    effective: dict[str, tuple[str, ...]] = {}
    unowned: list[str] = []
    winners: set[int] = set()
    matched: set[int] = set()
    for path in paths:
        for idx, rule in enumerate(rules):
            if rule.matches(path):
                matched.add(idx)
        win = None
        for idx in range(len(rules) - 1, -1, -1):
            if rules[idx].matches(path):
                win = idx
                break
        owners = rules[win].owners if win is not None else ()
        if win is not None:
            winners.add(win)
        effective[path] = owners
        if owners:
            for owner in dict.fromkeys(owners):
                counts[owner] = counts.get(owner, 0) + 1
        else:
            unowned.append(path)
    shadowed = tuple(
        r for i, r in enumerate(rules) if i in matched and i not in winners
    )
    unmatched = tuple(r for i, r in enumerate(rules) if i not in matched)
    invalid = tuple(
        (r.line, o) for r in rules for o in r.owners if not is_valid_owner(o)
    )
    total = len(paths)
    owned = total - len(unowned)
    pct = round(100.0 * owned / total, 2) if total else 100.0
    return Audit(
        total_files=total,
        owned_files=owned,
        coverage_percent=pct,
        owner_counts=dict(sorted(counts.items())),
        effective=effective,
        unowned=tuple(unowned),
        shadowed_rules=shadowed,
        unmatched_rules=unmatched,
        invalid_owners=invalid,
    )
