"""CODEOWNERS parser, path matcher and unowned-file coverage auditor.

Last matching rule wins. A pattern without a ``/`` (besides a trailing one) is
unanchored and matches at any depth; otherwise it is anchored at the root. A
pattern naming a directory owns everything beneath it, except a final ``*``
segment, which matches direct children only. ``*``/``?`` never cross ``/``;
``**`` spans directories. A rule with an invalid owner is skipped when
resolving; a rule with no owners leaves matching files unowned.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from fractions import Fraction

_USER_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9])*$")
_TEAM_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9])*/[A-Za-z0-9][A-Za-z0-9_.-]*$")
_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+$")


def is_valid_owner(owner: str) -> bool:
    """Return True for an @user (<=39 chars), @org/team or email handle."""
    if owner.startswith("@") and "/" not in owner:
        return len(owner) - 1 <= 39 and bool(_USER_RE.match(owner))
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
        return _matches(self.pattern, path)


@dataclass(frozen=True)
class Issue:
    kind: str  # "invalid-owner" | "shadowed"
    line: int
    pattern: str
    detail: str


@dataclass(frozen=True)
class AuditReport:
    total_files: int
    owned_files: int
    coverage_percent: float
    owner_counts: tuple[tuple[str, int], ...]
    unowned: tuple[str, ...]
    issues: tuple[Issue, ...]
    shadowed_rules: tuple[Rule, ...]
    invalid_owner_rules: tuple[Rule, ...]


def parse_codeowners(text: str) -> list[Rule]:
    """Parse CODEOWNERS text; comments (full-line or trailing) are dropped."""
    rules: list[Rule] = []
    for number, raw in enumerate(text.splitlines(), start=1):
        tokens = _tokenize(raw)
        if not tokens:
            continue
        rules.append(Rule(number, tokens[0], tuple(tokens[1:])))
    return rules


def _tokenize(raw: str) -> list[str]:
    tokens: list[str] = []
    cur: list[str] = []
    i = 0
    while i < len(raw):
        ch = raw[i]
        if ch == "\\" and i + 1 < len(raw) and not tokens and raw[i + 1] in "# ":
            cur.append(raw[i + 1])
            i += 2
            continue
        if ch == "#" and not cur:
            break
        if ch in " \t":
            if cur:
                tokens.append("".join(cur))
                cur = []
        else:
            cur.append(ch)
        i += 1
    if cur:
        tokens.append("".join(cur))
    return tokens


_CACHE: dict[str, re.Pattern[str]] = {}


def _compile(pattern: str) -> re.Pattern[str]:
    cached = _CACHE.get(pattern)
    if cached is not None:
        return cached
    pat = pattern
    dir_only = pat.endswith("/")
    body = pat.rstrip("/")
    anchored = "/" in body
    body = body.lstrip("/")
    segments = body.split("/") if body else []
    last_star = bool(segments) and segments[-1] == "*"
    out = ""
    i = 0
    while i < len(segments):
        seg = segments[i]
        last = i == len(segments) - 1
        if seg == "**":
            out += ".*" if last else "(?:[^/]+/)*"
        else:
            piece = ""
            for ch in seg:
                if ch == "*":
                    piece += "[^/]*"
                elif ch == "?":
                    piece += "[^/]"
                else:
                    piece += re.escape(ch)
            out += piece + ("" if last else "/")
        i += 1
    prefix = "" if anchored else "(?:.*/)?"
    if dir_only:
        # directory-only: must have something beneath the directory
        tail = "/.*"
    elif (segments and segments[-1] == "**") or last_star:
        tail = ""
    else:
        tail = "(?:/.*)?"
    regex = re.compile("^" + prefix + out + tail + "$", re.DOTALL)
    _CACHE[pattern] = regex
    return regex


def _matches(pattern: str, path: str) -> bool:
    path = path.lstrip("/")
    return bool(_compile(pattern).match(path))


def resolve_owner_rule(rules: list[Rule], path: str) -> Rule | None:
    """Return the winning (last matching, valid) rule for ``path``."""
    for rule in reversed(rules):
        if rule.invalid_owners:
            continue
        if rule.matches(path):
            return rule
    return None


def resolve_owners(rules: list[Rule], path: str) -> tuple[str, ...]:
    rule = resolve_owner_rule(rules, path)
    return rule.owners if rule else ()


def audit_codeowners(text: str, files: Iterable[str]) -> AuditReport:
    """Audit CODEOWNERS ``text`` against repository ``files``."""
    rules = parse_codeowners(text)
    paths = sorted({f.strip().lstrip("/") for f in files if f.strip()})
    counts: dict[str, int] = {}
    unowned: list[str] = []
    winners: set[int] = set()
    matched: set[int] = set()
    for path in paths:
        for idx, rule in enumerate(rules):
            if not rule.invalid_owners and rule.matches(path):
                matched.add(idx)
        win = resolve_owner_rule(rules, path)
        if win is None or not win.owners:
            unowned.append(path)
            if win is not None:
                winners.add(rules.index(win))
            continue
        winners.add(rules.index(win))
        for owner in dict.fromkeys(win.owners):
            counts[owner] = counts.get(owner, 0) + 1
    issues: list[Issue] = []
    invalid_rules: list[Rule] = []
    shadowed: list[Rule] = []
    for idx, rule in enumerate(rules):
        bad = rule.invalid_owners
        if bad:
            invalid_rules.append(rule)
            issues.append(Issue("invalid-owner", rule.line, rule.pattern, ", ".join(bad)))
        elif idx in matched and idx not in winners:
            shadowed.append(rule)
            issues.append(
                Issue("shadowed", rule.line, rule.pattern, "every matching file is claimed by a later rule")
            )
    total = len(paths)
    owned = total - len(unowned)
    pct = float(round(Fraction(owned * 100, total), 2)) if total else 100.0
    return AuditReport(
        total_files=total,
        owned_files=owned,
        coverage_percent=pct,
        owner_counts=tuple(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))),
        unowned=tuple(unowned),
        issues=tuple(issues),
        shadowed_rules=tuple(shadowed),
        invalid_owner_rules=tuple(invalid_rules),
    )
