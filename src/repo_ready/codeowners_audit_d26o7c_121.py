"""CODEOWNERS parser, path matcher and unowned-file coverage auditor."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

_USER_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9])*$")
_TEAM_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9])*/[A-Za-z0-9][A-Za-z0-9_.-]*$")
_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+$")


def is_valid_owner(owner: str) -> bool:
    """Return True for @user, @org/team or email owner handles."""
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
        return _compile(self.pattern).match(_norm(path)) is not None


@dataclass
class AuditReport:
    owners_by_path: dict[str, tuple[str, ...]] = field(default_factory=dict)
    unowned: list[str] = field(default_factory=list)
    dead_rules: list[Rule] = field(default_factory=list)
    invalid_owners: list[tuple[int, str]] = field(default_factory=list)
    owner_counts: dict[str, int] = field(default_factory=dict)
    total_files: int = 0
    owned_files: int = 0
    coverage_percent: float = 0.0


def _norm(path: str) -> str:
    return path.strip().lstrip("/")


_CACHE: dict[str, re.Pattern[str]] = {}


def _compile(pattern: str) -> re.Pattern[str]:
    cached = _CACHE.get(pattern)
    if cached is not None:
        return cached
    pat = pattern
    dir_only = pat.endswith("/")
    body = pat.rstrip("/")
    anchored = body.startswith("/") or "/" in body
    body = body.lstrip("/")
    segments = body.split("/")
    out: list[str] = []
    for i, seg in enumerate(segments):
        last = i == len(segments) - 1
        if seg == "**":
            out.append(".*" if last else "(?:.*/)?")
            continue
        piece = ""
        j = 0
        while j < len(seg):
            c = seg[j]
            if c == "*":
                while j + 1 < len(seg) and seg[j + 1] == "*":
                    j += 1
                piece += "[^/]*"
            elif c == "?":
                piece += "[^/]"
            else:
                piece += re.escape(c)
            j += 1
        out.append(piece + ("" if last else "/"))
    rx = "".join(out)
    if not anchored:
        rx = "(?:.*/)?" + rx
    last_seg = segments[-1]
    if last_seg in ("**", "*") and not dir_only:
        tail = ""
    else:
        tail = "/.*" if dir_only else "(?:/.*)?"
    compiled = re.compile("^" + rx + tail + "$", re.S)
    _CACHE[pattern] = compiled
    return compiled


def parse_codeowners(text: str) -> list[Rule]:
    """Parse CODEOWNERS text; comments (full-line and trailing) are dropped."""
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
        rules.append(Rule(no, tokens[0], tuple(tokens[1:])))
    return rules


def _winner(rules: list[Rule], path: str) -> Rule | None:
    for rule in reversed(rules):
        if rule.invalid_owners:
            continue
        if rule.matches(path):
            return rule
    return None


def resolve_owners(rules: list[Rule], path: str) -> tuple[str, ...]:
    """Last matching valid rule wins; no match means no owners."""
    rule = _winner(rules, path)
    return rule.owners if rule else ()


def audit_codeowners(text: str, files: list[str]) -> AuditReport:
    rules = parse_codeowners(text)
    paths = sorted({_norm(f) for f in files if _norm(f)})
    rep = AuditReport()
    won: set[int] = set()
    matched: set[int] = set()
    counts: dict[str, int] = {}
    for p in paths:
        for idx, r in enumerate(rules):
            if not r.invalid_owners and r.matches(p):
                matched.add(idx)
        w = _winner(rules, p)
        if w is not None:
            won.add(w.line)
        owners = w.owners if w else ()
        rep.owners_by_path[p] = owners
        if owners:
            for o in sorted(set(owners)):
                counts[o] = counts.get(o, 0) + 1
        else:
            rep.unowned.append(p)
    for idx, r in enumerate(rules):
        for o in r.invalid_owners:
            rep.invalid_owners.append((r.line, o))
        if r.invalid_owners:
            continue
        dup = any(later.pattern == r.pattern and not later.invalid_owners
                  for later in rules[idx + 1:])
        if dup or (idx in matched and r.line not in won):
            rep.dead_rules.append(r)
    rep.owner_counts = dict(sorted(counts.items()))
    rep.total_files = len(paths)
    rep.owned_files = len(paths) - len(rep.unowned)
    rep.coverage_percent = (
        round(100.0 * rep.owned_files / rep.total_files, 2) if paths else 0.0
    )
    return rep
