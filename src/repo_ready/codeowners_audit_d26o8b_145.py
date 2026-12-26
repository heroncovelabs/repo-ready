"""CODEOWNERS parser, path matcher and coverage auditor."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

_USER_RE = re.compile(r"^@[A-Za-z0-9](?:[A-Za-z0-9-]{0,38})$")
_TEAM_RE = re.compile(r"^@[A-Za-z0-9](?:[A-Za-z0-9-]{0,38})/[A-Za-z0-9._-]+$")
_EMAIL_RE = re.compile(r"^[^@\s/]+@[^@\s/]+\.[^@\s/]+$")


@dataclass(frozen=True)
class Rule:
    line: int
    pattern: str
    owners: Tuple[str, ...]
    regex: "re.Pattern[str]" = field(compare=False, repr=False)

    def matches(self, path: str) -> bool:
        return self.regex.match(_norm(path)) is not None


@dataclass(frozen=True)
class AuditReport:
    owners_by_file: Dict[str, Tuple[str, ...]]
    rule_by_file: Dict[str, Optional[int]]
    unowned: List[str]
    dead_rules: List[Rule]
    invalid_owners: List[Tuple[int, str]]
    owner_counts: Dict[str, int]
    total_files: int
    owned_files: int
    coverage_percent: float


def _norm(path: str) -> str:
    path = path.replace("\\", "/")
    while path.startswith("./"):
        path = path[2:]
    return path.lstrip("/")


def is_valid_owner(owner: str) -> bool:
    """True for @user, @org/team or email owners."""
    return bool(
        _USER_RE.match(owner) or _TEAM_RE.match(owner) or _EMAIL_RE.match(owner)
    )


def _glob_to_regex(pattern: str) -> "re.Pattern[str]":
    anchored = pattern.startswith("/")
    body = pattern.lstrip("/")
    dir_only = body.endswith("/")
    body = body.rstrip("/")
    if "/" in body:
        anchored = True
    out: List[str] = []
    i, n = 0, len(body)
    while i < n:
        c = body[i]
        if c == "*":
            if body.startswith("**", i):
                j = i + 2
                if body.startswith("/", j) and (i == 0 or body[i - 1] == "/"):
                    out.append("(?:.*/)?")
                    i = j + 1
                    continue
                out.append(".*")
                i = j
                continue
            out.append("[^/]*")
        elif c == "?":
            out.append("[^/]")
        elif c == "\\" and i + 1 < n:
            i += 1
            out.append(re.escape(body[i]))
        else:
            out.append(re.escape(c))
        i += 1
    core = "".join(out)
    prefix = "" if anchored else "(?:.*/)?"
    suffix = "/.*" if dir_only else "(?:/.*)?"
    return re.compile(prefix + core + suffix + r"\Z", re.DOTALL)


def _strip_comment(line: str) -> str:
    out = []
    i = 0
    while i < len(line):
        c = line[i]
        if c == "\\" and i + 1 < len(line):
            out.append(line[i : i + 2])
            i += 2
            continue
        if c == "#":
            break
        out.append(c)
        i += 1
    return "".join(out)


def parse_codeowners(text: str) -> List[Rule]:
    """Parse CODEOWNERS text into rules (file order, 1-based line numbers).

    Blank lines, comments and section headers are skipped. A pattern with no
    owners is kept with an empty owner tuple (it un-owns matching files).
    """
    rules: List[Rule] = []
    for lineno, raw in enumerate(text.splitlines(), 1):
        line = _strip_comment(raw).strip()
        if not line or line.startswith("[") or line.startswith("^["):
            continue
        parts = line.split()
        rules.append(
            Rule(lineno, parts[0], tuple(parts[1:]), _glob_to_regex(parts[0]))
        )
    return rules


def matching_rule(rules: Sequence[Rule], path: str) -> Optional[Rule]:
    for rule in reversed(rules):
        if rule.matches(path):
            return rule
    return None


def resolve_owners(rules: Sequence[Rule], path: str) -> Tuple[str, ...]:
    """Owners of ``path``: the last matching rule wins."""
    rule = matching_rule(rules, path)
    return rule.owners if rule else ()


def audit(rules_or_text, files: Iterable[str]) -> AuditReport:
    """Audit CODEOWNERS coverage over ``files``."""
    rules = (
        parse_codeowners(rules_or_text)
        if isinstance(rules_or_text, str)
        else list(rules_or_text)
    )
    paths = sorted({_norm(f) for f in files if _norm(f)})
    owners_by_file: Dict[str, Tuple[str, ...]] = {}
    rule_by_file: Dict[str, Optional[int]] = {}
    counts: Dict[str, int] = {}
    used = set()
    unowned: List[str] = []
    for p in paths:
        rule = matching_rule(rules, p)
        owners = rule.owners if rule else ()
        owners_by_file[p] = owners
        rule_by_file[p] = rule.line if rule else None
        if rule:
            used.add(rule.line)
        if owners:
            for o in dict.fromkeys(owners):
                counts[o] = counts.get(o, 0) + 1
        else:
            unowned.append(p)
    dead = [r for r in rules if r.line not in used]
    invalid = [
        (r.line, o) for r in rules for o in r.owners if not is_valid_owner(o)
    ]
    total = len(paths)
    owned = total - len(unowned)
    pct = round(100.0 * owned / total, 2) if total else 100.0
    return AuditReport(
        owners_by_file=owners_by_file,
        rule_by_file=rule_by_file,
        unowned=unowned,
        dead_rules=dead,
        invalid_owners=invalid,
        owner_counts=dict(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))),
        total_files=total,
        owned_files=owned,
        coverage_percent=pct,
    )
