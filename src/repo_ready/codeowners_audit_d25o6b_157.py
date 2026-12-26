"""CODEOWNERS parser, path matcher and unowned-file coverage auditor."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from functools import lru_cache

_USER_RE = re.compile(r"^@[A-Za-z0-9](?:[A-Za-z0-9-]{0,38})$")
_TEAM_RE = re.compile(
    r"^@[A-Za-z0-9](?:[A-Za-z0-9-]{0,38})/[A-Za-z0-9][A-Za-z0-9_.-]*$"
)
_EMAIL_RE = re.compile(r"^[^@\s/]+@[^@\s/]+\.[^@\s/]+$")


def is_valid_owner(owner: str) -> bool:
    """Return True for @user, @org/team or email owner handles."""
    return bool(
        _USER_RE.match(owner) or _TEAM_RE.match(owner) or _EMAIL_RE.match(owner)
    )


@dataclass(frozen=True)
class Rule:
    pattern: str
    owners: tuple[str, ...]
    line: int


@dataclass
class AuditReport:
    total_files: int = 0
    owned_files: int = 0
    unowned: list[str] = field(default_factory=list)
    owner_counts: dict[str, int] = field(default_factory=dict)
    file_owners: dict[str, tuple[str, ...]] = field(default_factory=dict)
    dead_rules: list[Rule] = field(default_factory=list)
    unmatched_rules: list[Rule] = field(default_factory=list)
    invalid_owners: list[tuple[int, str]] = field(default_factory=list)
    coverage_percent: float = 100.0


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


def parse_codeowners(text: str) -> list[Rule]:
    """Parse CODEOWNERS text; blank lines and comments are skipped."""
    rules: list[Rule] = []
    for lineno, raw in enumerate(text.splitlines(), start=1):
        line = _strip_comment(raw)
        if not line:
            continue
        parts = line.split()
        rules.append(Rule(parts[0], tuple(parts[1:]), lineno))
    return rules


@lru_cache(maxsize=1024)
def _compile(pattern: str) -> re.Pattern[str]:
    pat = pattern
    dir_only = pat.endswith("/")
    pat = pat.rstrip("/")
    anchored = pat.startswith("/") or "/" in pat
    pat = pat.lstrip("/")
    i, n = 0, len(pat)
    out: list[str] = []
    while i < n:
        c = pat[i]
        if c == "*":
            if pat.startswith("**", i):
                j = i + 2
                if pat[i : j + 1] == "**/" and (i == 0 or pat[i - 1] == "/"):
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
            out.append(re.escape(pat[i]))
        else:
            out.append(re.escape(c))
        i += 1
    body = "".join(out)
    prefix = "" if anchored else "(?:.*/)?"
    # Matches the entry itself (unless dir_only) or anything beneath it.
    tail = "/.*" if dir_only else "(?:/.*)?"
    return re.compile("^" + prefix + body + tail + "$", re.DOTALL)


def matches(pattern: str, path: str) -> bool:
    """Return True if a CODEOWNERS pattern matches the repo-relative path."""
    return bool(_compile(pattern).match(path.lstrip("/")))


def match_rule(rules: list[Rule], path: str) -> Rule | None:
    """Return the winning rule (last match wins) or None."""
    for rule in reversed(rules):
        if matches(rule.pattern, path):
            return rule
    return None


def resolve_owners(rules: list[Rule], path: str) -> tuple[str, ...]:
    """Effective owners of ``path``; empty tuple when unowned."""
    rule = match_rule(rules, path)
    return rule.owners if rule else ()


def audit(rules: list[Rule], files: list[str]) -> AuditReport:
    """Audit coverage of ``files`` against ``rules`` deterministically."""
    report = AuditReport()
    paths = sorted({f.lstrip("/") for f in files})
    report.total_files = len(paths)
    winners: set[int] = set()
    matched: set[int] = set()
    counts: dict[str, int] = {}
    for path in paths:
        win = None
        for idx in range(len(rules) - 1, -1, -1):
            if matches(rules[idx].pattern, path):
                matched.add(idx)
                if win is None:
                    win = idx
        if win is None:
            owners: tuple[str, ...] = ()
        else:
            winners.add(win)
            owners = rules[win].owners
        report.file_owners[path] = owners
        if owners:
            report.owned_files += 1
            for o in dict.fromkeys(owners):
                counts[o] = counts.get(o, 0) + 1
        else:
            report.unowned.append(path)
    report.owner_counts = dict(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])))
    for idx, rule in enumerate(rules):
        if idx not in matched:
            report.unmatched_rules.append(rule)
        elif idx not in winners:
            report.dead_rules.append(rule)
        for o in rule.owners:
            if not is_valid_owner(o):
                report.invalid_owners.append((rule.line, o))
    if report.total_files:
        report.coverage_percent = round(
            100.0 * report.owned_files / report.total_files, 2
        )
    return report


def audit_text(text: str, files: list[str]) -> AuditReport:
    return audit(parse_codeowners(text), files)
