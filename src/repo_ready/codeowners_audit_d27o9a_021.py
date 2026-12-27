"""CODEOWNERS parser, path matcher and unowned-file coverage auditor."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Tuple

_USER = re.compile(r"^@[A-Za-z0-9](?:[A-Za-z0-9-]{0,38})$")
_TEAM = re.compile(r"^@[A-Za-z0-9](?:[A-Za-z0-9-]{0,38})/[A-Za-z0-9_.-]+$")
_EMAIL = re.compile(r"^[^@\s/]+@[^@\s/]+\.[^@\s/]+$")


@dataclass(frozen=True)
class Rule:
    line: int
    pattern: str
    owners: Tuple[str, ...]
    regex: "re.Pattern[str]" = field(compare=False, repr=False)


@dataclass(frozen=True)
class AuditReport:
    owner_counts: Dict[str, int]
    unowned: List[str]
    dead_rules: List[int]  # lines of rules that match files but never win
    unused_rules: List[int]  # lines of rules that match no file
    invalid_owners: List[Tuple[int, str]]
    total_files: int
    owned_files: int
    coverage_percent: float


def is_valid_owner(owner: str) -> bool:
    return bool(_USER.match(owner) or _TEAM.match(owner) or _EMAIL.match(owner))


def _strip_comment(line: str) -> str:
    line = line.strip()
    if line.startswith("#"):
        return ""
    m = re.search(r"\s#", line)
    return line[: m.start()].strip() if m else line


def compile_pattern(pattern: str) -> "re.Pattern[str]":
    """Compile a CODEOWNERS pattern to a regex over '/'-separated paths."""
    if not pattern:
        raise ValueError("empty pattern")
    dir_only = pattern.endswith("/")
    body = pattern.rstrip("/")
    anchored = body.startswith("/") or "/" in body
    body = body.lstrip("/")
    if not body:
        # pattern "/" matches everything
        return re.compile(r"^.*$")
    out = []
    i = 0
    n = len(body)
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
        else:
            out.append(re.escape(c))
        i += 1
    prefix = "" if anchored else "(?:.*/)?"
    if dir_only:
        suffix = "/.*"
    elif body.endswith("/*"):
        suffix = ""  # GitHub: "docs/*" matches direct children only
    else:
        suffix = "(?:/.*)?"
    return re.compile("^" + prefix + "".join(out) + suffix + "$", re.DOTALL)


def parse_codeowners(text: str) -> List[Rule]:
    rules: List[Rule] = []
    for no, raw in enumerate(text.splitlines(), 1):
        line = _strip_comment(raw)
        if not line:
            continue
        parts = line.split()
        rules.append(
            Rule(no, parts[0], tuple(parts[1:]), compile_pattern(parts[0]))
        )
    return rules


def _norm(path: str) -> str:
    p = path.strip().replace("\\", "/")
    while p.startswith("./"):
        p = p[2:]
    return p.lstrip("/")


def match_rule(rule: Rule, path: str) -> bool:
    return bool(rule.regex.match(_norm(path)))


def find_rule(rules: List[Rule], path: str) -> Optional[Rule]:
    """Last matching rule wins."""
    for rule in reversed(rules):
        if match_rule(rule, path):
            return rule
    return None


def resolve_owners(rules: List[Rule], path: str) -> Tuple[str, ...]:
    rule = find_rule(rules, path)
    return rule.owners if rule else ()


def audit(text: str, files: Iterable[str]) -> AuditReport:
    rules = parse_codeowners(text)
    paths = sorted({_norm(f) for f in files if _norm(f)})
    counts: Dict[str, int] = {}
    unowned: List[str] = []
    matched = set()
    won = set()
    for p in paths:
        for r in rules:
            if match_rule(r, p):
                matched.add(r.line)
        win = find_rule(rules, p)
        if win is not None:
            won.add(win.line)
        if win is None or not win.owners:
            unowned.append(p)
            continue
        for o in sorted(set(win.owners)):
            counts[o] = counts.get(o, 0) + 1
    invalid = [
        (r.line, o) for r in rules for o in r.owners if not is_valid_owner(o)
    ]
    total = len(paths)
    owned = total - len(unowned)
    pct = round(100.0 * owned / total, 2) if total else 100.0
    return AuditReport(
        owner_counts=dict(sorted(counts.items())),
        unowned=unowned,
        dead_rules=[r.line for r in rules if r.line in matched and r.line not in won],
        unused_rules=[r.line for r in rules if r.line not in matched],
        invalid_owners=invalid,
        total_files=total,
        owned_files=owned,
        coverage_percent=pct,
    )
