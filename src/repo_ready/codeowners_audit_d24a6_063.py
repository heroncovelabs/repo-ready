"""GitHub CODEOWNERS parser, path matcher and unowned-file coverage auditor.

``parse_codeowners`` turns file text into ordered :class:`Rule` objects
(comments and blank lines skipped, ``\\#`` escapes a leading hash).  Matching
follows gitignore-style semantics: a pattern containing a ``/`` before its
last character is anchored to the repository root, otherwise it matches at any
depth; a trailing ``/`` restricts it to directories (everything beneath);
``*`` and ``?`` do not cross ``/`` while ``**`` does.  The last matching rule
wins, and a matching rule without owners leaves the file unowned.

``audit`` resolves owners for a file list and reports unowned files, dead
(never effective) rules, invalid owner handles, deterministic per-owner counts
and coverage percentage.  Only the standard library is used.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

__all__ = [
    "AuditReport",
    "DeadRule",
    "InvalidOwner",
    "Rule",
    "audit",
    "is_valid_owner",
    "match_pattern",
    "parse_codeowners",
    "resolve_owners",
]

_USER_RE = re.compile(r"^@[A-Za-z0-9](?:[A-Za-z0-9-]{0,38})$")
_TEAM_RE = re.compile(r"^@[A-Za-z0-9](?:[A-Za-z0-9-]{0,38})/[A-Za-z0-9_.-]+$")
_EMAIL_RE = re.compile(r"^[^@\s/]+@[^@\s/]+\.[^@\s/]+$")


def is_valid_owner(owner: str) -> bool:
    """Return True for ``@user``, ``@org/team`` or an email address."""
    return bool(
        _USER_RE.match(owner) or _TEAM_RE.match(owner) or _EMAIL_RE.match(owner)
    )


@dataclass(frozen=True)
class Rule:
    pattern: str
    owners: tuple[str, ...]
    line: int
    regex: re.Pattern[str] = field(compare=False, repr=False, default=None)  # type: ignore[assignment]


@dataclass(frozen=True)
class DeadRule:
    rule: Rule
    reason: str  # "shadowed" or "unmatched"


@dataclass(frozen=True)
class InvalidOwner:
    line: int
    pattern: str
    owner: str


@dataclass(frozen=True)
class AuditReport:
    total_files: int
    owned_files: int
    unowned: tuple[str, ...]
    dead_rules: tuple[DeadRule, ...]
    invalid_owners: tuple[InvalidOwner, ...]
    owner_counts: tuple[tuple[str, int], ...]
    coverage_percent: float
    assignments: tuple[tuple[str, tuple[str, ...]], ...]


def _translate(pattern: str) -> re.Pattern[str]:
    directory_only = pattern.endswith("/")
    body = pattern.rstrip("/") if directory_only else pattern
    anchored = "/" in body
    body = body.lstrip("/")
    out: list[str] = []
    i, n = 0, len(body)
    while i < n:
        c = body[i]
        if c == "\\" and i + 1 < n:
            out.append(re.escape(body[i + 1]))
            i += 2
        elif c == "*":
            if body.startswith("**", i):
                j = i + 2
                if body.startswith("/", j) and (i == 0 or body[i - 1] == "/"):
                    out.append("(?:.*/)?")
                    i = j + 1
                else:
                    out.append(".*")
                    i = j
            else:
                out.append("[^/]*")
                i += 1
        elif c == "?":
            out.append("[^/]")
            i += 1
        else:
            out.append(re.escape(c))
            i += 1
    core = "".join(out)
    prefix = "" if anchored else "(?:.*/)?"
    # Directory-only patterns need something beneath; others match the path
    # itself or anything beneath a matched directory.
    suffix = "/.*" if directory_only else "(?:/.*)?"
    return re.compile("^" + prefix + core + suffix + "$", re.DOTALL)


def _norm(path: str) -> str:
    path = path.replace("\\", "/")
    while path.startswith("./"):
        path = path[2:]
    return path.lstrip("/")


def match_pattern(pattern: str, path: str) -> bool:
    """Return True when a CODEOWNERS ``pattern`` matches repo-relative ``path``."""
    return bool(_translate(pattern).match(_norm(path)))


def _split(line: str) -> list[str]:
    tokens: list[str] = []
    cur: list[str] = []
    i = 0
    while i < len(line):
        c = line[i]
        if c == "\\" and i + 1 < len(line):
            cur.append(c + line[i + 1])
            i += 2
            continue
        if c == "#":
            break
        if c in " \t":
            if cur:
                tokens.append("".join(cur))
                cur = []
        else:
            cur.append(c)
        i += 1
    if cur:
        tokens.append("".join(cur))
    return tokens


def parse_codeowners(text: str) -> list[Rule]:
    """Parse CODEOWNERS text into rules in file order."""
    rules: list[Rule] = []
    for lineno, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        tokens = _split(line)
        if not tokens:
            continue
        pattern = tokens[0]
        if pattern.startswith("\\#"):
            pattern = pattern[1:]
        rules.append(Rule(pattern, tuple(tokens[1:]), lineno, _translate(pattern)))
    return rules


def _last_match(rules: list[Rule], path: str) -> int | None:
    for idx in range(len(rules) - 1, -1, -1):
        if rules[idx].regex.match(path):
            return idx
    return None


def resolve_owners(rules: list[Rule], path: str) -> tuple[str, ...]:
    """Owners of ``path`` under last-match-wins; empty when unowned."""
    idx = _last_match(rules, _norm(path))
    return rules[idx].owners if idx is not None else ()


def audit(codeowners_text: str, files: list[str]) -> AuditReport:
    """Audit CODEOWNERS text against a repository file list."""
    rules = parse_codeowners(codeowners_text)
    paths = sorted({_norm(f) for f in files if _norm(f)})
    effective: set[int] = set()
    matched: set[int] = set()
    unowned: list[str] = []
    assignments: list[tuple[str, tuple[str, ...]]] = []
    counts: dict[str, int] = {}
    for path in paths:
        for idx, rule in enumerate(rules):
            if rule.regex.match(path):
                matched.add(idx)
        idx = _last_match(rules, path)
        owners: tuple[str, ...] = ()
        if idx is not None:
            effective.add(idx)
            owners = rules[idx].owners
        assignments.append((path, owners))
        if owners:
            for o in dict.fromkeys(owners):
                counts[o] = counts.get(o, 0) + 1
        else:
            unowned.append(path)
    dead: list[DeadRule] = []
    for idx, rule in enumerate(rules):
        if idx in effective:
            continue
        dead.append(DeadRule(rule, "shadowed" if idx in matched else "unmatched"))
    invalid = tuple(
        InvalidOwner(r.line, r.pattern, o)
        for r in rules
        for o in r.owners
        if not is_valid_owner(o)
    )
    total = len(paths)
    owned = total - len(unowned)
    coverage = round(100.0 * owned / total, 2) if total else 100.0
    return AuditReport(
        total_files=total,
        owned_files=owned,
        unowned=tuple(unowned),
        dead_rules=tuple(dead),
        invalid_owners=invalid,
        owner_counts=tuple(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))),
        coverage_percent=coverage,
        assignments=tuple(assignments),
    )
