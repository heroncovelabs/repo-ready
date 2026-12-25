"""GitHub CODEOWNERS parser, path matcher and unowned-file coverage auditor.

``parse_codeowners`` turns CODEOWNERS text into ordered :class:`Rule` objects
(comments and blank lines are skipped, ``#`` also starts an inline comment).
Matching follows gitignore-style semantics: a pattern containing a ``/`` other
than a trailing one, or starting with ``/``, is anchored to the repository
root; otherwise it matches at any depth.  ``*`` and ``?`` never cross a ``/``,
``**`` does, and a pattern naming a directory covers everything below it.
The last matching rule wins.  ``audit`` resolves owners for a file list and
reports unowned files, dead (never effective) rules, invalid owner handles and
deterministic per-owner counts.  Only the standard library is used.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

__all__ = [
    "AuditReport",
    "Rule",
    "audit",
    "is_valid_owner",
    "match_pattern",
    "parse_codeowners",
    "resolve_owners",
]

_USER = re.compile(r"^@[A-Za-z0-9](?:[A-Za-z0-9-]{0,38})$")
_TEAM = re.compile(
    r"^@[A-Za-z0-9](?:[A-Za-z0-9-]{0,38})/[A-Za-z0-9][A-Za-z0-9_.-]*$"
)
_EMAIL = re.compile(r"^[^@\s/]+@[^@\s/]+\.[^@\s/]+$")


def is_valid_owner(owner: str) -> bool:
    """Return True for ``@user``, ``@org/team`` or an email address."""
    if "--" in owner:
        return False
    return bool(_USER.match(owner) or _TEAM.match(owner) or _EMAIL.match(owner))


@dataclass(frozen=True)
class Rule:
    line: int
    pattern: str
    owners: tuple[str, ...]
    regex: re.Pattern = field(compare=False, repr=False)
    dir_only: bool = False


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


def _compile(pattern: str) -> tuple[re.Pattern, bool]:
    dir_only = pattern.endswith("/")
    body = pattern.rstrip("/")
    anchored = body.startswith("/") or "/" in body
    body = body.lstrip("/")
    i, n = 0, len(body)
    parts: list[str] = []
    while i < n:
        c = body[i]
        if c == "*":
            if body.startswith("**", i):
                j = i
                while j < n and body[j] == "*":
                    j += 1
                if body.startswith("/", j) and (i == 0 or body[i - 1] == "/"):
                    parts.append("(?:.*/)?")
                    i = j + 1
                else:
                    parts.append(".*")
                    i = j
                continue
            parts.append("[^/]*")
        elif c == "?":
            parts.append("[^/]")
        elif c == "\\" and i + 1 < n:
            i += 1
            parts.append(re.escape(body[i]))
        else:
            parts.append(re.escape(c))
        i += 1
    prefix = "" if anchored else "(?:.*/)?"
    return re.compile("^" + prefix + "".join(parts) + "$"), dir_only


def parse_codeowners(text: str) -> list[Rule]:
    """Parse CODEOWNERS text into rules, in file order."""
    rules: list[Rule] = []
    for number, raw in enumerate(text.splitlines(), start=1):
        content = _strip_comment(raw)
        if not content:
            continue
        tokens = content.split()
        regex, dir_only = _compile(tokens[0])
        rules.append(Rule(number, tokens[0], tuple(tokens[1:]), regex, dir_only))
    return rules


def _normalize(path: str) -> str:
    return path.replace("\\", "/").lstrip("/")


def _matches(rule: Rule, path: str) -> bool:
    parts = path.split("/")
    for end in range(1, len(parts) + 1):
        is_file = end == len(parts)
        if is_file and rule.dir_only:
            continue
        if rule.regex.match("/".join(parts[:end])):
            return True
    return False


def match_pattern(pattern: str, path: str) -> bool:
    """Return True if a single CODEOWNERS pattern matches ``path``."""
    regex, dir_only = _compile(pattern)
    return _matches(Rule(0, pattern, (), regex, dir_only), _normalize(path))


def _winner(rules: list[Rule], path: str) -> Rule | None:
    for rule in reversed(rules):
        if _matches(rule, path):
            return rule
    return None


def resolve_owners(rules: list[Rule], path: str) -> tuple[str, ...]:
    """Owners of ``path`` (last matching rule wins); empty if unowned."""
    winner = _winner(rules, _normalize(path))
    return winner.owners if winner else ()


@dataclass(frozen=True)
class AuditReport:
    total_files: int
    owned_files: int
    coverage_percent: float
    owners_by_file: dict[str, tuple[str, ...]]
    unowned: list[str]
    dead_rules: list[Rule]
    invalid_owners: list[tuple[int, str]]
    owner_counts: dict[str, int]


def audit(rules: list[Rule], files: list[str]) -> AuditReport:
    """Audit ``rules`` against a repository file list."""
    paths = sorted({_normalize(f) for f in files})
    owners_by_file: dict[str, tuple[str, ...]] = {}
    unowned: list[str] = []
    counts: dict[str, int] = {}
    winners: set[int] = set()
    for path in paths:
        rule = _winner(rules, path)
        owners = rule.owners if rule else ()
        if rule is not None:
            winners.add(id(rule))
        owners_by_file[path] = owners
        if not owners:
            unowned.append(path)
        for owner in dict.fromkeys(owners):
            counts[owner] = counts.get(owner, 0) + 1
    dead = [r for r in rules if id(r) not in winners]
    invalid = [
        (r.line, o) for r in rules for o in r.owners if not is_valid_owner(o)
    ]
    total = len(paths)
    owned = total - len(unowned)
    coverage = round(100.0 * owned / total, 2) if total else 100.0
    return AuditReport(
        total_files=total,
        owned_files=owned,
        coverage_percent=coverage,
        owners_by_file=owners_by_file,
        unowned=unowned,
        dead_rules=dead,
        invalid_owners=invalid,
        owner_counts=dict(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))),
    )
