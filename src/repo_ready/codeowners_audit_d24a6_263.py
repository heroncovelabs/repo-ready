"""GitHub CODEOWNERS parser, path matcher and unowned-file coverage auditor.

``parse_codeowners`` turns CODEOWNERS text into ordered :class:`Rule` objects
(comments and blank lines are skipped, ``#`` starts a trailing comment).
``audit`` resolves the effective owners of every file in a list using GitHub's
last-match-wins precedence and reports unowned files, shadowed rules (rules
that match files but never win), rules matching nothing, invalid owner handles,
deterministic per-owner file counts and the coverage percentage.

Pattern semantics follow gitignore: a pattern containing a slash before its
last character is anchored to the repository root, otherwise it matches at any
depth; a trailing slash restricts it to directories; ``*`` and ``?`` do not
cross ``/`` while ``**`` does; a pattern that matches a directory covers
everything below it.  Only the standard library is used.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterable

__all__ = [
    "AuditReport",
    "Rule",
    "audit",
    "is_valid_owner",
    "parse_codeowners",
    "pattern_to_regex",
    "resolve_owners",
]

_USER_RE = re.compile(r"^@[A-Za-z0-9](?:[A-Za-z0-9-]{0,38})$")
_TEAM_RE = re.compile(r"^@[A-Za-z0-9](?:[A-Za-z0-9-]{0,38})/[A-Za-z0-9_.-]+$")
_EMAIL_RE = re.compile(r"^[^@\s/]+@[^@\s/]+\.[^@\s/]+$")


def is_valid_owner(owner: str) -> bool:
    """True for ``@user``, ``@org/team`` and ``user@example.com`` handles."""
    return bool(_USER_RE.match(owner) or _TEAM_RE.match(owner) or _EMAIL_RE.match(owner))


def pattern_to_regex(pattern: str) -> re.Pattern[str]:
    """Compile a CODEOWNERS pattern to a regex matched against a file path."""
    dir_only = pattern.endswith("/")
    body = pattern.rstrip("/")
    anchored = body.startswith("/") or "/" in body
    body = body.lstrip("/")
    out: list[str] = []
    i = 0
    n = len(body)
    while i < n:
        c = body[i]
        if c == "*":
            if body.startswith("**", i):
                j = i + 2
                if body.startswith("/", j) and (i == 0 or body[i - 1] == "/"):
                    out.append("(?:.*/)?")  # "**/" matches zero or more dirs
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
    # Matching a directory covers everything beneath it.
    suffix = "/.*" if dir_only else "(?:/.*)?"
    return re.compile("^" + prefix + "".join(out) + suffix + "$", re.DOTALL)


def _norm(path: str) -> str:
    return path.replace("\\", "/").lstrip("/")


@dataclass(frozen=True)
class Rule:
    pattern: str
    owners: tuple[str, ...]
    line: int
    regex: re.Pattern[str] = field(compare=False, repr=False)

    def matches(self, path: str) -> bool:
        return bool(self.regex.match(_norm(path)))


def _strip_comment(line: str) -> str:
    out: list[str] = []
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
    return "".join(out)


def parse_codeowners(text: str) -> list[Rule]:
    """Parse CODEOWNERS text into rules in file order."""
    rules: list[Rule] = []
    for lineno, raw in enumerate(text.splitlines(), start=1):
        line = _strip_comment(raw).strip()
        if not line:
            continue
        parts = line.split()
        pattern, owners = parts[0], tuple(parts[1:])
        rules.append(Rule(pattern, owners, lineno, pattern_to_regex(pattern)))
    return rules


def resolve_owners(rules: Iterable[Rule], path: str) -> tuple[tuple[str, ...], Rule | None]:
    """Return ``(owners, winning_rule)``; the last matching rule wins."""
    winner: Rule | None = None
    for rule in rules:
        if rule.matches(path):
            winner = rule
    if winner is None:
        return (), None
    return winner.owners, winner


@dataclass(frozen=True)
class AuditReport:
    total_files: int
    owned_files: int
    unowned_files: tuple[str, ...]
    owner_counts: tuple[tuple[str, int], ...]
    coverage_percent: float
    shadowed_rules: tuple[Rule, ...]
    unmatched_rules: tuple[Rule, ...]
    invalid_owners: tuple[tuple[int, str], ...]
    file_owners: tuple[tuple[str, tuple[str, ...]], ...]

    @property
    def dead_rules(self) -> tuple[Rule, ...]:
        return tuple(sorted(self.shadowed_rules + self.unmatched_rules, key=lambda r: r.line))


def audit(codeowners_text: str, files: Iterable[str]) -> AuditReport:
    """Audit ``files`` against CODEOWNERS text."""
    rules = parse_codeowners(codeowners_text)
    paths = sorted({_norm(f) for f in files if _norm(f)})
    matched: set[int] = set()
    won: set[int] = set()
    counts: dict[str, int] = {}
    unowned: list[str] = []
    file_owners: list[tuple[str, tuple[str, ...]]] = []
    for path in paths:
        winner: int | None = None
        for idx, rule in enumerate(rules):
            if rule.matches(path):
                matched.add(idx)
                winner = idx
        owners: tuple[str, ...] = ()
        if winner is not None:
            won.add(winner)
            owners = rules[winner].owners
        file_owners.append((path, owners))
        if owners:
            for o in dict.fromkeys(owners):
                counts[o] = counts.get(o, 0) + 1
        else:
            unowned.append(path)
    shadowed = tuple(r for i, r in enumerate(rules) if i in matched and i not in won)
    unmatched = tuple(r for i, r in enumerate(rules) if i not in matched)
    invalid = tuple((r.line, o) for r in rules for o in r.owners if not is_valid_owner(o))
    total = len(paths)
    owned = total - len(unowned)
    coverage = round(100.0 * owned / total, 2) if total else 100.0
    return AuditReport(
        total_files=total,
        owned_files=owned,
        unowned_files=tuple(unowned),
        owner_counts=tuple(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))),
        coverage_percent=coverage,
        shadowed_rules=shadowed,
        unmatched_rules=unmatched,
        invalid_owners=invalid,
        file_owners=tuple(file_owners),
    )
