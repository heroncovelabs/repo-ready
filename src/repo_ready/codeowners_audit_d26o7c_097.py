"""GitHub CODEOWNERS parser, path matcher and coverage auditor.

``parse_codeowners`` turns CODEOWNERS text into :class:`Rule` objects,
``owners_for`` resolves the effective owners of one path (last matching rule
wins) and ``audit_codeowners`` produces a deterministic, JSON-serializable
report over a list of repository files: unowned files, dead rules, invalid
owner handles, per-owner file counts and coverage percentage.

Pattern semantics follow gitignore as used by GitHub:

- ``#`` starts a comment (full line or after the owners);
- a pattern with a leading or inner ``/`` is anchored to the repository root,
  otherwise it matches at any depth;
- a trailing ``/`` matches directories only (everything beneath them);
- ``*`` and ``?`` do not cross ``/``; ``**`` does;
- a pattern that matches a directory also matches everything inside it.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Iterable

__all__ = ["Rule", "parse_codeowners", "owners_for", "audit_codeowners"]

_USER = re.compile(r"^@[A-Za-z0-9](?:[A-Za-z0-9-]{0,38})$")
_TEAM = re.compile(r"^@[A-Za-z0-9][A-Za-z0-9-]{0,38}/[A-Za-z0-9_.-]+$")
_EMAIL = re.compile(r"^[^@\s/]+@[^@\s/]+\.[^@\s/]+$")


def is_valid_owner(owner: str) -> bool:
    """Return True for ``@user``, ``@org/team`` or an e-mail address."""
    return bool(_USER.match(owner) or _TEAM.match(owner) or _EMAIL.match(owner))


@dataclass(frozen=True)
class Rule:
    pattern: str
    owners: tuple[str, ...]
    line: int
    regex: "re.Pattern[str]"

    def matches(self, path: str) -> bool:
        return bool(self.regex.match(_norm(path)))


def _norm(path: str) -> str:
    path = path.replace("\\", "/")
    while path.startswith("./"):
        path = path[2:]
    return path.lstrip("/")


def _compile(pattern: str) -> "re.Pattern[str]":
    dir_only = pattern.endswith("/")
    body = pattern.rstrip("/")
    anchored = body.startswith("/") or "/" in body
    body = body.lstrip("/")
    out: list[str] = []
    i = 0
    while i < len(body):
        c = body[i]
        if c == "*":
            if body.startswith("**", i):
                j = i
                while j < len(body) and body[j] == "*":
                    j += 1
                if body.startswith("/", j) and (i == 0 or body[i - 1] == "/"):
                    out.append("(?:.*/)?")
                    i = j + 1
                else:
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
    # Matches the entry itself (files only unless dir_only) or anything below it.
    tail = "/.*" if dir_only else "(?:/.*)?"
    return re.compile("^" + prefix + "".join(out) + tail + "$", re.DOTALL)


def _split(line: str) -> list[str]:
    tokens: list[str] = []
    for tok in line.split():
        if tok.startswith("#"):
            break
        tokens.append(tok)
    return tokens


def parse_codeowners(text: str) -> list[Rule]:
    """Parse CODEOWNERS text into rules, in file order."""
    rules: list[Rule] = []
    for lineno, raw in enumerate(text.lstrip("\ufeff").splitlines(), 1):
        tokens = _split(raw.strip())
        if not tokens:
            continue
        pattern, owners = tokens[0], tuple(tokens[1:])
        rules.append(Rule(pattern, owners, lineno, _compile(pattern)))
    return rules


def _valid(owners: Iterable[str]) -> tuple[str, ...]:
    return tuple(o for o in owners if is_valid_owner(o))


def owners_for(rules: list[Rule], path: str) -> tuple[str, ...]:
    """Effective (valid) owners of ``path``: the last matching rule wins."""
    for rule in reversed(rules):
        if rule.matches(path):
            return _valid(rule.owners)
    return ()


def audit_codeowners(text: str, files: Iterable[str]) -> dict[str, Any]:
    """Audit CODEOWNERS ``text`` against a repository file list."""
    rules = parse_codeowners(text)
    paths = sorted({_norm(f) for f in files if _norm(f)})
    winner: dict[str, int] = {}
    matched_by: list[list[str]] = [[] for _ in rules]
    for p in paths:
        win = -1
        for idx, rule in enumerate(rules):
            if rule.matches(p):
                matched_by[idx].append(p)
                win = idx
        if win >= 0:
            winner[p] = win

    counts: dict[str, int] = {}
    unowned: list[str] = []
    for p in paths:
        owners = _valid(rules[winner[p]].owners) if p in winner else ()
        if not owners:
            unowned.append(p)
        for o in owners:
            counts[o] = counts.get(o, 0) + 1

    dead: list[dict[str, Any]] = []
    for idx, rule in enumerate(rules):
        if not matched_by[idx]:
            reason = "matches no files"
        elif all(winner[p] != idx for p in matched_by[idx]):
            reason = "shadowed by later rules"
        else:
            continue
        dead.append({"line": rule.line, "pattern": rule.pattern, "reason": reason})

    invalid = [
        {"line": r.line, "pattern": r.pattern, "owner": o}
        for r in rules
        for o in r.owners
        if not is_valid_owner(o)
    ]

    total = len(paths)
    owned = total - len(unowned)
    coverage = round(100.0 * owned / total, 2) if total else 100.0
    return {
        "total_files": total,
        "owned_files": owned,
        "unowned_files": unowned,
        "coverage_percent": coverage,
        "owner_counts": {o: counts[o] for o in sorted(counts)},
        "dead_rules": dead,
        "invalid_owners": invalid,
    }
