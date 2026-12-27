"""GitHub ``CODEOWNERS`` parser, path matcher, and unowned-file coverage auditor.

- :func:`parse_codeowners` turns the file text into ordered :class:`Rule`
  entries.  Blank lines and full-line comments are skipped.  A ``#`` token
  starts an inline comment that runs to the end of the line, so it is neither
  an owner nor an invalid owner.  ``\\#`` escapes a pattern beginning with ``#``.
- :func:`resolve_owners` applies *last match wins*: the last rule whose pattern
  matches the path decides the owners (an owner-less winner leaves the path
  unowned).  Rules with invalid owner handles are reported and never win.
- :func:`audit_codeowners` resolves owners for a list of repository files and
  reports unowned files, shadowed (dead) rules, invalid owner handles, and
  deterministic per-owner file counts with a coverage percentage.

Pattern semantics (gitignore-style subset used by GitHub):

- A pattern containing a ``/`` (other than a trailing one) is anchored at the
  repository root; otherwise it matches at any depth.  A leading ``/`` is
  stripped.
- A trailing ``/`` makes the pattern match directories only, i.e. the files
  beneath them.
- A pattern also matches everything beneath a directory it names, except that
  a final ``*`` segment (``docs/*``) only matches direct children.
- ``*`` and ``?`` never cross ``/``; ``**/`` (leading or in the middle) and a
  trailing ``/**`` span any number of directories.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field

__all__ = [
    "Rule",
    "Issue",
    "OwnerCount",
    "CodeownersAudit",
    "is_valid_owner",
    "parse_codeowners",
    "pattern_matches",
    "resolve_owners",
    "audit_codeowners",
]

_MAX_USERNAME_LENGTH = 39
_USER_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9])*$")
_TEAM_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9])*/[A-Za-z0-9][A-Za-z0-9_.-]*$")
_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+$")


@dataclass(frozen=True)
class Rule:
    """One ``pattern owner...`` line; ``line`` is its 1-based line number."""

    line: int
    pattern: str
    owners: tuple[str, ...]

    @property
    def invalid_owners(self) -> tuple[str, ...]:
        """Owner tokens that are neither ``@user``, ``@org/team`` nor an email."""
        return tuple(owner for owner in self.owners if not is_valid_owner(owner))

    @property
    def valid(self) -> bool:
        """``True`` when every owner token is a valid handle."""
        return not self.invalid_owners


@dataclass(frozen=True)
class Issue:
    """A problem found by :func:`audit_codeowners`.

    ``kind`` is ``"invalid-owner"`` or ``"shadowed"`` (a dead rule whose
    matching tracked paths are all overridden by later rules).
    """

    line: int
    kind: str
    message: str


@dataclass(frozen=True)
class OwnerCount:
    """Number of owned files credited to ``owner``."""

    owner: str
    files: int


@dataclass(frozen=True)
class CodeownersAudit:
    """Result of :func:`audit_codeowners`.

    ``owned`` and ``unowned`` partition the de-duplicated, sorted file list.
    ``owner_counts`` is sorted by owner; a file with several owners counts once
    for each.  ``coverage_percent`` is ``owned / total * 100`` rounded to two
    decimals, and ``100.0`` when there are no files.
    """

    rules: tuple[Rule, ...]
    issues: tuple[Issue, ...]
    owned: tuple[str, ...]
    unowned: tuple[str, ...]
    owner_counts: tuple[OwnerCount, ...] = field(default=())

    @property
    def total(self) -> int:
        return len(self.owned) + len(self.unowned)

    @property
    def coverage_percent(self) -> float:
        if not self.total:
            return 100.0
        return round(100.0 * len(self.owned) / self.total, 2)

    @property
    def ok(self) -> bool:
        """``True`` when there are no issues and every file is owned."""
        return not self.issues and not self.unowned


def is_valid_owner(token: str) -> bool:
    """Return ``True`` for ``@user``, ``@org/team`` or an email address."""
    if _USER_RE.match(token):
        return len(token) - 1 <= _MAX_USERNAME_LENGTH
    if _TEAM_RE.match(token):
        return token.index("/") - 1 <= _MAX_USERNAME_LENGTH
    return bool(_EMAIL_RE.match(token))


def normalize_path(path: str) -> str:
    """Return a repository-relative POSIX path without leading ``./`` or ``/``."""
    path = path.replace("\\", "/")
    while path.startswith("./"):
        path = path[2:]
    return path.lstrip("/")


def parse_codeowners(content: str) -> tuple[Rule, ...]:
    """Parse ``CODEOWNERS`` text into rules in file order."""
    rules = []
    for number, raw in enumerate(content.splitlines(), start=1):
        tokens = raw.split()
        if not tokens or tokens[0].startswith("#"):
            continue
        pattern, *rest = tokens
        owners = []
        for token in rest:
            if token.startswith("#"):
                break  # inline comment: the remainder of the line is not owners
            owners.append(token)
        rules.append(Rule(number, pattern, tuple(owners)))
    return tuple(rules)


def pattern_matches(pattern: str, path: str) -> bool:
    """Return ``True`` when ``pattern`` covers the repository file ``path``."""
    body = pattern[1:] if pattern.startswith("\\#") else pattern
    dir_only = body.endswith("/")
    anchored = body.startswith("/") or "/" in body.rstrip("/")
    body = body.strip("/")
    if not body:
        return False
    regex = _compile(body, anchored)

    path = normalize_path(path)
    parts = path.split("/")
    # Directories that contain the file: the pattern covers everything beneath.
    ancestors = ["/".join(parts[:end]) for end in range(1, len(parts))]
    if dir_only:
        candidates = ancestors
    elif body.split("/")[-1] == "*":
        # ``docs/*`` only matches direct children, not files deeper down.
        candidates = [path]
    else:
        candidates = [path, *ancestors]
    return any(regex.fullmatch(candidate) for candidate in candidates)


def resolve_owners(rules: Iterable[Rule], path: str) -> tuple[str, ...]:
    """Return the owners of ``path`` under last-match-wins.

    Returns ``()`` when no valid rule matches or the winning rule has no owners.
    """
    rule = _winning_rule(tuple(rules), path)
    return rule.owners if rule else ()


def audit_codeowners(content: str, tracked_paths: Iterable[str]) -> CodeownersAudit:
    """Audit ``CODEOWNERS`` text against a list of repository files."""
    rules = parse_codeowners(content)
    paths = sorted({normalize_path(p) for p in tracked_paths if normalize_path(p)})

    issues = [
        Issue(
            rule.line,
            "invalid-owner",
            f"{rule.pattern}: invalid owner(s) {', '.join(rule.invalid_owners)}",
        )
        for rule in rules
        if not rule.valid
    ]

    owned: list[str] = []
    unowned: list[str] = []
    winners: dict[str, Rule] = {}
    counts: dict[str, int] = {}
    for path in paths:
        rule = _winning_rule(rules, path)
        if rule is not None:
            winners[path] = rule
        if rule is not None and rule.owners:
            owned.append(path)
            for owner in dict.fromkeys(rule.owners):
                counts[owner] = counts.get(owner, 0) + 1
        else:
            unowned.append(path)

    for rule in rules:
        if not rule.valid:
            continue
        matched = [path for path in paths if pattern_matches(rule.pattern, path)]
        if matched and all(winners.get(path) is not rule for path in matched):
            overriding = sorted({winners[path].line for path in matched if path in winners})
            lines = ", ".join(map(str, overriding))
            issues.append(
                Issue(
                    rule.line,
                    "shadowed",
                    f"{rule.pattern}: every matching path is overridden by line(s) {lines}",
                )
            )

    issues.sort(key=lambda issue: (issue.line, issue.kind, issue.message))
    owner_counts = tuple(OwnerCount(owner, counts[owner]) for owner in sorted(counts))
    return CodeownersAudit(
        rules=rules,
        issues=tuple(issues),
        owned=tuple(owned),
        unowned=tuple(unowned),
        owner_counts=owner_counts,
    )


def _winning_rule(rules: tuple[Rule, ...], path: str) -> Rule | None:
    path = normalize_path(path)
    for rule in reversed(rules):
        if rule.valid and pattern_matches(rule.pattern, path):
            return rule
    return None


def _compile(body: str, anchored: bool) -> re.Pattern[str]:
    out = [] if anchored else ["(?:.*/)?"]
    i = 0
    while i < len(body):
        if body.startswith("**/", i) and (i == 0 or body[i - 1] == "/"):
            out.append("(?:.*/)?")
            i += 3
        elif body.startswith("**", i) and i + 2 == len(body) and i > 0 and body[i - 1] == "/":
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
    return re.compile("".join(out))
