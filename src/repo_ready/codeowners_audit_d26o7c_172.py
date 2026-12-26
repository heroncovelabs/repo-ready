"""Parse GitHub ``CODEOWNERS`` files and audit ownership coverage.

``parse_codeowners`` turns the file into ordered :class:`OwnerRule` entries,
``effective_rule`` applies GitHub's *last match wins* precedence to one path,
and ``audit_ownership`` resolves a whole file list, reporting unowned paths,
dead rules, invalid owner handles, per-owner file counts, and coverage.

Pattern semantics follow the gitignore subset GitHub supports:

- ``#`` starts a comment (at line start or after whitespace); ``\\#`` escapes
  a pattern that really begins with ``#``;
- a pattern with a leading or inner ``/`` is anchored at the repository root,
  otherwise it matches at any depth;
- a trailing ``/`` matches directories only, i.e. everything beneath them;
- a pattern naming a directory also owns everything beneath it, except that a
  final ``/*`` only matches direct children;
- ``*`` and ``?`` never cross ``/``; ``**`` spans any number of directories.

As on GitHub, a rule containing an invalid owner handle is ignored when
resolving, and a rule with no owners leaves matching paths unowned.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass

_USER_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9]){0,38}$")
_TEAM_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9])*/[A-Za-z0-9][A-Za-z0-9_.-]*$")
_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+$")


def is_valid_owner(owner: str) -> bool:
    """Return ``True`` for an ``@user``, ``@org/team``, or email handle."""
    return bool(_USER_RE.match(owner) or _TEAM_RE.match(owner) or _EMAIL_RE.match(owner))


def _pattern_regex(pattern: str) -> re.Pattern[str]:
    dir_only = pattern.endswith("/")
    body = pattern.strip("/")
    anchored = pattern.startswith("/") or "/" in body
    parts: list[str] = []
    i = 0
    while i < len(body):
        if body.startswith("**/", i):
            parts.append("(?:.*/)?")
            i += 3
        elif body.startswith("**", i):
            parts.append(".*")
            i += 2
        elif body[i] == "*":
            parts.append("[^/]*")
            i += 1
        elif body[i] == "?":
            parts.append("[^/]")
            i += 1
        else:
            parts.append(re.escape(body[i]))
            i += 1
    prefix = "^" if anchored else "^(?:.*/)?"
    if dir_only:
        suffix = "/.*$"
    elif body.endswith("/*") and not body.endswith("/**"):
        suffix = "$"
    else:
        suffix = "(?:/.*)?$"
    return re.compile(prefix + "".join(parts) + suffix)


@dataclass(frozen=True)
class OwnerRule:
    """One ``pattern owner...`` line; ``line`` is its 1-based line number."""

    line: int
    pattern: str
    owners: tuple[str, ...]

    @property
    def invalid_owners(self) -> tuple[str, ...]:
        """Return the owner tokens that are not a valid handle."""
        return tuple(owner for owner in self.owners if not is_valid_owner(owner))

    def matches(self, path: str) -> bool:
        """Return ``True`` when the pattern matches repository ``path``."""
        return bool(_pattern_regex(self.pattern).match(_normalize(path)))


@dataclass(frozen=True)
class DeadRule:
    """A rule that never decides ownership.

    ``reason`` is ``"no-match"`` when the pattern matches no file, or
    ``"shadowed"`` when every file it matches is claimed by a later rule.
    """

    rule: OwnerRule
    reason: str


@dataclass(frozen=True)
class InvalidOwner:
    """An owner handle that is not a user, team, or email address."""

    line: int
    owner: str


@dataclass(frozen=True)
class OwnershipAudit:
    """Result of :func:`audit_ownership`; every collection is sorted."""

    owners_by_file: dict[str, tuple[str, ...]]
    unowned: tuple[str, ...]
    dead_rules: tuple[DeadRule, ...]
    invalid_owners: tuple[InvalidOwner, ...]
    owner_file_counts: dict[str, int]
    coverage_percent: float


def _normalize(path: str) -> str:
    path = path.replace("\\", "/")
    while path.startswith("./"):
        path = path[2:]
    return path.lstrip("/")


def parse_codeowners(text: str) -> list[OwnerRule]:
    """Parse ``CODEOWNERS`` text into rules, skipping blanks and comments."""
    rules: list[OwnerRule] = []
    for number, raw in enumerate(text.splitlines(), start=1):
        tokens: list[str] = []
        for token in raw.split():
            if token.startswith("#"):
                break
            tokens.append(token)
        if not tokens:
            continue
        pattern = tokens[0]
        if pattern.startswith("\\#"):
            pattern = pattern[1:]
        rules.append(OwnerRule(line=number, pattern=pattern, owners=tuple(tokens[1:])))
    return rules


def effective_rule(rules: Iterable[OwnerRule], path: str) -> OwnerRule | None:
    """Return the last valid rule matching ``path``, or ``None``."""
    winner = None
    for rule in rules:
        if not rule.invalid_owners and rule.matches(path):
            winner = rule
    return winner


def resolve_owners(rules: Iterable[OwnerRule], path: str) -> tuple[str, ...]:
    """Return the effective owners of ``path`` (empty when unowned)."""
    rule = effective_rule(rules, path)
    return rule.owners if rule else ()


def audit_ownership(rules: Iterable[OwnerRule], files: Iterable[str]) -> OwnershipAudit:
    """Resolve ownership for ``files`` and report coverage problems.

    Coverage is the percentage of files with at least one owner, rounded to
    two decimals; an empty file list counts as fully covered.
    """
    rules = list(rules)
    paths = sorted({_normalize(path) for path in files})
    owners_by_file: dict[str, tuple[str, ...]] = {}
    winners: set[int] = set()
    matched: set[int] = set()
    for path in paths:
        winner = None
        for index, rule in enumerate(rules):
            if rule.matches(path):
                matched.add(index)
                if not rule.invalid_owners:
                    winner = index
        if winner is not None:
            winners.add(winner)
        owners_by_file[path] = rules[winner].owners if winner is not None else ()

    dead_rules = tuple(
        DeadRule(rule, "shadowed" if index in matched else "no-match")
        for index, rule in enumerate(rules)
        if index not in winners and not rule.invalid_owners
    )
    invalid_owners = tuple(
        InvalidOwner(rule.line, owner) for rule in rules for owner in rule.invalid_owners
    )
    unowned = tuple(path for path, owners in owners_by_file.items() if not owners)
    counts = Counter(owner for owners in owners_by_file.values() for owner in owners)
    coverage = 100.0 if not paths else round(100 * (len(paths) - len(unowned)) / len(paths), 2)
    return OwnershipAudit(
        owners_by_file=owners_by_file,
        unowned=unowned,
        dead_rules=dead_rules,
        invalid_owners=invalid_owners,
        owner_file_counts=dict(sorted(counts.items())),
        coverage_percent=coverage,
    )
