"""Parse GitHub ``CODEOWNERS`` files and audit ownership coverage.

``parse_codeowners`` turns the file into ordered :class:`OwnerRule` entries,
``effective_rule`` applies GitHub's *last match wins* precedence to a single
path, and ``audit_ownership`` resolves a whole repository file list into a
deterministic :class:`OwnershipAudit`.

Patterns follow the gitignore-style subset GitHub supports:

- ``#`` starts a comment when it begins a token; blank lines are ignored;
- a pattern with a leading or inner ``/`` is anchored at the repository root,
  otherwise it matches at any depth;
- a pattern naming a directory owns everything beneath it, and a trailing
  ``/`` restricts it to directories; a final ``*`` segment (``docs/*``) only
  matches direct children;
- ``*`` and ``?`` never cross ``/``; ``**/`` and ``/**`` span directories.

As on GitHub, a rule with an invalid owner handle is skipped when resolving,
and a rule without owners leaves the paths it matches unowned.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from functools import lru_cache

_USER_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9]){0,38}$")
_TEAM_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9])*/[A-Za-z0-9][A-Za-z0-9_.-]*$")
_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+$")


@dataclass(frozen=True)
class OwnerRule:
    """One ``pattern owner...`` line; ``line`` is its 1-based line number."""

    line: int
    pattern: str
    owners: tuple[str, ...]

    @property
    def invalid_owners(self) -> tuple[str, ...]:
        """Return owner tokens that are not a ``@user``, ``@org/team`` or email."""
        return tuple(owner for owner in self.owners if not is_valid_owner(owner))

    def matches(self, path: str) -> bool:
        """Return ``True`` when the pattern matches repository-relative ``path``."""
        return _compile(self.pattern).fullmatch(normalize_path(path)) is not None


@dataclass(frozen=True)
class DeadRule:
    """A rule that never decides ownership for any audited file.

    ``reason`` is ``"shadowed"`` when every file it matches is claimed by a
    later rule, or ``"unmatched"`` when it matches no file at all.
    """

    rule: OwnerRule
    reason: str
    shadowed_by: tuple[int, ...] = ()


@dataclass(frozen=True)
class InvalidOwner:
    """An owner token that is not a valid GitHub handle or email."""

    line: int
    owner: str


@dataclass(frozen=True)
class OwnershipAudit:
    """Result of :func:`audit_ownership`; all collections are sorted."""

    owners_by_path: dict[str, tuple[str, ...]]
    unowned: tuple[str, ...]
    dead_rules: tuple[DeadRule, ...]
    invalid_owners: tuple[InvalidOwner, ...]
    owner_file_counts: dict[str, int]
    coverage_percent: float


def is_valid_owner(owner: str) -> bool:
    """Return ``True`` for ``@user``, ``@org/team`` or an email address."""
    return any(regex.match(owner) for regex in (_USER_RE, _TEAM_RE, _EMAIL_RE))


def normalize_path(path: str) -> str:
    """Return ``path`` with forward slashes and no leading ``./`` or ``/``."""
    path = path.replace("\\", "/")
    while path.startswith("./"):
        path = path[2:]
    return path.lstrip("/")


def parse_codeowners(text: str) -> list[OwnerRule]:
    """Parse ``CODEOWNERS`` content into rules in file order."""
    rules = []
    for number, raw in enumerate(text.splitlines(), start=1):
        tokens = []
        for token in raw.split():
            if token.startswith("#"):
                break
            tokens.append(token)
        if tokens:
            rules.append(OwnerRule(number, tokens[0], tuple(tokens[1:])))
    return rules


def effective_rule(rules: Iterable[OwnerRule], path: str) -> OwnerRule | None:
    """Return the last valid rule matching ``path``, or ``None``."""
    winner = None
    for rule in rules:
        if not rule.invalid_owners and rule.matches(path):
            winner = rule
    return winner


def audit_ownership(rules: Iterable[OwnerRule], paths: Iterable[str]) -> OwnershipAudit:
    """Resolve owners for ``paths`` and report coverage gaps and rule problems."""
    rules = list(rules)
    files = sorted({normalize_path(path) for path in paths})
    owners_by_path: dict[str, tuple[str, ...]] = {}
    winning_lines: set[int] = set()
    shadowers: dict[int, set[int]] = {rule.line: set() for rule in rules}
    counts: Counter[str] = Counter()

    for path in files:
        matching = [rule for rule in rules if not rule.invalid_owners and rule.matches(path)]
        winner = matching[-1] if matching else None
        owners_by_path[path] = winner.owners if winner else ()
        counts.update(set(owners_by_path[path]))
        if winner:
            winning_lines.add(winner.line)
            for rule in matching[:-1]:
                shadowers[rule.line].add(winner.line)

    dead_rules = []
    for rule in rules:
        if rule.invalid_owners or rule.line in winning_lines:
            continue
        if shadowers[rule.line]:
            dead_rules.append(DeadRule(rule, "shadowed", tuple(sorted(shadowers[rule.line]))))
        else:
            dead_rules.append(DeadRule(rule, "unmatched"))

    unowned = tuple(path for path, owners in owners_by_path.items() if not owners)
    owned = len(files) - len(unowned)
    coverage = round(100.0 * owned / len(files), 2) if files else 100.0
    return OwnershipAudit(
        owners_by_path=owners_by_path,
        unowned=unowned,
        dead_rules=tuple(dead_rules),
        invalid_owners=tuple(
            InvalidOwner(rule.line, owner) for rule in rules for owner in rule.invalid_owners
        ),
        owner_file_counts=dict(sorted(counts.items())),
        coverage_percent=coverage,
    )


@lru_cache(maxsize=None)
def _compile(pattern: str) -> re.Pattern[str]:
    directory_only = pattern.endswith("/")
    body = pattern.rstrip("/")
    anchored = "/" in body
    body = body.lstrip("/")

    parts = []
    index = 0
    while index < len(body):
        char = body[index]
        if body.startswith("**/", index):
            parts.append("(?:.*/)?")
            index += 3
            continue
        if body.startswith("**", index):
            parts.append(".*")
            index += 2
            continue
        parts.append({"*": "[^/]*", "?": "[^/]"}.get(char, re.escape(char)))
        index += 1

    prefix = "" if anchored else "(?:.*/)?"
    if directory_only:
        suffix = "/.*"
    elif body == "*" or body.endswith("/*"):
        suffix = ""
    else:
        suffix = "(?:/.*)?"
    return re.compile(prefix + "".join(parts) + suffix)
