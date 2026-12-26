"""Parse GitHub ``CODEOWNERS`` files and audit ownership coverage.

``parse_codeowners`` turns the file into ordered :class:`OwnerRule` entries,
``effective_rule`` applies GitHub's *last match wins* precedence to one path,
and ``audit_ownership`` resolves a whole file list, reporting unowned paths,
dead rules, invalid owner handles, per-owner file counts, and coverage.

Patterns follow the gitignore-style subset GitHub supports:

- a pattern with a leading or inner ``/`` is anchored at the repository root,
  otherwise it matches at any depth;
- a trailing ``/`` matches directories only, i.e. everything beneath them;
- a pattern naming a directory owns everything beneath it, except that a
  final ``/*`` segment (``docs/*``) only matches direct children;
- ``*`` and ``?`` never cross ``/``; ``**/`` and a trailing ``/**`` span any
  number of directories.

As on GitHub, a line containing an invalid owner handle is ignored when
resolving owners, and a pattern without owners leaves matching paths unowned.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass

from .models import repo_path

_USER_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9]){0,38}$")
_TEAM_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9]){0,38}/[A-Za-z0-9][A-Za-z0-9_.-]*$")
_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+$")


@dataclass(frozen=True)
class OwnerRule:
    """One ``pattern owner...`` line; ``line`` is its 1-based line number."""

    line: int
    pattern: str
    owners: tuple[str, ...]

    @property
    def anchored(self) -> bool:
        """Return ``True`` when the pattern only matches from the repository root."""
        return self.pattern.startswith("/") or "/" in self.pattern.rstrip("/")

    @property
    def invalid_owners(self) -> tuple[str, ...]:
        """Return the owner handles that are not a user, team, or email."""
        return tuple(owner for owner in self.owners if not is_valid_owner(owner))

    def matches(self, path: str) -> bool:
        """Return ``True`` when the pattern matches repository-relative ``path``."""
        body = self.pattern[1:] if self.pattern.startswith("\\#") else self.pattern
        dir_only = body.endswith("/")
        body = body.strip("/")
        if not body:
            return False
        regex = _compile(body, self.anchored)
        parts = path.split("/")
        ancestors = ["/".join(parts[:end]) for end in range(1, len(parts))]
        candidates = [] if body.endswith("/*") else ancestors
        if not dir_only:
            candidates.append(path)
        return any(regex.fullmatch(candidate) for candidate in candidates)


@dataclass(frozen=True)
class DeadRule:
    """A rule that never decides ownership of any audited path.

    ``reason`` is ``"unmatched"`` when the pattern matches no path, or
    ``"shadowed"`` when every matching path is won by the later rules on the
    lines listed in ``shadowed_by``.
    """

    rule: OwnerRule
    reason: str
    shadowed_by: tuple[int, ...] = ()


@dataclass(frozen=True)
class InvalidOwner:
    """An owner handle that is not ``@user``, ``@org/team``, or an email."""

    line: int
    owner: str


@dataclass(frozen=True)
class OwnershipAudit:
    """Result of :func:`audit_ownership`.

    ``assignments`` maps every audited path (sorted) to its effective owners;
    ``owner_counts`` lists ``(owner, files)`` by descending count, then owner.
    """

    assignments: tuple[tuple[str, tuple[str, ...]], ...]
    unowned: tuple[str, ...]
    dead_rules: tuple[DeadRule, ...]
    invalid_owners: tuple[InvalidOwner, ...]
    owner_counts: tuple[tuple[str, int], ...]

    @property
    def coverage_percent(self) -> float:
        """Return the share of owned paths as a percentage rounded to 2 places.

        An empty file list counts as fully covered.
        """
        total = len(self.assignments)
        if not total:
            return 100.0
        return round(100 * (total - len(self.unowned)) / total, 2)


def is_valid_owner(handle: str) -> bool:
    """Return ``True`` for ``@user``, ``@org/team``, or an email address."""
    return any(regex.match(handle) for regex in (_USER_RE, _TEAM_RE, _EMAIL_RE))


def parse_codeowners(content: str) -> tuple[OwnerRule, ...]:
    """Parse ``CODEOWNERS`` text into rules in file order.

    Blank lines and comments are skipped; a token starting with ``#`` ends the
    line, and ``\\#`` escapes a pattern that starts with ``#``.
    """
    rules = []
    for number, raw in enumerate(content.splitlines(), start=1):
        tokens = raw.split()
        if not tokens or tokens[0].startswith("#"):
            continue
        pattern, *rest = tokens
        owners = []
        for token in rest:
            if token.startswith("#"):
                break
            owners.append(token)
        rules.append(OwnerRule(number, pattern, tuple(owners)))
    return tuple(rules)


def effective_rule(rules: Iterable[OwnerRule], path: str) -> OwnerRule | None:
    """Return the last rule with valid owners that matches ``path``, if any."""
    normalized = repo_path(path)
    for rule in reversed(tuple(rules)):
        if not rule.invalid_owners and rule.matches(normalized):
            return rule
    return None


def audit_ownership(content: str, paths: Iterable[str]) -> OwnershipAudit:
    """Resolve owners for ``paths`` against ``CODEOWNERS`` text and audit coverage."""
    rules = parse_codeowners(content)
    files = sorted(set(map(repo_path, paths)))

    winners = {path: effective_rule(rules, path) for path in files}
    assignments = tuple((path, rule.owners if rule else ()) for path, rule in winners.items())
    unowned = tuple(path for path, owners in assignments if not owners)

    counts = Counter(owner for _, owners in assignments for owner in owners)
    owner_counts = tuple(sorted(counts.items(), key=lambda item: (-item[1], item[0])))

    invalid = tuple(InvalidOwner(rule.line, owner) for rule in rules for owner in rule.invalid_owners)

    dead = []
    for rule in rules:
        if rule.invalid_owners:
            continue
        matched = [path for path in files if rule.matches(path)]
        if not matched:
            dead.append(DeadRule(rule, "unmatched"))
        elif all(winners[path] is not rule for path in matched):
            shadowed_by = tuple(sorted({winners[path].line for path in matched}))
            dead.append(DeadRule(rule, "shadowed", shadowed_by))

    return OwnershipAudit(assignments, unowned, tuple(dead), invalid, owner_counts)


def _compile(body: str, anchored: bool) -> re.Pattern[str]:
    out = [] if anchored else ["(?:.*/)?"]
    i = 0
    while i < len(body):
        if body.startswith("**/", i) and (i == 0 or body[i - 1] == "/"):
            out.append("(?:.*/)?")
            i += 3
        elif body.startswith("**", i) and i + 2 == len(body) and body[i - 1 : i] == "/":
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
