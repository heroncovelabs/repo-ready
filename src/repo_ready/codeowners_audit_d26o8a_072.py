"""Parse GitHub ``CODEOWNERS`` files and audit how well they cover a repository.

:func:`parse_codeowners` turns the file into ordered :class:`OwnerRule`
entries, :func:`resolve_owners` applies GitHub's *last match wins* precedence
to one path, and :func:`audit_ownership` resolves a whole file list, reporting
unowned paths, dead rules, invalid owner handles, per-owner file counts, and
the coverage percentage.

Patterns follow the gitignore-style subset GitHub supports:

- a pattern with a ``/`` at the start or in the middle is anchored at the
  repository root; otherwise it matches at any depth;
- a trailing ``/`` matches directories only, i.e. everything beneath them;
- a pattern naming a directory also owns everything beneath it, except that a
  final ``*`` segment (``docs/*``) only matches direct children;
- ``*`` and ``?`` never cross ``/``; ``**/`` and a trailing ``/**`` span any
  number of directories.

As on GitHub, a rule with an invalid owner handle is ignored when resolving,
and a rule without owners makes the paths it wins unowned.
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


def is_valid_owner(handle: str) -> bool:
    """Return ``True`` for ``@user``, ``@org/team``, or an email address."""
    return any(regex.match(handle) for regex in (_USER_RE, _TEAM_RE, _EMAIL_RE))


@dataclass(frozen=True)
class OwnerRule:
    """One ``pattern owner...`` line; ``line`` is its 1-based line number."""

    line: int
    pattern: str
    owners: tuple[str, ...]

    @property
    def anchored(self) -> bool:
        """Return ``True`` when the pattern only matches from the repository root."""
        return "/" in self.pattern.rstrip("/")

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
        candidates = ["/".join(parts[:end]) for end in range(1, len(parts))]
        if not dir_only:
            if body == "*" or body.endswith("/*"):
                candidates = []
            candidates.append(path)
        return any(regex.fullmatch(candidate) for candidate in candidates)


@dataclass(frozen=True)
class DeadRule:
    """A rule that never decides ownership of any audited path.

    ``reason`` is ``"shadowed"`` when the rule matches paths but later rules
    always win (their lines are listed in ``shadowed_by``), or ``"unmatched"``
    when it matches no path at all.
    """

    rule: OwnerRule
    reason: str
    shadowed_by: tuple[int, ...] = ()


@dataclass(frozen=True)
class InvalidOwner:
    """An owner ``handle`` on CODEOWNERS line ``line`` that GitHub would reject."""

    line: int
    handle: str


@dataclass(frozen=True)
class OwnershipAudit:
    """Result of :func:`audit_ownership`.

    ``owners`` maps every audited path (sorted, de-duplicated) to its effective
    owners; ``owner_file_counts`` lists ``(owner, files)`` pairs sorted by
    descending count, then owner name.
    """

    owners: dict[str, tuple[str, ...]]
    unowned: tuple[str, ...]
    dead_rules: tuple[DeadRule, ...]
    invalid_owners: tuple[InvalidOwner, ...]
    owner_file_counts: tuple[tuple[str, int], ...]

    @property
    def coverage_percent(self) -> float:
        """Return the share of owned paths as a percentage rounded to 2 places."""
        if not self.owners:
            return 100.0
        owned = len(self.owners) - len(self.unowned)
        return round(100 * owned / len(self.owners), 2)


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


def winning_rule(rules: Iterable[OwnerRule], path: str) -> OwnerRule | None:
    """Return the last valid rule matching ``path``, or ``None``."""
    normalized = repo_path(path)
    for rule in reversed(tuple(rules)):
        if not rule.invalid_owners and rule.matches(normalized):
            return rule
    return None


def resolve_owners(rules: Iterable[OwnerRule], path: str) -> tuple[str, ...]:
    """Return the effective owners of ``path``; ``()`` when it is unowned."""
    rule = winning_rule(rules, path)
    return rule.owners if rule else ()


def audit_ownership(content: str, paths: Iterable[str]) -> OwnershipAudit:
    """Resolve ownership of ``paths`` under the ``CODEOWNERS`` text ``content``.

    Rules with invalid owner handles are reported in ``invalid_owners`` and are
    neither applied nor reported as dead.
    """
    rules = parse_codeowners(content)
    valid_rules = tuple(rule for rule in rules if not rule.invalid_owners)
    files = sorted(set(map(repo_path, paths)))

    winners = {path: winning_rule(valid_rules, path) for path in files}
    owners = {path: rule.owners if rule else () for path, rule in winners.items()}
    counts = Counter(owner for path_owners in owners.values() for owner in set(path_owners))

    dead_rules = []
    for rule in valid_rules:
        matched = [path for path in files if rule.matches(path)]
        if not matched:
            dead_rules.append(DeadRule(rule, "unmatched"))
        elif all(winners[path] is not rule for path in matched):
            shadowed_by = tuple(sorted({winners[path].line for path in matched}))
            dead_rules.append(DeadRule(rule, "shadowed", shadowed_by))

    return OwnershipAudit(
        owners=owners,
        unowned=tuple(path for path in files if not owners[path]),
        dead_rules=tuple(dead_rules),
        invalid_owners=tuple(
            InvalidOwner(rule.line, handle) for rule in rules for handle in rule.invalid_owners
        ),
        owner_file_counts=tuple(sorted(counts.items(), key=lambda item: (-item[1], item[0]))),
    )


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
