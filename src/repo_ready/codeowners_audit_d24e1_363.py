"""Audit how well a GitHub ``CODEOWNERS`` file covers a repository.

``parse_codeowners`` reads the file into ordered :class:`OwnerRule` entries,
``resolve_owners`` applies GitHub's *last match wins* precedence to one path,
and ``audit_coverage`` resolves a whole file list, reporting unowned paths,
dead rules, invalid owner handles, per-owner file counts, and coverage.

Patterns follow the gitignore-style subset GitHub supports:

- a pattern with no ``/`` except a trailing one matches at any depth;
  any other ``/`` (including a leading one) anchors it at the repository root;
- a pattern naming a directory owns everything beneath it, and a trailing
  ``/`` restricts it to directories;
- ``*`` and ``?`` never cross ``/``, except that a final ``*`` segment
  (``docs/*``) matches only direct children; ``**`` segments span any number
  of directories.

As on GitHub, a line holding any invalid owner handle is ignored entirely,
and a rule with no owners leaves the paths it wins unowned.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass

from .models import repo_path

_USER_RE = re.compile(r"@[A-Za-z0-9](?:-?[A-Za-z0-9]){0,38}")
_TEAM_RE = re.compile(r"@[A-Za-z0-9](?:-?[A-Za-z0-9]){0,38}/[A-Za-z0-9][A-Za-z0-9_.-]*")
_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+")


@dataclass(frozen=True)
class OwnerRule:
    """One ``pattern owner...`` line; ``line`` is its 1-based line number."""

    line: int
    pattern: str
    owners: tuple[str, ...]

    @property
    def invalid_owners(self) -> tuple[str, ...]:
        """Return the owner handles that are not a user, team, or email."""
        return tuple(owner for owner in self.owners if not is_valid_owner(owner))

    def matches(self, path: str) -> bool:
        """Return ``True`` when the pattern matches repository ``path``."""
        return _matches(self.pattern, path)


@dataclass(frozen=True)
class DeadRule:
    """A rule that owns no file; ``reason`` is ``"shadowed"`` or ``"unmatched"``."""

    rule: OwnerRule
    reason: str


@dataclass(frozen=True)
class CoverageReport:
    """Result of :func:`audit_coverage`; every sequence is sorted.

    ``owners`` maps each de-duplicated path to its effective owners,
    ``owner_counts`` maps each owner to the number of files it owns, and
    ``invalid_owners`` lists ``(line, handle)`` pairs.
    """

    owners: dict[str, tuple[str, ...]]
    unowned: tuple[str, ...]
    dead_rules: tuple[DeadRule, ...]
    invalid_owners: tuple[tuple[int, str], ...]
    owner_counts: dict[str, int]

    @property
    def coverage_percent(self) -> float:
        """Return the owned share of files as a percentage, rounded to 2 places."""
        if not self.owners:
            return 100.0
        owned = len(self.owners) - len(self.unowned)
        return round(100 * owned / len(self.owners), 2)


def is_valid_owner(handle: str) -> bool:
    """Return ``True`` for ``@user``, ``@org/team``, or an email address."""
    return any(regex.fullmatch(handle) for regex in (_USER_RE, _TEAM_RE, _EMAIL_RE))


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


def resolve_owners(rules: Iterable[OwnerRule], path: str) -> tuple[str, ...]:
    """Return the owners of ``path`` from the last matching valid rule."""
    rule = _winning_rule(tuple(rules), repo_path(path))
    return rule.owners if rule else ()


def audit_coverage(content: str, paths: Iterable[str]) -> CoverageReport:
    """Resolve owners for ``paths`` and report coverage gaps in ``content``.

    A valid rule is dead when it wins for no path: ``"shadowed"`` if later
    rules override every path it matches, ``"unmatched"`` if it matches none.
    """
    rules = parse_codeowners(content)
    files = sorted(set(map(repo_path, paths)))

    winners = {path: _winning_rule(rules, path) for path in files}
    owners = {path: rule.owners if rule else () for path, rule in winners.items()}
    winning_rules = {id(rule) for rule in winners.values() if rule}

    dead_rules = []
    for rule in rules:
        if rule.invalid_owners or id(rule) in winning_rules:
            continue
        matched = any(rule.matches(path) for path in files)
        dead_rules.append(DeadRule(rule, "shadowed" if matched else "unmatched"))

    counts = Counter(owner for owned_by in owners.values() for owner in owned_by)
    return CoverageReport(
        owners=owners,
        unowned=tuple(path for path, owned_by in owners.items() if not owned_by),
        dead_rules=tuple(dead_rules),
        invalid_owners=tuple(
            (rule.line, handle) for rule in rules for handle in rule.invalid_owners
        ),
        owner_counts=dict(sorted(counts.items())),
    )


def _winning_rule(rules: tuple[OwnerRule, ...], path: str) -> OwnerRule | None:
    for rule in reversed(rules):
        if not rule.invalid_owners and rule.matches(path):
            return rule
    return None


def _matches(pattern: str, path: str) -> bool:
    body = pattern[1:] if pattern.startswith("\\#") else pattern
    dir_only = body.endswith("/")
    body = body.strip("/")
    if not body:
        return False
    anchored = pattern.startswith("/") or "/" in body
    regex = _compile(body, anchored)

    # Every proper ancestor directory is a candidate, so a directory pattern
    # owns its contents; the path itself only counts for non-directory rules.
    parts = path.split("/")
    candidates = ["/".join(parts[:end]) for end in range(1, len(parts))]
    if not dir_only:
        if body == "*" or body.endswith("/*"):
            candidates = []
        candidates.append(path)
    return any(regex.fullmatch(candidate) for candidate in candidates)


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
