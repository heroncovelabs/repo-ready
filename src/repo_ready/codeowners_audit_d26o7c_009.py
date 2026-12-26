"""Audit a GitHub ``CODEOWNERS`` file against a repository file list.

``parse_rules`` turns ``CODEOWNERS`` text into ordered :class:`OwnerRule`
entries, ``resolve_owners`` applies GitHub's *last match wins* precedence to a
single path, and ``audit_coverage`` resolves a whole file list to report
unowned paths, dead rules, invalid owner handles, per-owner file counts, and
the coverage percentage.

Patterns follow the gitignore-style subset GitHub supports:

- a pattern with no ``/`` except a trailing one is unanchored and matches at
  any depth; any other ``/`` (including a leading one) anchors it at the root;
- a pattern naming a directory owns everything beneath it, and a trailing
  ``/`` restricts it to directories;
- a final ``*`` segment (``docs/*``) matches direct children only;
- ``*`` and ``?`` never cross ``/``, while ``**`` segments span any number of
  directories.

As on GitHub, a rule with an invalid owner handle is ignored when resolving,
and a rule with no owners makes the paths it wins unowned.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass

from .models import repo_path

_MAX_HANDLE_LENGTH = 39
_USER_RE = re.compile(r"@[A-Za-z0-9](?:-?[A-Za-z0-9])*")
_TEAM_RE = re.compile(r"@[A-Za-z0-9](?:-?[A-Za-z0-9])*/[A-Za-z0-9][A-Za-z0-9_.-]*")
_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+")


@dataclass(frozen=True)
class OwnerRule:
    """One ``pattern owner...`` line; ``line`` is its 1-based line number."""

    line: int
    pattern: str
    owners: tuple[str, ...]

    @property
    def invalid_owners(self) -> tuple[str, ...]:
        """Return the owner tokens that are not a user, team, or email."""
        return tuple(owner for owner in self.owners if not is_valid_owner(owner))

    @property
    def anchored(self) -> bool:
        """Return ``True`` when the pattern only matches from the repository root."""
        return "/" in self.pattern.rstrip("/")

    def matches(self, path: str) -> bool:
        """Return ``True`` when the pattern matches repository-relative ``path``."""
        return _matches(self.pattern, path)


@dataclass(frozen=True)
class DeadRule:
    """A valid rule that is the effective rule for none of the audited paths.

    ``reason`` is ``"unmatched"`` when the pattern matches no path, or
    ``"shadowed"`` when later rules override it for every path it matches;
    ``shadowed_by`` then lists the overriding line numbers.
    """

    line: int
    pattern: str
    reason: str
    shadowed_by: tuple[int, ...] = ()


@dataclass(frozen=True)
class InvalidOwner:
    """An owner handle that is not ``@user``, ``@org/team``, or an email."""

    line: int
    owner: str


@dataclass(frozen=True)
class CoverageReport:
    """Result of :func:`audit_coverage`; every collection is deterministically ordered.

    ``assignments`` maps each audited path (sorted) to its effective owners,
    ``()`` for unowned paths.  ``owner_counts`` lists ``(owner, files)`` pairs by
    descending count, then owner name.
    """

    assignments: dict[str, tuple[str, ...]]
    unowned: tuple[str, ...]
    dead_rules: tuple[DeadRule, ...]
    invalid_owners: tuple[InvalidOwner, ...]
    owner_counts: tuple[tuple[str, int], ...]

    @property
    def total(self) -> int:
        return len(self.assignments)

    @property
    def owned(self) -> int:
        return self.total - len(self.unowned)

    @property
    def coverage_percent(self) -> float:
        """Return the owned share of paths as a percentage rounded to 2 places.

        An empty file list counts as fully covered.
        """
        if not self.total:
            return 100.0
        return round(100 * self.owned / self.total, 2)


def is_valid_owner(handle: str) -> bool:
    """Return ``True`` for ``@user``, ``@org/team``, or an email address."""
    if _USER_RE.fullmatch(handle):
        return len(handle) - 1 <= _MAX_HANDLE_LENGTH
    if _TEAM_RE.fullmatch(handle):
        return handle.index("/") - 1 <= _MAX_HANDLE_LENGTH
    return bool(_EMAIL_RE.fullmatch(handle))


def parse_rules(content: str) -> tuple[OwnerRule, ...]:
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
    """Return the owners of ``path`` from the last matching valid rule, or ``()``."""
    rule = _effective_rule(tuple(rules), repo_path(path))
    return rule.owners if rule else ()


def audit_coverage(content: str, paths: Iterable[str]) -> CoverageReport:
    """Resolve every path in ``paths`` against ``CODEOWNERS`` text and audit the result."""
    rules = parse_rules(content)
    files = sorted(set(map(repo_path, paths)))

    winners = {path: _effective_rule(rules, path) for path in files}
    assignments = {path: rule.owners if rule else () for path, rule in winners.items()}
    unowned = tuple(path for path, owners in assignments.items() if not owners)

    counts = Counter(owner for owners in assignments.values() for owner in set(owners))
    owner_counts = tuple(sorted(counts.items(), key=lambda item: (-item[1], item[0])))

    invalid = tuple(
        InvalidOwner(rule.line, owner) for rule in rules for owner in rule.invalid_owners
    )

    dead = []
    for rule in rules:
        if rule.invalid_owners:
            continue
        matched = [path for path in files if rule.matches(path)]
        if not matched:
            dead.append(DeadRule(rule.line, rule.pattern, "unmatched"))
        elif all(winners[path] is not rule for path in matched):
            overriding = tuple(sorted({winners[path].line for path in matched}))
            dead.append(DeadRule(rule.line, rule.pattern, "shadowed", overriding))

    return CoverageReport(assignments, unowned, tuple(dead), invalid, owner_counts)


def _effective_rule(rules: tuple[OwnerRule, ...], path: str) -> OwnerRule | None:
    for rule in reversed(rules):
        if not rule.invalid_owners and rule.matches(path):
            return rule
    return None


def _matches(pattern: str, path: str) -> bool:
    body = pattern[1:] if pattern.startswith("\\#") else pattern
    dir_only = body.endswith("/")
    anchored = "/" in body.rstrip("/")
    body = body.strip("/")
    if not body:
        return False
    regex = _compile(body, anchored)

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
        at_segment_start = i == 0 or body[i - 1] == "/"
        if at_segment_start and body.startswith("**/", i):
            out.append("(?:.*/)?")
            i += 3
        elif at_segment_start and body.startswith("**", i) and i + 2 == len(body):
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
