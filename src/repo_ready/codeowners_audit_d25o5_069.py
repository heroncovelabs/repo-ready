"""Audit how well a GitHub ``CODEOWNERS`` file covers a repository's files.

``parse_rules`` reads ``CODEOWNERS`` text into ordered :class:`OwnerRule`
entries, ``effective_owners`` resolves one path with GitHub's *last match wins*
precedence, and ``audit_coverage`` resolves a whole file list, reporting
unowned paths, dead rules, invalid owner handles, per-owner file counts, and
the coverage percentage.

Pattern semantics follow the gitignore subset GitHub supports:

- a pattern containing a ``/`` other than a trailing one is anchored at the
  repository root; otherwise it matches at any depth;
- a pattern naming a directory owns everything beneath it, and a trailing
  ``/`` restricts the pattern to directories;
- ``*`` and ``?`` never cross ``/``, while ``**`` spans any number of
  directories.

As on GitHub, a line with an invalid owner handle is ignored when resolving,
and a matching rule without owners leaves the path unowned.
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
        return "/" in self.pattern.rstrip("/")

    @property
    def invalid_owners(self) -> tuple[str, ...]:
        """Return the owner handles that are not a user, team, or email."""
        return tuple(owner for owner in self.owners if not is_valid_owner(owner))

    def matches(self, path: str) -> bool:
        """Return ``True`` when the pattern matches repository file ``path``."""
        body = self.pattern.removeprefix("\\")
        dir_only = body.endswith("/")
        body = body.strip("/")
        if not body:
            return False
        regex = re.compile(("" if self.anchored else "(?:.*/)?") + _glob_to_regex(body))
        parts = path.split("/")
        # Directory prefixes own everything beneath them; the file itself only
        # matches patterns that are not restricted to directories.
        candidates = ["/".join(parts[:end]) for end in range(1, len(parts))]
        if not dir_only:
            candidates.append(path)
        return any(regex.fullmatch(candidate) for candidate in candidates)


@dataclass(frozen=True)
class DeadRule:
    """A rule that never decides ownership.

    ``reason`` is ``"no-match"`` when the pattern matches no file, or
    ``"shadowed"`` when every file it matches is claimed by later rules
    (listed in ``shadowed_by`` by line number).
    """

    rule: OwnerRule
    reason: str
    shadowed_by: tuple[int, ...] = ()


@dataclass(frozen=True)
class InvalidOwner:
    """An owner handle on ``line`` that GitHub would reject."""

    line: int
    handle: str


@dataclass(frozen=True)
class CoverageReport:
    """Result of :func:`audit_coverage`; every collection is sorted.

    ``assignments`` maps each de-duplicated file to its effective owners,
    ``owner_counts`` pairs each owner with the number of files it owns, and
    ``coverage_percent`` is the owned share rounded to two decimals (``100.0``
    for an empty file list).
    """

    assignments: tuple[tuple[str, tuple[str, ...]], ...]
    unowned: tuple[str, ...]
    dead_rules: tuple[DeadRule, ...]
    invalid_owners: tuple[InvalidOwner, ...]
    owner_counts: tuple[tuple[str, int], ...]

    @property
    def coverage_percent(self) -> float:
        if not self.assignments:
            return 100.0
        owned = len(self.assignments) - len(self.unowned)
        return round(100 * owned / len(self.assignments), 2)


def is_valid_owner(handle: str) -> bool:
    """Return ``True`` for ``@user``, ``@org/team``, or an email address."""
    return any(regex.match(handle) for regex in (_USER_RE, _TEAM_RE, _EMAIL_RE))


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


def effective_owners(rules: Iterable[OwnerRule], path: str) -> tuple[str, ...]:
    """Return the owners of ``path`` from the last matching valid rule, or ``()``."""
    rule = _winning_rule(tuple(rules), repo_path(path))
    return rule.owners if rule else ()


def audit_coverage(content: str, files: Iterable[str]) -> CoverageReport:
    """Resolve ownership of ``files`` against ``CODEOWNERS`` text."""
    rules = parse_rules(content)
    paths = sorted(set(map(repo_path, files)))
    valid_rules = [rule for rule in rules if not rule.invalid_owners]

    winners = {path: _winning_rule(rules, path) for path in paths}
    assignments = tuple((path, rule.owners if rule else ()) for path, rule in winners.items())
    unowned = tuple(path for path, owners in assignments if not owners)
    counts = Counter(owner for _, owners in assignments for owner in owners)

    dead_rules = []
    for rule in valid_rules:
        matched = [path for path in paths if rule.matches(path)]
        if not matched:
            dead_rules.append(DeadRule(rule, "no-match"))
        elif all(winners[path] is not rule for path in matched):
            later = sorted({winners[path].line for path in matched})
            dead_rules.append(DeadRule(rule, "shadowed", tuple(later)))

    invalid = tuple(
        InvalidOwner(rule.line, handle) for rule in rules for handle in rule.invalid_owners
    )
    return CoverageReport(
        assignments=assignments,
        unowned=unowned,
        dead_rules=tuple(dead_rules),
        invalid_owners=invalid,
        owner_counts=tuple(sorted(counts.items())),
    )


def _winning_rule(rules: tuple[OwnerRule, ...], path: str) -> OwnerRule | None:
    for rule in reversed(rules):
        if not rule.invalid_owners and rule.matches(path):
            return rule
    return None


def _glob_to_regex(body: str) -> str:
    out = []
    i = 0
    while i < len(body):
        if body.startswith("**/", i):
            out.append("(?:.*/)?")
            i += 3
        elif body.startswith("**", i):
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
    return "".join(out)
