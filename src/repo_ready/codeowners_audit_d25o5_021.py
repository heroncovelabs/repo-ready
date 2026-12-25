"""Parse GitHub ``CODEOWNERS`` files and audit ownership coverage.

``parse_codeowners`` turns the file into ordered :class:`OwnerRule` entries;
``resolve_owners`` applies GitHub's *last match wins* precedence to one
repository path; ``audit_coverage`` resolves a whole file list and reports
unowned paths, dead rules, invalid owner handles, per-owner file counts, and
the coverage percentage.

Pattern semantics (the gitignore subset GitHub supports):

- a pattern with a leading or inner ``/`` is anchored at the repository root,
  otherwise it matches at any depth;
- a trailing ``/`` matches a directory and everything beneath it;
- a pattern naming a directory also owns everything beneath it, except that a
  final ``*`` segment (``docs/*``) matches direct children only;
- ``*`` and ``?`` never cross ``/``; ``**`` as a whole segment spans any
  number of directories.

As on GitHub, a rule with an invalid owner handle is ignored when resolving,
and a rule with no owners leaves the paths it wins unowned.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass

from .models import repo_path

_MAX_HANDLE_LENGTH = 39
_USER_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9])*$")
_TEAM_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9])*/[A-Za-z0-9][A-Za-z0-9_.-]*$")
_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+$")


def is_valid_owner(handle: str) -> bool:
    """Return ``True`` for ``@user``, ``@org/team``, or an email address."""
    if _USER_RE.match(handle):
        return len(handle) - 1 <= _MAX_HANDLE_LENGTH
    if _TEAM_RE.match(handle):
        return handle.index("/") - 1 <= _MAX_HANDLE_LENGTH
    return bool(_EMAIL_RE.match(handle))


@dataclass(frozen=True)
class OwnerRule:
    """One ``pattern owner...`` line; ``line`` is its 1-based line number."""

    line: int
    pattern: str
    owners: tuple[str, ...]

    @property
    def anchored(self) -> bool:
        """Return ``True`` when the pattern only matches from the repo root."""
        return "/" in self.pattern.rstrip("/")

    @property
    def invalid_owners(self) -> tuple[str, ...]:
        """Return the owner handles that are not a user, team, or email."""
        return tuple(owner for owner in self.owners if not is_valid_owner(owner))

    def matches(self, path: str) -> bool:
        """Return ``True`` when the pattern matches repository ``path``."""
        return _matches(self.pattern, path)


@dataclass(frozen=True)
class DeadRule:
    """A rule that never decides ownership of any audited path.

    ``reason`` is ``"unmatched"`` when the rule matches no path, or
    ``"shadowed"`` when every path it matches is won by a later rule;
    ``shadowed_by`` lists the line numbers of those later rules.
    """

    rule: OwnerRule
    reason: str
    shadowed_by: tuple[int, ...] = ()


@dataclass(frozen=True)
class InvalidOwner:
    """An owner handle on ``line`` that GitHub would reject."""

    line: int
    owner: str


@dataclass(frozen=True)
class CoverageReport:
    """Result of :func:`audit_coverage`.

    ``owners`` maps every audited path (sorted, de-duplicated) to its
    effective owners.  ``owner_counts`` holds ``(owner, files)`` pairs sorted
    by descending count, then owner.  ``coverage_percent`` is the owned share
    of paths rounded to two decimals, and ``100.0`` when there are no paths.
    """

    rules: tuple[OwnerRule, ...]
    owners: dict[str, tuple[str, ...]]
    unowned: tuple[str, ...]
    dead_rules: tuple[DeadRule, ...]
    invalid_owners: tuple[InvalidOwner, ...]
    owner_counts: tuple[tuple[str, int], ...]
    coverage_percent: float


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
    """Resolve ownership of ``paths`` under ``CODEOWNERS`` text ``content``.

    Rules with invalid owner handles are reported as such and excluded from
    the dead-rule analysis, since GitHub ignores them anyway.
    """
    rules = parse_codeowners(content)
    files = sorted(set(map(repo_path, paths)))

    winners = {path: _winning_rule(rules, path) for path in files}
    owners = {path: rule.owners if rule else () for path, rule in winners.items()}
    unowned = tuple(path for path in files if not owners[path])

    dead_rules = []
    for rule in rules:
        if rule.invalid_owners:
            continue
        matched = [path for path in files if rule.matches(path)]
        if not matched:
            dead_rules.append(DeadRule(rule, "unmatched"))
        elif all(winners[path] is not rule for path in matched):
            shadowed_by = sorted({winners[path].line for path in matched})
            dead_rules.append(DeadRule(rule, "shadowed", tuple(shadowed_by)))

    invalid = tuple(
        InvalidOwner(rule.line, owner) for rule in rules for owner in rule.invalid_owners
    )

    counts = Counter(owner for path in files for owner in set(owners[path]))
    owner_counts = tuple(sorted(counts.items(), key=lambda item: (-item[1], item[0])))

    owned = len(files) - len(unowned)
    coverage = round(100 * owned / len(files), 2) if files else 100.0

    return CoverageReport(
        rules, owners, unowned, tuple(dead_rules), invalid, owner_counts, coverage
    )


def _winning_rule(rules: tuple[OwnerRule, ...], path: str) -> OwnerRule | None:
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
    segments = body.split("/")
    for index, segment in enumerate(segments):
        last = index == len(segments) - 1
        if segment == "**":
            out.append(".*" if last else "(?:.*/)?")
            continue
        for char in segment:
            if char == "*":
                out.append("[^/]*")
            elif char == "?":
                out.append("[^/]")
            else:
                out.append(re.escape(char))
        if not last:
            out.append("/")
    return re.compile("".join(out))
