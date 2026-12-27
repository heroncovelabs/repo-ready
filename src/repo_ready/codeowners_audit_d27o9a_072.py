"""Audit ownership coverage of a repository against a GitHub ``CODEOWNERS`` file.

``parse_codeowners`` reads the file into ordered :class:`OwnerRule` entries,
``resolve_owners`` applies GitHub's *last match wins* precedence to one path,
and ``audit_coverage`` resolves a whole file list, reporting unowned paths,
dead (shadowed or unmatched) rules, invalid owner handles, per-owner file
counts, and the coverage percentage.

Pattern semantics follow GitHub's gitignore-style subset:

- a pattern with a leading or inner ``/`` is anchored at the repository root,
  otherwise it matches at any depth;
- a pattern naming a directory owns everything beneath it, and a trailing
  ``/`` restricts it to directories;
- a final ``/*`` segment matches direct children only;
- ``*`` and ``?`` never cross ``/``, while ``**`` spans directories.

As on GitHub, a line with any invalid owner handle is ignored when resolving.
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


def is_valid_owner(handle: str) -> bool:
    """Return ``True`` for ``@user``, ``@org/team``, or an email address."""
    return any(regex.fullmatch(handle) for regex in (_USER_RE, _TEAM_RE, _EMAIL_RE))


@dataclass(frozen=True)
class OwnerRule:
    """One ``pattern owner...`` line; ``line`` is its 1-based line number."""

    line: int
    pattern: str
    owners: tuple[str, ...]

    @property
    def anchored(self) -> bool:
        """Return ``True`` when the pattern only matches from the repository root."""
        return "/" in _pattern_body(self.pattern).rstrip("/")

    @property
    def invalid_owners(self) -> tuple[str, ...]:
        return tuple(owner for owner in self.owners if not is_valid_owner(owner))

    def matches(self, path: str) -> bool:
        """Return ``True`` when the pattern matches repository-relative ``path``."""
        body = _pattern_body(self.pattern)
        dir_only = body.endswith("/")
        body = body.strip("/")
        if not body:
            return False
        regex = _compile(body, self.anchored)
        parts = path.split("/")
        candidates = [] if body == "*" or body.endswith("/*") else [
            "/".join(parts[:end]) for end in range(1, len(parts))
        ]
        if not dir_only:
            candidates.append(path)
        return any(regex.fullmatch(candidate) for candidate in candidates)


@dataclass(frozen=True)
class DeadRule:
    """A rule that never decides ownership of any audited path.

    ``shadowed_by`` lists the lines of the later rules that win every path the
    rule matches; it is empty when the rule matches no path at all.
    """

    rule: OwnerRule
    shadowed_by: tuple[int, ...]


@dataclass(frozen=True)
class InvalidOwner:
    line: int
    handle: str


@dataclass(frozen=True)
class CoverageReport:
    """Result of :func:`audit_coverage`; every collection is sorted."""

    owners_by_path: tuple[tuple[str, tuple[str, ...]], ...]
    unowned: tuple[str, ...]
    dead_rules: tuple[DeadRule, ...]
    invalid_owners: tuple[InvalidOwner, ...]
    owner_counts: tuple[tuple[str, int], ...]

    @property
    def total(self) -> int:
        return len(self.owners_by_path)

    @property
    def coverage_percent(self) -> float:
        """Share of paths with an owner, rounded to two decimals; 100 when empty."""
        if not self.total:
            return 100.0
        return round(100 * (self.total - len(self.unowned)) / self.total, 2)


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
    """Return the owners from the last valid rule matching ``path``, else ``()``."""
    rule = _winning_rule(tuple(rules), repo_path(path))
    return rule.owners if rule else ()


def audit_coverage(content: str, paths: Iterable[str]) -> CoverageReport:
    """Resolve ownership of ``paths`` under ``CODEOWNERS`` text ``content``."""
    rules = parse_codeowners(content)
    files = sorted(set(map(repo_path, paths)))

    winners = {path: _winning_rule(rules, path) for path in files}
    owners_by_path = tuple(
        (path, rule.owners if rule else ()) for path, rule in winners.items()
    )
    unowned = tuple(path for path, owners in owners_by_path if not owners)
    counts = Counter(owner for _, owners in owners_by_path for owner in owners)

    dead_rules = []
    for rule in rules:
        if rule.invalid_owners:
            continue
        matched = [path for path in files if rule.matches(path)]
        if all(winners[path] is not rule for path in matched):
            shadowed_by = sorted({winners[path].line for path in matched})
            dead_rules.append(DeadRule(rule, tuple(shadowed_by)))

    invalid_owners = tuple(
        InvalidOwner(rule.line, handle) for rule in rules for handle in rule.invalid_owners
    )
    return CoverageReport(
        owners_by_path=owners_by_path,
        unowned=unowned,
        dead_rules=tuple(dead_rules),
        invalid_owners=invalid_owners,
        owner_counts=tuple(sorted(counts.items())),
    )


def _winning_rule(rules: tuple[OwnerRule, ...], path: str) -> OwnerRule | None:
    for rule in reversed(rules):
        if not rule.invalid_owners and rule.matches(path):
            return rule
    return None


def _pattern_body(pattern: str) -> str:
    return pattern[1:] if pattern.startswith("\\#") else pattern


def _compile(body: str, anchored: bool) -> re.Pattern[str]:
    out = [] if anchored else ["(?:.*/)?"]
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
    return re.compile("".join(out))
