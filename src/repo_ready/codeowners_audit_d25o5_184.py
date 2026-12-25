"""Parse GitHub ``CODEOWNERS`` files and audit ownership coverage.

``parse_codeowners`` turns the file into ordered :class:`OwnerRule` entries,
``resolve_rule`` / ``resolve_owners`` apply *last match wins* precedence to a
repository path, and ``audit_coverage`` reports, for a list of repository
files, the effective owners, unowned paths, dead rules, invalid owner
handles, per-owner file counts, and the coverage percentage.

Pattern semantics follow the gitignore-style subset GitHub supports:

- a pattern containing a ``/`` (other than a trailing one) is anchored at the
  repository root; otherwise it matches at any depth;
- a trailing ``/`` matches everything beneath that directory;
- a pattern naming a directory also owns everything beneath it, except that a
  final ``*`` segment (``docs/*``) only matches direct children;
- ``*`` and ``?`` never cross ``/``; ``**`` spans any number of directories.

As on GitHub, a line with an invalid owner handle is ignored when resolving,
and a matching rule without owners leaves the path unowned.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from functools import lru_cache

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
    def invalid_owners(self) -> tuple[str, ...]:
        """Return owner tokens that are not ``@user``, ``@org/team``, or an email."""
        return tuple(owner for owner in self.owners if not is_valid_owner(owner))

    @property
    def anchored(self) -> bool:
        """Return ``True`` when the pattern only matches from the repository root."""
        return "/" in _pattern_body(self.pattern).rstrip("/")

    def matches(self, path: str) -> bool:
        """Return ``True`` when the pattern matches repository ``path``."""
        return _compile(self.pattern).fullmatch(path) is not None


@dataclass(frozen=True)
class InvalidOwner:
    line: int
    pattern: str
    owner: str


@dataclass(frozen=True)
class DeadRule:
    """A valid rule that is the effective rule for no file.

    ``shadowed_by`` lists the lines of the later rules that win for every file
    the rule matches; it is empty when the rule matches no file at all.
    """

    rule: OwnerRule
    shadowed_by: tuple[int, ...]


@dataclass(frozen=True)
class CoverageReport:
    """Result of :func:`audit_coverage`.

    ``owners_by_path`` maps every de-duplicated file, in sorted order, to its
    effective owners (``()`` when unowned).  ``owner_file_counts`` pairs each
    owner with the number of files it owns, sorted by count descending, then
    owner.  ``coverage_percent`` is rounded to two decimals and is ``100.0``
    for an empty file list.
    """

    owners_by_path: dict[str, tuple[str, ...]]
    unowned: tuple[str, ...]
    dead_rules: tuple[DeadRule, ...]
    invalid_owners: tuple[InvalidOwner, ...]
    owner_file_counts: tuple[tuple[str, int], ...]

    @property
    def coverage_percent(self) -> float:
        total = len(self.owners_by_path)
        if not total:
            return 100.0
        return round(100 * (total - len(self.unowned)) / total, 2)


def is_valid_owner(token: str) -> bool:
    """Return ``True`` for ``@user``, ``@org/team``, or an email address."""
    return any(regex.match(token) for regex in (_USER_RE, _TEAM_RE, _EMAIL_RE))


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


def resolve_rule(rules: Iterable[OwnerRule], path: str) -> OwnerRule | None:
    """Return the last valid rule matching ``path``, or ``None``."""
    path = repo_path(path)
    for rule in reversed(tuple(rules)):
        if not rule.invalid_owners and rule.matches(path):
            return rule
    return None


def resolve_owners(rules: Iterable[OwnerRule], path: str) -> tuple[str, ...]:
    """Return the effective owners of ``path`` (``()`` when unowned)."""
    rule = resolve_rule(rules, path)
    return rule.owners if rule else ()


def audit_coverage(content: str, files: Iterable[str]) -> CoverageReport:
    """Audit ``CODEOWNERS`` text against a list of repository files."""
    rules = parse_codeowners(content)
    paths = sorted(set(map(repo_path, files)))

    winners = {path: resolve_rule(rules, path) for path in paths}
    owners_by_path = {path: rule.owners if rule else () for path, rule in winners.items()}
    unowned = tuple(path for path, owners in owners_by_path.items() if not owners)

    dead_rules = []
    for rule in rules:
        if rule.invalid_owners:
            continue
        matched = [path for path in paths if rule.matches(path)]
        if all(winners[path] is not rule for path in matched):
            shadowed_by = sorted({winners[path].line for path in matched})
            dead_rules.append(DeadRule(rule, tuple(shadowed_by)))

    invalid_owners = tuple(
        InvalidOwner(rule.line, rule.pattern, owner)
        for rule in rules
        for owner in rule.invalid_owners
    )

    counts = Counter(owner for owners in owners_by_path.values() for owner in set(owners))
    owner_file_counts = tuple(sorted(counts.items(), key=lambda item: (-item[1], item[0])))

    return CoverageReport(
        owners_by_path, unowned, tuple(dead_rules), invalid_owners, owner_file_counts
    )


def _pattern_body(pattern: str) -> str:
    return pattern[1:] if pattern.startswith("\\#") else pattern


@lru_cache(maxsize=None)
def _compile(pattern: str) -> re.Pattern[str]:
    body = _pattern_body(pattern)
    dir_only = body.endswith("/")
    anchored = "/" in body.rstrip("/")
    body = body.strip("/")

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

    if dir_only:
        out.append("/.*")
    elif not (body == "*" or body.endswith("/*")):
        out.append("(?:/.*)?")
    return re.compile("".join(out))
