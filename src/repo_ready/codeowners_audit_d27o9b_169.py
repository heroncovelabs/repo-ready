"""Audit GitHub ``CODEOWNERS`` coverage of a repository file list.

``parse_rules`` turns ``CODEOWNERS`` text into ordered :class:`OwnerRule`
entries, ``effective_owners`` applies GitHub's *last match wins* precedence to
one path, and ``audit_coverage`` reports unowned files, dead rules, invalid
owner handles, per-owner file counts, and the coverage percentage.

Pattern semantics follow the gitignore subset GitHub supports:

- a pattern with a leading or inner ``/`` is anchored at the repository root,
  otherwise it matches at any depth;
- a trailing ``/`` matches a directory, i.e. every file beneath it;
- a pattern naming a directory also owns everything beneath it, except that a
  final ``*`` segment (``docs/*``) matches direct children only;
- ``*`` and ``?`` never cross ``/``; ``**`` segments span any directories.

As on GitHub, a rule with an invalid owner handle is ignored when resolving,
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
    def invalid_owners(self) -> tuple[str, ...]:
        """Return owner tokens that are not ``@user``, ``@org/team`` or an email."""
        return tuple(owner for owner in self.owners if not is_valid_owner(owner))

    def matches(self, path: str) -> bool:
        """Return ``True`` when the rule's pattern matches repository ``path``."""
        return match_pattern(self.pattern, path)


@dataclass(frozen=True)
class DeadRule:
    """A valid rule that never decides ownership of any file.

    ``reason`` is ``"unmatched"`` when no file matches the pattern, or
    ``"shadowed"`` when later rules override it for every file it matches;
    ``shadowed_by`` then lists the overriding line numbers.
    """

    rule: OwnerRule
    reason: str
    shadowed_by: tuple[int, ...] = ()


@dataclass(frozen=True)
class InvalidOwner:
    """An owner handle that is not a valid user, team, or email."""

    line: int
    owner: str


@dataclass(frozen=True)
class CoverageReport:
    """Result of :func:`audit_coverage`.

    ``owners`` maps every de-duplicated file, in sorted order, to its effective
    owners.  ``owner_counts`` holds ``(owner, file count)`` pairs sorted by
    descending count, then owner.
    """

    owners: dict[str, tuple[str, ...]]
    unowned: tuple[str, ...]
    dead_rules: tuple[DeadRule, ...]
    invalid_owners: tuple[InvalidOwner, ...]
    owner_counts: tuple[tuple[str, int], ...]

    @property
    def coverage_percent(self) -> float:
        """Percent of files with an owner, rounded to 2 decimals; 100 when empty."""
        if not self.owners:
            return 100.0
        owned = len(self.owners) - len(self.unowned)
        return round(100 * owned / len(self.owners), 2)


def is_valid_owner(token: str) -> bool:
    """Return ``True`` for ``@user``, ``@org/team``, or an email address."""
    return bool(_USER_RE.match(token) or _TEAM_RE.match(token) or _EMAIL_RE.match(token))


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


def match_pattern(pattern: str, path: str) -> bool:
    """Return ``True`` when ``CODEOWNERS`` ``pattern`` matches file ``path``."""
    body = pattern[1:] if pattern.startswith("\\#") else pattern
    dir_only = body.endswith("/")
    anchored = body.startswith("/") or "/" in body.strip("/")
    body = body.strip("/")
    if not body:
        return False
    regex = _compile(body, anchored)

    parts = repo_path(path).split("/")
    candidates = ["/".join(parts[:end]) for end in range(1, len(parts))]
    if not dir_only:
        if body == "*" or body.endswith("/*"):
            candidates = []
        candidates.append("/".join(parts))
    return any(regex.fullmatch(candidate) for candidate in candidates)


def effective_owners(rules: Iterable[OwnerRule], path: str) -> tuple[str, ...]:
    """Return the owners of ``path`` from the last matching valid rule, or ``()``."""
    rule = _winning_rule(tuple(rules), path)
    return rule.owners if rule else ()


def audit_coverage(content: str, files: Iterable[str]) -> CoverageReport:
    """Audit ``CODEOWNERS`` text against a repository file list."""
    rules = parse_rules(content)
    paths = sorted(set(map(repo_path, files)))

    winners = {path: _winning_rule(rules, path) for path in paths}
    owners = {path: rule.owners if rule else () for path, rule in winners.items()}
    unowned = tuple(path for path in paths if not owners[path])

    dead_rules = []
    for rule in rules:
        if rule.invalid_owners:
            continue
        matched = [path for path in paths if rule.matches(path)]
        if not matched:
            dead_rules.append(DeadRule(rule, "unmatched"))
        elif all(winners[path] is not rule for path in matched):
            overriding = sorted({winners[path].line for path in matched})
            dead_rules.append(DeadRule(rule, "shadowed", tuple(overriding)))

    invalid = tuple(
        InvalidOwner(rule.line, owner) for rule in rules for owner in rule.invalid_owners
    )
    counts = Counter(owner for path in paths for owner in dict.fromkeys(owners[path]))
    owner_counts = tuple(sorted(counts.items(), key=lambda item: (-item[1], item[0])))
    return CoverageReport(owners, unowned, tuple(dead_rules), invalid, owner_counts)


def _winning_rule(rules: tuple[OwnerRule, ...], path: str) -> OwnerRule | None:
    for rule in reversed(rules):
        if not rule.invalid_owners and rule.matches(path):
            return rule
    return None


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
