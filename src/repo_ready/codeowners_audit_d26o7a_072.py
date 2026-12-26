"""Parse GitHub ``CODEOWNERS`` files and audit ownership coverage.

``parse_rules`` turns ``CODEOWNERS`` text into ordered :class:`Rule` entries,
``match_pattern`` decides whether a pattern covers a repository path, and
``audit`` resolves the effective owners of every file (last match wins) and
reports unowned files, dead rules, invalid owner handles, per-owner file
counts, and the coverage percentage.

Pattern semantics (the gitignore subset GitHub supports):

- ``#`` starts a comment, at the start of a line or as a separate token;
- a pattern with no ``/`` except a trailing one matches at any depth
  (unanchored); any other pattern is anchored at the repository root;
- a pattern naming a directory owns everything beneath it, and a trailing
  ``/`` restricts the pattern to directories;
- ``*`` and ``?`` never cross ``/``, and a final ``/*`` segment only matches
  direct children; ``**/`` and a trailing ``/**`` span any number of
  directories.

As on GitHub, a line containing an invalid owner handle is ignored when
resolving ownership, and a matching rule without owners leaves files unowned.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass

_USER_RE = re.compile(r"@[A-Za-z0-9](?:-?[A-Za-z0-9]){0,38}")
_TEAM_RE = re.compile(r"@[A-Za-z0-9](?:-?[A-Za-z0-9]){0,38}/[A-Za-z0-9][A-Za-z0-9_.-]*")
_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+")


@dataclass(frozen=True)
class Rule:
    """One ``pattern owner...`` line; ``line`` is its 1-based line number."""

    line: int
    pattern: str
    owners: tuple[str, ...]

    @property
    def invalid_owners(self) -> tuple[str, ...]:
        """Return owner tokens that are not ``@user``, ``@org/team`` or an email."""
        return tuple(owner for owner in self.owners if not is_valid_owner(owner))

    def matches(self, path: str) -> bool:
        return match_pattern(self.pattern, path)


@dataclass(frozen=True)
class DeadRule:
    """A valid rule that is the effective rule for no file.

    ``overridden_by`` lists the lines of the later rules that win for every
    file the rule matches; it is empty when the rule matches no file at all.
    """

    rule: Rule
    overridden_by: tuple[int, ...]


@dataclass(frozen=True)
class AuditReport:
    """Result of :func:`audit`; every collection is deterministically ordered.

    ``owners`` maps each file (sorted) to its effective owners, ``()`` when
    unowned.  ``owner_counts`` maps each owner (sorted) to the number of files
    it owns.
    """

    owners: dict[str, tuple[str, ...]]
    unowned: tuple[str, ...]
    dead_rules: tuple[DeadRule, ...]
    invalid_rules: tuple[Rule, ...]
    owner_counts: dict[str, int]

    @property
    def coverage_percent(self) -> float:
        """Share of owned files as a percentage rounded to two decimals.

        A repository without files is fully covered.
        """
        if not self.owners:
            return 100.0
        owned = len(self.owners) - len(self.unowned)
        return round(100 * owned / len(self.owners), 2)


def is_valid_owner(token: str) -> bool:
    """Return ``True`` for ``@user``, ``@org/team`` or an email address."""
    return any(regex.fullmatch(token) for regex in (_USER_RE, _TEAM_RE, _EMAIL_RE))


def parse_rules(content: str) -> tuple[Rule, ...]:
    """Parse ``CODEOWNERS`` text into rules in file order.

    Blank and comment lines are skipped, a token starting with ``#`` ends the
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
        rules.append(Rule(number, pattern, tuple(owners)))
    return tuple(rules)


def match_pattern(pattern: str, path: str) -> bool:
    """Return ``True`` when ``pattern`` covers repository-relative ``path``."""
    body = pattern[1:] if pattern.startswith("\\#") else pattern
    dir_only = body.endswith("/")
    body = body.strip("/")
    if not body:
        return False
    anchored = pattern.startswith("/") or "/" in body
    regex = _compile(body, anchored)

    parts = path.strip("/").split("/")
    candidates = ["/".join(parts[:end]) for end in range(1, len(parts))]
    if not dir_only:
        if body == "*" or body.endswith("/*"):
            candidates = []
        candidates.append("/".join(parts))
    return any(regex.fullmatch(candidate) for candidate in candidates)


def effective_rule(rules: Iterable[Rule], path: str) -> Rule | None:
    """Return the last valid rule matching ``path``, or ``None``."""
    for rule in reversed(tuple(rules)):
        if not rule.invalid_owners and rule.matches(path):
            return rule
    return None


def resolve_owners(rules: Iterable[Rule], path: str) -> tuple[str, ...]:
    """Return the effective owners of ``path``; ``()`` when unowned."""
    rule = effective_rule(rules, path)
    return rule.owners if rule else ()


def audit(content: str, files: Iterable[str]) -> AuditReport:
    """Audit ``CODEOWNERS`` text against the repository's file list."""
    rules = parse_rules(content)
    paths = sorted({path.strip("/") for path in files})

    winners = {path: effective_rule(rules, path) for path in paths}
    owners = {path: rule.owners if rule else () for path, rule in winners.items()}
    unowned = tuple(path for path, found in owners.items() if not found)
    counts = Counter(owner for found in owners.values() for owner in set(found))

    valid_rules = [rule for rule in rules if not rule.invalid_owners]
    winning_rules = {id(rule) for rule in winners.values() if rule}
    dead_rules = []
    for rule in valid_rules:
        if id(rule) in winning_rules:
            continue
        overriding = {winners[path].line for path in paths if rule.matches(path)}
        dead_rules.append(DeadRule(rule, tuple(sorted(overriding))))

    return AuditReport(
        owners=owners,
        unowned=unowned,
        dead_rules=tuple(dead_rules),
        invalid_rules=tuple(rule for rule in rules if rule.invalid_owners),
        owner_counts=dict(sorted(counts.items())),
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
