"""Parse GitHub ``CODEOWNERS`` rules and audit ownership coverage of a file list.

``parse_rules`` turns ``CODEOWNERS`` text into ordered :class:`OwnerRule`
entries, ``effective_owners`` resolves one path with *last match wins*
precedence, and ``audit_coverage`` reports unowned paths, dead rules, invalid
owner handles, per-owner file counts, and the coverage percentage.

Pattern semantics (the gitignore subset GitHub supports):

- a pattern with a leading or inner ``/`` is anchored at the repository root,
  otherwise it matches at any depth;
- a trailing ``/`` matches a directory and everything beneath it;
- a pattern naming a directory also owns everything beneath it, except a final
  ``*`` segment (``docs/*``), which only matches direct children;
- ``*`` and ``?`` never cross ``/``; ``**`` segments span any number of
  directories.

Like GitHub, a rule with an invalid owner handle is ignored when resolving.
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
_GLOB_CHARS = {"*": "[^/]*", "?": "[^/]"}


def is_valid_owner(handle: str) -> bool:
    """Return ``True`` for ``@user``, ``@org/team``, or an email address."""
    return bool(_USER_RE.match(handle) or _TEAM_RE.match(handle) or _EMAIL_RE.match(handle))


@dataclass(frozen=True)
class OwnerRule:
    """One ``pattern owner...`` line; ``line`` is its 1-based line number."""

    line: int
    pattern: str
    owners: tuple[str, ...]

    @property
    def invalid_owners(self) -> tuple[str, ...]:
        return tuple(owner for owner in self.owners if not is_valid_owner(owner))

    def matches(self, path: str) -> bool:
        """Return ``True`` when the pattern matches repository ``path``."""
        return _matches(self.pattern, path)


@dataclass(frozen=True)
class DeadRule:
    """A rule that is the effective rule for no file.

    ``shadowed_by`` lists the lines of the later rules that override it for
    every path it matches; it is empty when the rule matches no path at all.
    """

    rule: OwnerRule
    shadowed_by: tuple[int, ...]


@dataclass(frozen=True)
class InvalidOwner:
    line: int
    pattern: str
    handle: str


@dataclass(frozen=True)
class CoverageReport:
    """Result of :func:`audit_coverage`; every collection is sorted.

    ``assignments`` maps each owned path to its effective owners and
    ``owner_counts`` maps each owner to the number of files it owns.
    ``coverage_percent`` is rounded to two decimals and is ``100.0`` for an
    empty file list.
    """

    assignments: dict[str, tuple[str, ...]]
    unowned: tuple[str, ...]
    dead_rules: tuple[DeadRule, ...]
    invalid_owners: tuple[InvalidOwner, ...]
    owner_counts: dict[str, int]
    coverage_percent: float


def parse_rules(content: str) -> tuple[OwnerRule, ...]:
    """Parse ``CODEOWNERS`` text into rules in file order.

    Blank lines and comments are skipped; a token starting with ``#`` ends the
    line and ``\\#`` escapes a pattern that starts with ``#``.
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
    """Return the owners from the last valid rule matching ``path``, or ``()``."""
    rule = _winning_rule(tuple(rules), repo_path(path))
    return rule.owners if rule else ()


def audit_coverage(content: str, files: Iterable[str]) -> CoverageReport:
    """Audit ``CODEOWNERS`` text against a repository file list."""
    rules = parse_rules(content)
    paths = sorted(set(map(repo_path, files)))

    winners = {path: _winning_rule(rules, path) for path in paths}
    assignments = {
        path: rule.owners for path, rule in winners.items() if rule and rule.owners
    }
    unowned = tuple(path for path in paths if path not in assignments)

    dead_rules = []
    for rule in rules:
        if rule.invalid_owners:
            continue
        matched = [path for path in paths if rule.matches(path)]
        if all(winners[path] is not rule for path in matched):
            shadowing = sorted({winners[path].line for path in matched})
            dead_rules.append(DeadRule(rule, tuple(shadowing)))

    invalid = tuple(
        InvalidOwner(rule.line, rule.pattern, handle)
        for rule in rules
        for handle in rule.invalid_owners
    )

    counts = Counter(owner for owners in assignments.values() for owner in owners)
    coverage = round(100 * len(assignments) / len(paths), 2) if paths else 100.0
    return CoverageReport(
        assignments=assignments,
        unowned=unowned,
        dead_rules=tuple(dead_rules),
        invalid_owners=invalid,
        owner_counts=dict(sorted(counts.items())),
        coverage_percent=coverage,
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
    for index, segment in enumerate(body.split("/")):
        last = index == body.count("/")
        if segment == "**":
            out.append(".*" if last else "(?:.*/)?")
            continue
        out.extend(_GLOB_CHARS.get(char, re.escape(char)) for char in segment)
        if not last:
            out.append("/")
    return re.compile("".join(out))
