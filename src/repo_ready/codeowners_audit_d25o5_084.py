"""Audit ``CODEOWNERS`` coverage of a repository file list.

``parse_rules`` reads ``CODEOWNERS`` text into ordered :class:`OwnerRule`
entries, ``resolve_owners`` applies GitHub's *last match wins* precedence to a
single path, and ``audit_coverage`` resolves a whole file list, reporting
unowned files, shadowed (dead) rules, invalid owner handles, per-owner file
counts, and the coverage percentage.

Pattern semantics follow the gitignore subset GitHub supports:

- a pattern containing ``/`` anywhere but at the end is anchored at the
  repository root; otherwise it matches at any depth;
- a trailing ``/`` matches a directory and everything beneath it;
- a pattern naming a directory owns its whole subtree, except that a final
  ``*`` segment (``docs/*``) matches direct children only;
- ``*`` and ``?`` never cross ``/``; ``**`` segments span any depth.

As on GitHub, a rule with an invalid owner handle is ignored when resolving.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass

_HANDLE_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9]){0,38}(?:/[A-Za-z0-9][A-Za-z0-9_.-]*)?$")
_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+$")


def is_valid_owner(handle: str) -> bool:
    """Return ``True`` for ``@user``, ``@org/team``, or an email address."""
    return bool(_HANDLE_RE.match(handle) or _EMAIL_RE.match(handle))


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
        """Return ``True`` when the pattern matches repository-relative ``path``."""
        return match_pattern(self.pattern, path)


@dataclass(frozen=True)
class InvalidOwner:
    line: int
    pattern: str
    owner: str


@dataclass(frozen=True)
class DeadRule:
    """A rule that matches files but is overridden for every one of them."""

    rule: OwnerRule
    shadowed_by: tuple[int, ...]


@dataclass(frozen=True)
class CoverageReport:
    """Result of :func:`audit_coverage`; every collection is deterministically sorted.

    ``assignments`` maps each de-duplicated path to its effective owners.
    ``owner_counts`` pairs each owner with the number of files it owns, ordered
    by descending count, then owner name.
    """

    assignments: tuple[tuple[str, tuple[str, ...]], ...]
    unowned: tuple[str, ...]
    dead_rules: tuple[DeadRule, ...]
    invalid_owners: tuple[InvalidOwner, ...]
    owner_counts: tuple[tuple[str, int], ...]

    @property
    def total_files(self) -> int:
        return len(self.assignments)

    @property
    def owned_files(self) -> int:
        return self.total_files - len(self.unowned)

    @property
    def coverage_percent(self) -> float:
        """Share of files with an owner, rounded to two decimals; 100 when empty."""
        if not self.total_files:
            return 100.0
        return round(100 * self.owned_files / self.total_files, 2)


def parse_rules(content: str) -> tuple[OwnerRule, ...]:
    """Parse ``CODEOWNERS`` text into rules in file order.

    Blank lines and comments are skipped; a token starting with ``#`` ends the
    line, and ``\\#`` escapes a pattern that begins with ``#``.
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
    """Return the owners from the last valid rule matching ``path``, or ``()``."""
    rule = _winning_rule(tuple(rules), _normalize(path))
    return rule.owners if rule else ()


def audit_coverage(content: str, paths: Iterable[str]) -> CoverageReport:
    """Resolve owners for every path in ``paths`` and audit the ``CODEOWNERS`` text."""
    rules = parse_rules(content)
    files = sorted(set(map(_normalize, paths)))

    winners = {path: _winning_rule(rules, path) for path in files}
    assignments = tuple((path, rule.owners if rule else ()) for path, rule in winners.items())
    unowned = tuple(path for path, owners in assignments if not owners)

    dead_rules = []
    for rule in rules:
        if rule.invalid_owners:
            continue
        matched = [path for path in files if rule.matches(path)]
        if matched and all(winners[path] is not rule for path in matched):
            shadowed_by = tuple(sorted({winners[path].line for path in matched}))
            dead_rules.append(DeadRule(rule, shadowed_by))

    invalid = tuple(
        InvalidOwner(rule.line, rule.pattern, owner)
        for rule in rules
        for owner in rule.invalid_owners
    )

    counts = Counter(owner for _, owners in assignments for owner in set(owners))
    owner_counts = tuple(sorted(counts.items(), key=lambda item: (-item[1], item[0])))

    return CoverageReport(assignments, unowned, tuple(dead_rules), invalid, owner_counts)


def match_pattern(pattern: str, path: str) -> bool:
    """Return ``True`` when CODEOWNERS ``pattern`` matches ``path``."""
    body = pattern[1:] if pattern.startswith("\\#") else pattern
    dir_only = body.endswith("/")
    body = body.strip("/")
    if not body:
        return False
    anchored = pattern.startswith("/") or "/" in body
    regex = _compile(body, anchored)

    parts = _normalize(path).split("/")
    candidates = ["/".join(parts[:end]) for end in range(1, len(parts))]
    if not dir_only:
        if body == "*" or body.endswith("/*"):
            candidates = []
        candidates.append("/".join(parts))
    return any(regex.fullmatch(candidate) for candidate in candidates)


def _winning_rule(rules: tuple[OwnerRule, ...], path: str) -> OwnerRule | None:
    for rule in reversed(rules):
        if not rule.invalid_owners and rule.matches(path):
            return rule
    return None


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


def _normalize(path: str) -> str:
    return path.replace("\\", "/").strip("/")
