"""Parse GitHub ``CODEOWNERS`` files and audit ownership coverage.

``parse_codeowners`` turns the file into ordered :class:`OwnerRule` entries,
``effective_rule`` applies GitHub's *last match wins* precedence to one path,
and ``audit_coverage`` resolves a whole repository file list, reporting
unowned paths, dead rules that never take effect, invalid owner handles,
per-owner file counts, and the coverage percentage.

Pattern semantics follow the gitignore-style subset GitHub supports:

- a pattern with no ``/`` except a trailing one is unanchored and matches at
  any depth; any other pattern is anchored at the repository root;
- a pattern naming a directory owns everything beneath it, and a trailing
  ``/`` restricts it to directories;
- a final ``*`` segment (``docs/*``) matches direct children only;
- ``*`` and ``?`` never cross ``/``, while ``**`` spans directories.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

_USER_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9]){0,38}$")
_TEAM_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9]){0,38}/[A-Za-z0-9][A-Za-z0-9_.-]*$")
_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+$")


@dataclass(frozen=True)
class OwnerRule:
    """One ``pattern owner...`` line; ``line`` is its 1-based line number."""

    line: int
    pattern: str
    owners: tuple[str, ...]

    def matches(self, path: str) -> bool:
        """Return ``True`` when this rule's pattern matches repository ``path``."""
        return pattern_matches(self.pattern, path)


@dataclass(frozen=True)
class InvalidOwner:
    """An owner token that is not ``@user``, ``@org/team``, or an email."""

    line: int
    handle: str


@dataclass(frozen=True)
class DeadRule:
    """A rule that owns no file.

    ``reason`` is ``"shadowed"`` when the rule matches files but later rules
    win for all of them (``shadowed_by`` lists their line numbers), or
    ``"unmatched"`` when it matches no file at all.
    """

    rule: OwnerRule
    reason: str
    shadowed_by: tuple[int, ...] = ()


@dataclass(frozen=True)
class CoverageReport:
    """Result of :func:`audit_coverage`; every collection is sorted.

    ``assignments`` maps each file to its effective owners (``()`` if unowned).
    ``owner_counts`` pairs each owner with the number of files it owns, ordered
    by descending count then owner name.
    """

    assignments: tuple[tuple[str, tuple[str, ...]], ...]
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
        """Percentage of files with an owner, rounded to two decimals.

        An empty file list counts as fully covered.
        """
        if not self.total:
            return 100.0
        return round(100 * self.owned / self.total, 2)


def is_valid_owner(handle: str) -> bool:
    """Return ``True`` for ``@user``, ``@org/team``, or an email address."""
    return bool(_USER_RE.match(handle) or _TEAM_RE.match(handle) or _EMAIL_RE.match(handle))


def parse_codeowners(content: str) -> tuple[OwnerRule, ...]:
    """Parse ``CODEOWNERS`` text into rules in file order.

    Blank lines and comment lines are skipped, a token starting with ``#``
    ends the line, and ``\\#`` escapes a pattern that starts with ``#``.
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


def pattern_matches(pattern: str, path: str) -> bool:
    """Return ``True`` when CODEOWNERS ``pattern`` matches file ``path``."""
    path = _normalize(path)
    body = pattern[1:] if pattern.startswith("\\#") else pattern
    dir_only = body.endswith("/")
    anchored = body.startswith("/") or "/" in body.rstrip("/")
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


def effective_rule(rules: Sequence[OwnerRule], path: str) -> OwnerRule | None:
    """Return the last rule matching ``path``, or ``None`` if none matches."""
    for rule in reversed(rules):
        if rule.matches(path):
            return rule
    return None


def audit_coverage(rules: Sequence[OwnerRule], files: Iterable[str]) -> CoverageReport:
    """Resolve the owners of every file in ``files`` and audit ``rules``.

    A file is unowned when no rule matches it or the winning rule lists no
    owners.  Rules that never win for any file are reported as dead.
    """
    paths = sorted({_normalize(path) for path in files})
    winners = {path: effective_rule(rules, path) for path in paths}

    assignments = tuple((path, rule.owners if rule else ()) for path, rule in winners.items())
    unowned = tuple(path for path, owners in assignments if not owners)

    counts = Counter(owner for _, owners in assignments for owner in set(owners))
    owner_counts = tuple(sorted(counts.items(), key=lambda item: (-item[1], item[0])))

    invalid = tuple(
        InvalidOwner(rule.line, owner)
        for rule in rules
        for owner in rule.owners
        if not is_valid_owner(owner)
    )

    dead = []
    for rule in rules:
        matched = [path for path in paths if rule.matches(path)]
        if not matched:
            dead.append(DeadRule(rule, "unmatched"))
        elif all(winners[path] is not rule for path in matched):
            shadowed_by = tuple(sorted({winners[path].line for path in matched}))
            dead.append(DeadRule(rule, "shadowed", shadowed_by))

    return CoverageReport(assignments, unowned, tuple(dead), invalid, owner_counts)


def _normalize(path: str) -> str:
    return path.replace("\\", "/").strip("/")


def _compile(body: str, anchored: bool) -> re.Pattern[str]:
    out = [] if anchored else ["(?:.*/)?"]
    i = 0
    while i < len(body):
        if body.startswith("**/", i) and (i == 0 or body[i - 1] == "/"):
            out.append("(?:.*/)?")
            i += 3
        elif body.startswith("**", i) and i + 2 == len(body) and (i == 0 or body[i - 1] == "/"):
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
