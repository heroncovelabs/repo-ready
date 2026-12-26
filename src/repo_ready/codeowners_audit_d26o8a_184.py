"""Audit ownership coverage of a repository against a GitHub ``CODEOWNERS`` file.

``parse_rules`` reads the file into ordered :class:`OwnerRule` entries,
``pattern_matches`` implements the gitignore-style path matching GitHub uses,
``effective_owners`` applies *last match wins* precedence, and
``audit_coverage`` reports unowned files, dead rules, invalid owner handles,
per-owner file counts, and the coverage percentage.

Pattern semantics:

- a pattern with no ``/`` except a trailing one is unanchored and matches a
  file or directory name at any depth; any other pattern is anchored at the
  repository root (a leading ``/`` is optional once anchored);
- a trailing ``/`` matches directories only, i.e. everything beneath them;
- a pattern naming a directory also owns everything beneath it, except that a
  final ``*`` segment (``docs/*``) only matches direct children;
- ``*`` and ``?`` never cross ``/``; ``**`` as a whole segment spans any
  number of directories.

A rule with an invalid owner handle is skipped when resolving owners, as on
GitHub, and a rule with no owners makes matching files unowned.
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

    @property
    def invalid_owners(self) -> tuple[str, ...]:
        return tuple(owner for owner in self.owners if not is_valid_owner(owner))

    def matches(self, path: str) -> bool:
        return pattern_matches(self.pattern, path)


@dataclass(frozen=True)
class DeadRule:
    """A rule that owns no file.

    ``reason`` is ``"unmatched"`` when the rule matches no file, or
    ``"shadowed"`` when every file it matches is won by the later rules on
    ``shadowed_by`` lines.
    """

    line: int
    pattern: str
    reason: str
    shadowed_by: tuple[int, ...] = ()


@dataclass(frozen=True)
class InvalidOwner:
    line: int
    handle: str


@dataclass(frozen=True)
class CoverageReport:
    """Result of :func:`audit_coverage`; every collection is sorted.

    ``owners`` maps each file to its effective owners (``()`` when unowned).
    ``owner_counts`` lists ``(owner, file count)`` by descending count, then
    owner name.  ``coverage_percent`` is the owned share rounded to two
    decimals, and ``100.0`` when there are no files.
    """

    owners: dict[str, tuple[str, ...]]
    unowned: tuple[str, ...]
    dead_rules: tuple[DeadRule, ...]
    invalid_owners: tuple[InvalidOwner, ...]
    owner_counts: tuple[tuple[str, int], ...]
    coverage_percent: float


def is_valid_owner(handle: str) -> bool:
    """Return ``True`` for ``@user``, ``@org/team``, or an email address."""
    return bool(_USER_RE.match(handle) or _TEAM_RE.match(handle) or _EMAIL_RE.match(handle))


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


def pattern_matches(pattern: str, path: str) -> bool:
    """Return ``True`` when ``CODEOWNERS`` ``pattern`` matches file ``path``."""
    body = pattern[1:] if pattern.startswith("\\#") else pattern
    dir_only = body.endswith("/")
    anchored = "/" in body.rstrip("/")
    body = body.strip("/")
    if not body:
        return False
    regex = _compile(body, anchored)

    parts = path.strip("/").split("/")
    candidates = ["/".join(parts[:end]) for end in range(1, len(parts))]
    if body == "*" or body.endswith("/*"):
        candidates = []
    if not dir_only:
        candidates.append("/".join(parts))
    return any(regex.fullmatch(candidate) for candidate in candidates)


def effective_owners(rules: Sequence[OwnerRule], path: str) -> tuple[str, ...]:
    """Return the owners of ``path`` from the last matching valid rule."""
    rule = _winning_rule(rules, path)
    return rule.owners if rule else ()


def audit_coverage(content: str, files: Iterable[str]) -> CoverageReport:
    """Audit ``CODEOWNERS`` text against the repository's file list."""
    rules = parse_rules(content)
    paths = sorted(set(files))

    winners = {path: _winning_rule(rules, path) for path in paths}
    owners = {path: rule.owners if rule else () for path, rule in winners.items()}
    unowned = tuple(path for path in paths if not owners[path])

    dead_rules = []
    for rule in rules:
        if rule.invalid_owners:
            continue
        matched = [path for path in paths if rule.matches(path)]
        if not matched:
            dead_rules.append(DeadRule(rule.line, rule.pattern, "unmatched"))
        elif all(winners[path] is not rule for path in matched):
            later = tuple(sorted({winners[path].line for path in matched}))
            dead_rules.append(DeadRule(rule.line, rule.pattern, "shadowed", later))

    invalid = tuple(
        InvalidOwner(rule.line, handle) for rule in rules for handle in rule.invalid_owners
    )

    counts = Counter(owner for path in paths for owner in set(owners[path]))
    owner_counts = tuple(sorted(counts.items(), key=lambda item: (-item[1], item[0])))

    coverage = 100.0
    if paths:
        coverage = round(100 * (len(paths) - len(unowned)) / len(paths), 2)

    return CoverageReport(owners, unowned, tuple(dead_rules), invalid, owner_counts, coverage)


def _winning_rule(rules: Sequence[OwnerRule], path: str) -> OwnerRule | None:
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
        out.extend(
            "[^/]*" if char == "*" else "[^/]" if char == "?" else re.escape(char)
            for char in segment
        )
        if not last:
            out.append("/")
    return re.compile("".join(out))
