"""Parse GitHub ``CODEOWNERS`` files and audit ownership coverage.

``parse_codeowners`` turns the file into ordered :class:`OwnerRule` entries,
``resolve_owners`` applies GitHub's *last match wins* precedence to one path,
and ``audit_coverage`` resolves a whole repository file list, reporting
unowned paths, dead rules, invalid owner handles, per-owner file counts, and
the coverage percentage.

Pattern semantics (the gitignore subset GitHub supports):

- a pattern containing a ``/`` other than a trailing one is anchored at the
  repository root, otherwise it matches at any depth;
- a trailing ``/`` matches a directory and everything beneath it;
- a pattern naming a directory also owns everything beneath it, except that a
  final ``/*`` segment only matches direct children;
- ``*`` and ``?`` never cross ``/``; ``**/`` and a trailing ``/**`` span any
  number of directories.

As on GitHub, a rule with an invalid owner handle is ignored when resolving,
and a rule without owners makes the paths it wins unowned.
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

    def matches(self, path: str) -> bool:
        """Return ``True`` when the rule's pattern matches repository ``path``."""
        return match_pattern(self.pattern, path)


@dataclass(frozen=True)
class DeadRule:
    """A valid rule that is the effective rule for no file.

    ``reason`` is ``"unmatched"`` when the pattern matches no file, or
    ``"shadowed"`` when every file it matches is claimed by the later rules
    listed in ``shadowed_by``.
    """

    line: int
    pattern: str
    reason: str
    shadowed_by: tuple[int, ...] = ()


@dataclass(frozen=True)
class InvalidOwner:
    """An owner handle on ``line`` that GitHub would reject."""

    line: int
    handle: str


@dataclass(frozen=True)
class CoverageReport:
    """Result of :func:`audit_coverage`.

    ``owners_by_path`` maps every de-duplicated file, in sorted order, to its
    effective owners (``()`` when unowned).  ``owner_counts`` maps each owner,
    in sorted order, to the number of files it owns.
    """

    rules: tuple[OwnerRule, ...]
    owners_by_path: dict[str, tuple[str, ...]]
    unowned: tuple[str, ...]
    dead_rules: tuple[DeadRule, ...]
    invalid_owners: tuple[InvalidOwner, ...]
    owner_counts: dict[str, int]

    @property
    def total(self) -> int:
        return len(self.owners_by_path)

    @property
    def coverage_percent(self) -> float:
        """Return the share of owned files, rounded to two decimals (100 if none)."""
        if not self.total:
            return 100.0
        return round(100 * (self.total - len(self.unowned)) / self.total, 2)


def is_valid_owner(handle: str) -> bool:
    """Return ``True`` for ``@user``, ``@org/team``, or an email address."""
    return bool(_USER_RE.match(handle) or _TEAM_RE.match(handle) or _EMAIL_RE.match(handle))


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


def match_pattern(pattern: str, path: str) -> bool:
    """Return ``True`` when CODEOWNERS ``pattern`` matches repository ``path``."""
    return _compile(pattern).fullmatch(repo_path(path)) is not None


def effective_rule(rules: Iterable[OwnerRule], path: str) -> OwnerRule | None:
    """Return the last valid rule matching ``path``, or ``None``."""
    normalized = repo_path(path)
    for rule in reversed(tuple(rules)):
        if not rule.invalid_owners and rule.matches(normalized):
            return rule
    return None


def resolve_owners(rules: Iterable[OwnerRule], path: str) -> tuple[str, ...]:
    """Return the effective owners of ``path`` (``()`` when unowned)."""
    rule = effective_rule(rules, path)
    return rule.owners if rule else ()


def audit_coverage(content: str, paths: Iterable[str]) -> CoverageReport:
    """Resolve ownership of ``paths`` against ``CODEOWNERS`` text."""
    rules = parse_codeowners(content)
    files = sorted(set(map(repo_path, paths)))

    winners = {path: effective_rule(rules, path) for path in files}
    owners_by_path = {path: rule.owners if rule else () for path, rule in winners.items()}
    unowned = tuple(path for path, owners in owners_by_path.items() if not owners)
    counts = Counter(owner for owners in owners_by_path.values() for owner in owners)

    dead_rules = []
    for rule in rules:
        if rule.invalid_owners:
            continue
        matched = [path for path in files if rule.matches(path)]
        if not matched:
            dead_rules.append(DeadRule(rule.line, rule.pattern, "unmatched"))
        elif all(winners[path] is not rule for path in matched):
            overriding = tuple(sorted({winners[path].line for path in matched}))
            dead_rules.append(DeadRule(rule.line, rule.pattern, "shadowed", overriding))

    invalid = tuple(
        InvalidOwner(rule.line, handle) for rule in rules for handle in rule.invalid_owners
    )
    return CoverageReport(
        rules=rules,
        owners_by_path=owners_by_path,
        unowned=unowned,
        dead_rules=tuple(dead_rules),
        invalid_owners=invalid,
        owner_counts=dict(sorted(counts.items())),
    )


@lru_cache(maxsize=None)
def _compile(pattern: str) -> re.Pattern[str]:
    body = pattern[1:] if pattern.startswith("\\#") else pattern
    dir_only = body.endswith("/")
    anchored = "/" in body.rstrip("/")
    body = body.strip("/")
    if not body:
        return re.compile(r"(?!)")

    out = [] if anchored else ["(?:.*/)?"]
    i = 0
    while i < len(body):
        if body.startswith("**/", i) and (i == 0 or body[i - 1] == "/"):
            out.append("(?:.*/)?")
            i += 3
        elif body.startswith("/**", i) and i + 3 == len(body):
            out.append("/.*")
            i += 3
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
    elif body != "*" and not body.endswith("/*"):
        out.append("(?:/.*)?")
    return re.compile("".join(out))
