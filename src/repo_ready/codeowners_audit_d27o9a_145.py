"""Parse GitHub ``CODEOWNERS`` files and audit ownership coverage of a file list.

``parse_codeowners`` turns the file text into ordered :class:`Rule` entries,
``resolve_owners`` applies GitHub's *last match wins* precedence to a single
repository path, and ``audit_coverage`` resolves a whole file list and reports
unowned paths, dead (never effective) rules, invalid owner handles, per-owner
file counts and the coverage percentage.

Supported pattern syntax (the gitignore subset GitHub honours):

- blank lines and lines starting with ``#`` are ignored; a token starting with
  ``#`` after the pattern starts a trailing comment; ``\\#`` escapes a literal
  ``#`` at the start of a pattern;
- a leading ``/`` or a ``/`` inside the pattern anchors it at the repository
  root, otherwise it matches at any depth;
- a trailing ``/`` matches a directory and everything beneath it; a pattern
  naming a directory without the slash also owns its contents, except that a
  final bare ``*`` segment (``docs/*``) only matches direct children;
- ``*`` and ``?`` never cross ``/``; ``**/``, ``/**/`` and a trailing ``/**``
  span any number of directories.

As on GitHub, a line with an invalid owner handle is skipped when resolving,
and a rule without owners makes the paths it matches unowned.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from functools import cached_property

_USER_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9]){0,38}$")
_TEAM_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9])*/[A-Za-z0-9][A-Za-z0-9_.-]*$")
_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+$")


def is_valid_owner(owner: str) -> bool:
    """Return ``True`` for ``@user``, ``@org/team`` or an email address."""
    return bool(_USER_RE.match(owner) or _TEAM_RE.match(owner) or _EMAIL_RE.match(owner))


@dataclass(frozen=True)
class Rule:
    """One ``pattern owner...`` line; ``line`` is its 1-based line number."""

    line: int
    pattern: str
    owners: tuple[str, ...]

    @property
    def invalid_owners(self) -> tuple[str, ...]:
        """Return the owner tokens that are not a user, team, or email."""
        return tuple(owner for owner in self.owners if not is_valid_owner(owner))

    @cached_property
    def regex(self) -> re.Pattern[str]:
        """Return the compiled regular expression for :attr:`pattern`."""
        return compile_pattern(self.pattern)

    def matches(self, path: str) -> bool:
        """Return ``True`` when the pattern matches repository ``path``."""
        return self.regex.fullmatch(_normalize(path)) is not None


@dataclass(frozen=True)
class DeadRule:
    """A valid rule that is never the effective rule for any audited file.

    ``reason`` is ``"shadowed"`` when the rule matches files but later rules
    (listed by line in ``shadowed_by``) always override it, or ``"unmatched"``
    when it matches no file at all.
    """

    rule: Rule
    reason: str
    shadowed_by: tuple[int, ...] = ()


@dataclass(frozen=True)
class InvalidOwner:
    """An owner handle on ``line`` that is not a user, team, or email."""

    line: int
    owner: str


@dataclass(frozen=True)
class CoverageReport:
    """Result of :func:`audit_coverage`; every collection is sorted."""

    owners: dict[str, tuple[str, ...]]
    unowned: tuple[str, ...]
    dead_rules: tuple[DeadRule, ...]
    invalid_owners: tuple[InvalidOwner, ...]
    owner_file_counts: dict[str, int]
    coverage_percent: float


def parse_codeowners(text: str) -> list[Rule]:
    """Parse ``CODEOWNERS`` text into rules in file order."""
    rules = []
    for number, raw in enumerate(text.splitlines(), start=1):
        tokens = raw.split()
        if not tokens or tokens[0].startswith("#"):
            continue
        pattern, *rest = tokens
        if pattern.startswith("\\#"):
            pattern = pattern[1:]
        owners = []
        for token in rest:
            if token.startswith("#"):
                break
            owners.append(token)
        rules.append(Rule(line=number, pattern=pattern, owners=tuple(owners)))
    return rules


def compile_pattern(pattern: str) -> re.Pattern[str]:
    """Translate a CODEOWNERS pattern into an anchored regular expression."""
    directory_only = pattern.endswith("/")
    body = pattern.strip("/")
    anchored = pattern.startswith("/") or "/" in body

    parts = []
    i = 0
    while i < len(body):
        at_segment_start = i == 0 or body[i - 1] == "/"
        if at_segment_start and body.startswith("**/", i):
            parts.append("(?:.*/)?")
            i += 3
        elif at_segment_start and body.startswith("**", i) and i + 2 == len(body):
            parts.append(".*")
            i += 2
        elif body[i] == "*":
            parts.append("[^/]*")
            i += 1
        elif body[i] == "?":
            parts.append("[^/]")
            i += 1
        else:
            parts.append(re.escape(body[i]))
            i += 1

    prefix = "" if anchored else "(?:.*/)?"
    if directory_only:
        suffix = "/.*"
    elif body == "*" or body.endswith("/*"):
        suffix = ""
    else:
        suffix = "(?:/.*)?"
    return re.compile(prefix + "".join(parts) + suffix)


def resolve_owners(rules: Sequence[Rule], path: str) -> Rule | None:
    """Return the effective rule for ``path``: the last valid rule matching it."""
    for rule in reversed(rules):
        if not rule.invalid_owners and rule.matches(path):
            return rule
    return None


def audit_coverage(rules: Sequence[Rule], files: Iterable[str]) -> CoverageReport:
    """Resolve owners for ``files`` and summarise ownership coverage.

    Duplicate paths are counted once. Coverage is the percentage of files with
    at least one owner, rounded to two decimals (``0.0`` for an empty list).
    """
    paths = sorted({_normalize(path) for path in files})
    valid_rules = [rule for rule in rules if not rule.invalid_owners]

    owners: dict[str, tuple[str, ...]] = {}
    unowned = []
    effective_lines = set()
    overriders: dict[int, set[int]] = {rule.line: set() for rule in valid_rules}
    for path in paths:
        matching = [rule for rule in valid_rules if rule.matches(path)]
        if not matching:
            unowned.append(path)
            continue
        winner = matching[-1]
        effective_lines.add(winner.line)
        for rule in matching[:-1]:
            overriders[rule.line].add(winner.line)
        if winner.owners:
            owners[path] = winner.owners
        else:
            unowned.append(path)

    dead_rules = tuple(
        DeadRule(rule, "shadowed", tuple(sorted(overriders[rule.line])))
        if overriders[rule.line]
        else DeadRule(rule, "unmatched")
        for rule in valid_rules
        if rule.line not in effective_lines
    )
    invalid_owners = tuple(
        InvalidOwner(rule.line, owner) for rule in rules for owner in rule.invalid_owners
    )
    counts = Counter(owner for path_owners in owners.values() for owner in set(path_owners))
    owner_file_counts = dict(sorted(counts.items(), key=lambda item: (-item[1], item[0])))
    coverage = round(100 * len(owners) / len(paths), 2) if paths else 0.0

    return CoverageReport(
        owners=owners,
        unowned=tuple(unowned),
        dead_rules=dead_rules,
        invalid_owners=invalid_owners,
        owner_file_counts=owner_file_counts,
        coverage_percent=coverage,
    )


def _normalize(path: str) -> str:
    return path.replace("\\", "/").lstrip("/")
