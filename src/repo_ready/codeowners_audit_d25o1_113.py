"""Parse GitHub ``CODEOWNERS`` files, match paths, and audit ownership coverage.

``parse_codeowners`` turns the file text into ordered :class:`OwnerRule`
entries; ``resolve_owners`` applies GitHub's *last match wins* precedence to a
repository-relative path; ``audit_coverage`` resolves a whole file list and
reports unowned paths, dead rules, invalid owner handles, per-owner file counts
and the coverage percentage.

Pattern semantics (the gitignore subset GitHub supports):

- ``#`` starts a comment at the beginning of a line or of a token; ``\\#``
  escapes a literal ``#`` at the start of a pattern;
- a leading ``/`` or any inner ``/`` anchors the pattern at the repository
  root, otherwise it matches at any depth;
- a trailing ``/`` matches everything beneath that directory, and a pattern
  naming a directory also owns everything beneath it, except that a final
  ``/*`` segment (``docs/*``) only matches direct children;
- ``*`` and ``?`` never cross ``/``; ``**`` spans any number of directories.

As on GitHub, a rule with an invalid owner handle is ignored when resolving.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from functools import lru_cache

_USER_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9]){0,38}$")
_TEAM_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9])*/[A-Za-z0-9][A-Za-z0-9_.-]*$")
_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+$")


def is_valid_owner(owner: str) -> bool:
    """Return ``True`` when ``owner`` is a ``@user``, ``@org/team`` or email."""
    return bool(_USER_RE.match(owner) or _TEAM_RE.match(owner) or _EMAIL_RE.match(owner))


@dataclass(frozen=True)
class OwnerRule:
    """One ``pattern owner...`` line; ``line`` is its 1-based line number."""

    line: int
    pattern: str
    owners: tuple[str, ...]

    @property
    def invalid_owners(self) -> tuple[str, ...]:
        """Return the owner tokens that are not a valid handle or email."""
        return tuple(owner for owner in self.owners if not is_valid_owner(owner))

    def matches(self, path: str) -> bool:
        """Return ``True`` when the rule's pattern matches repository ``path``."""
        return pattern_matches(self.pattern, path)


@dataclass(frozen=True)
class DeadRule:
    """A rule that is never the effective rule for any audited file.

    ``reason`` is ``"unmatched"`` when the pattern matches no file, or
    ``"shadowed"`` when every file it matches is claimed by a later rule.
    """

    rule: OwnerRule
    reason: str


@dataclass(frozen=True)
class InvalidOwner:
    """An owner token on line ``line`` that is not a valid handle."""

    line: int
    owner: str


@dataclass(frozen=True)
class CoverageReport:
    """Result of :func:`audit_coverage`; every collection is sorted."""

    owners_by_file: dict[str, tuple[str, ...]]
    unowned: tuple[str, ...]
    dead_rules: tuple[DeadRule, ...]
    invalid_owners: tuple[InvalidOwner, ...]
    owner_file_counts: dict[str, int]
    coverage_percent: float


def parse_codeowners(text: str) -> list[OwnerRule]:
    """Parse ``CODEOWNERS`` text into rules in file order."""
    rules: list[OwnerRule] = []
    for number, raw in enumerate(text.splitlines(), start=1):
        tokens = raw.split()
        if not tokens or tokens[0].startswith("#"):
            continue
        pattern, rest = tokens[0], tokens[1:]
        if pattern.startswith("\\#"):
            pattern = pattern[1:]
        owners: list[str] = []
        for token in rest:
            if token.startswith("#"):
                break
            owners.append(token)
        rules.append(OwnerRule(line=number, pattern=pattern, owners=tuple(owners)))
    return rules


def normalize_path(path: str) -> str:
    """Return ``path`` as a ``/``-separated path relative to the repo root."""
    path = path.replace("\\", "/")
    while path.startswith("./"):
        path = path[2:]
    return path.strip("/")


@lru_cache(maxsize=None)
def _compile(pattern: str) -> re.Pattern[str]:
    directory_only = pattern.endswith("/")
    body = pattern.strip("/")
    anchored = pattern.startswith("/") or "/" in body
    parts: list[str] = []
    i = 0
    while i < len(body):
        if body.startswith("**/", i):
            parts.append("(?:.*/)?")
            i += 3
        elif body.startswith("**", i):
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
    elif body.endswith("/*"):
        suffix = ""
    else:
        suffix = "(?:/.*)?"
    return re.compile(prefix + "".join(parts) + suffix)


def pattern_matches(pattern: str, path: str) -> bool:
    """Return ``True`` when CODEOWNERS ``pattern`` matches ``path``."""
    return _compile(pattern).fullmatch(normalize_path(path)) is not None


def _effective_rule(rules: Iterable[OwnerRule], path: str) -> OwnerRule | None:
    winner = None
    for rule in rules:
        if not rule.invalid_owners and rule.matches(path):
            winner = rule
    return winner


def resolve_owners(rules: Iterable[OwnerRule], path: str) -> tuple[str, ...]:
    """Return the owners of ``path``; the last matching valid rule wins."""
    rule = _effective_rule(rules, path)
    return rule.owners if rule else ()


def audit_coverage(rules: Iterable[OwnerRule], files: Iterable[str]) -> CoverageReport:
    """Resolve owners for ``files`` and report gaps, dead rules and coverage.

    A file is unowned when no valid rule matches it or the winning rule lists
    no owners. Coverage is the owned share of distinct files, rounded to two
    decimals; an empty file list counts as fully covered. Rules with invalid
    owners are reported under ``invalid_owners`` rather than ``dead_rules``.
    """
    rules = list(rules)
    paths = sorted({normalize_path(path) for path in files})
    owners_by_file: dict[str, tuple[str, ...]] = {}
    unowned: list[str] = []
    winners: set[int] = set()
    counts: dict[str, int] = {}
    for path in paths:
        rule = _effective_rule(rules, path)
        if rule is not None:
            winners.add(rule.line)
        owners = rule.owners if rule else ()
        owners_by_file[path] = owners
        if not owners:
            unowned.append(path)
        for owner in dict.fromkeys(owners):
            counts[owner] = counts.get(owner, 0) + 1

    dead_rules = []
    for rule in rules:
        if rule.line in winners or rule.invalid_owners:
            continue
        matched = any(rule.matches(path) for path in paths)
        dead_rules.append(DeadRule(rule=rule, reason="shadowed" if matched else "unmatched"))

    invalid = tuple(
        InvalidOwner(line=rule.line, owner=owner) for rule in rules for owner in rule.invalid_owners
    )
    owned = len(paths) - len(unowned)
    coverage = round(100.0 * owned / len(paths), 2) if paths else 100.0
    return CoverageReport(
        owners_by_file=owners_by_file,
        unowned=tuple(unowned),
        dead_rules=tuple(dead_rules),
        invalid_owners=invalid,
        owner_file_counts=dict(sorted(counts.items())),
        coverage_percent=coverage,
    )
