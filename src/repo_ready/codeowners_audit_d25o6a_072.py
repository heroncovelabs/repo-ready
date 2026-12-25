"""Audit GitHub ``CODEOWNERS`` coverage for a repository file list.

``parse_rules`` turns ``CODEOWNERS`` text into ordered :class:`OwnerRule`
entries, ``effective_rule`` applies GitHub's *last match wins* precedence to a
single path, and ``audit_coverage`` resolves owners for a whole file list and
reports unowned files, dead (shadowed or unmatched) rules, invalid owner
handles, per-owner file counts, and the coverage percentage.

Pattern semantics follow the gitignore-style subset GitHub supports:

- a pattern containing a ``/`` other than a trailing one is anchored at the
  repository root; otherwise it matches at any depth;
- a trailing ``/`` matches a directory and everything beneath it;
- a pattern naming a directory also owns everything beneath it, except that a
  final ``/*`` segment only matches direct children;
- ``*`` and ``?`` never cross ``/``; a leading or inner ``**/`` and a trailing
  ``/**`` span any number of directories.

As on GitHub, a rule with any invalid owner handle is ignored when resolving
owners, and a rule without owners leaves the paths it wins unowned.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

from .models import repo_path

_MAX_HANDLE_LENGTH = 39
_USER_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9])*$")
_TEAM_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9])*/[A-Za-z0-9][A-Za-z0-9_.-]*$")
_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+$")


def is_valid_owner(handle: str) -> bool:
    """Return ``True`` for ``@user``, ``@org/team``, or an email address."""
    if _USER_RE.match(handle):
        return len(handle) - 1 <= _MAX_HANDLE_LENGTH
    if _TEAM_RE.match(handle):
        return handle.index("/") - 1 <= _MAX_HANDLE_LENGTH
    return bool(_EMAIL_RE.match(handle))


@dataclass(frozen=True)
class OwnerRule:
    """One ``pattern owner...`` line; ``line`` is its 1-based line number."""

    line: int
    pattern: str
    owners: tuple[str, ...]

    @property
    def invalid_owners(self) -> tuple[str, ...]:
        return tuple(owner for owner in self.owners if not is_valid_owner(owner))

    @property
    def anchored(self) -> bool:
        """Return ``True`` when the pattern only matches from the repo root."""
        return "/" in self.pattern.rstrip("/")

    def matches(self, path: str) -> bool:
        """Return ``True`` when the pattern matches repository-relative ``path``."""
        return _pattern_regex(self.pattern).fullmatch(path) is not None


@dataclass(frozen=True)
class DeadRule:
    """A valid rule that is the effective rule for no file.

    ``shadowed_by`` lists the lines of the later rules that win every file the
    rule matches; it is empty when the rule matches no file at all.
    """

    rule: OwnerRule
    shadowed_by: tuple[int, ...]


@dataclass(frozen=True)
class InvalidOwner:
    """An owner handle that is not a valid user, team, or email."""

    line: int
    handle: str


@dataclass(frozen=True)
class CoverageReport:
    """Result of :func:`audit_coverage`.

    ``owners_by_path`` maps every de-duplicated file, in sorted order, to its
    effective owners.  ``owner_counts`` maps each owner, sorted by handle, to
    the number of files it owns.  ``coverage_percent`` is the share of owned
    files rounded to two decimals, and ``100.0`` for an empty file list.
    """

    rules: tuple[OwnerRule, ...]
    owners_by_path: dict[str, tuple[str, ...]]
    unowned: tuple[str, ...]
    dead_rules: tuple[DeadRule, ...]
    invalid_owners: tuple[InvalidOwner, ...]
    owner_counts: dict[str, int]
    coverage_percent: float


def parse_rules(content: str) -> tuple[OwnerRule, ...]:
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


def effective_rule(rules: Iterable[OwnerRule], path: str) -> OwnerRule | None:
    """Return the last valid rule matching ``path``, or ``None``."""
    normalized = repo_path(path)
    for rule in reversed(tuple(rules)):
        if not rule.invalid_owners and rule.matches(normalized):
            return rule
    return None


def audit_coverage(content: str, files: Iterable[str]) -> CoverageReport:
    """Resolve effective owners for ``files`` and audit ``CODEOWNERS`` health."""
    rules = parse_rules(content)
    paths = sorted(set(map(repo_path, files)))

    winners = {path: effective_rule(rules, path) for path in paths}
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
        InvalidOwner(rule.line, handle) for rule in rules for handle in rule.invalid_owners
    )

    counts: dict[str, int] = {}
    for owners in owners_by_path.values():
        for owner in owners:
            counts[owner] = counts.get(owner, 0) + 1

    owned = len(paths) - len(unowned)
    coverage = round(100 * owned / len(paths), 2) if paths else 100.0

    return CoverageReport(
        rules=rules,
        owners_by_path=owners_by_path,
        unowned=unowned,
        dead_rules=tuple(dead_rules),
        invalid_owners=invalid_owners,
        owner_counts=dict(sorted(counts.items())),
        coverage_percent=coverage,
    )


def _pattern_regex(pattern: str) -> re.Pattern[str]:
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

    if dir_only:
        out.append("/.*")
    elif not body.endswith("/*"):
        out.append("(?:/.*)?")
    return re.compile("".join(out))
