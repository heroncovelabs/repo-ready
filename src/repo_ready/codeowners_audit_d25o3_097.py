"""Parse GitHub ``CODEOWNERS`` files and audit ownership coverage.

``parse_rules`` turns ``CODEOWNERS`` text into ordered :class:`OwnerRule`
entries, ``effective_owners`` resolves a single path with GitHub's *last match
wins* precedence, and ``audit_coverage`` checks a repository file list for
unowned paths, dead rules, and invalid owner handles.

Pattern semantics (the gitignore subset GitHub supports):

- a pattern containing a ``/`` other than a trailing one is anchored at the
  repository root; otherwise it matches at any depth;
- a trailing ``/`` matches a directory and everything beneath it;
- a pattern without a trailing ``/`` matches a file or a directory of that
  name (and its contents), except that a final ``*`` segment (``docs/*``)
  only matches direct children;
- ``*`` and ``?`` never cross ``/``; a leading or inner ``**/`` matches zero
  or more directories and a trailing ``/**`` matches everything beneath.

As on GitHub, a line with any invalid owner handle is ignored when resolving,
and a matching rule without owners leaves the path unowned.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from functools import cached_property

from .models import repo_path

_MAX_USERNAME_LENGTH = 39
_USER_RE = re.compile(r"@[A-Za-z0-9](?:-?[A-Za-z0-9])*")
_TEAM_RE = re.compile(r"@[A-Za-z0-9](?:-?[A-Za-z0-9])*/[A-Za-z0-9][A-Za-z0-9_.-]*")
_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+")


def is_valid_handle(handle: str) -> bool:
    """Return ``True`` for ``@user``, ``@org/team``, or an email address."""
    if _USER_RE.fullmatch(handle):
        return len(handle) - 1 <= _MAX_USERNAME_LENGTH
    if _TEAM_RE.fullmatch(handle):
        return handle.index("/") - 1 <= _MAX_USERNAME_LENGTH
    return bool(_EMAIL_RE.fullmatch(handle))


@dataclass(frozen=True)
class OwnerRule:
    """One ``pattern owner...`` line; ``line`` is its 1-based line number."""

    line: int
    pattern: str
    owners: tuple[str, ...]

    @property
    def anchored(self) -> bool:
        """Return ``True`` when the pattern only matches from the repository root."""
        return "/" in self._body.rstrip("/")

    @property
    def invalid_owners(self) -> tuple[str, ...]:
        return tuple(owner for owner in self.owners if not is_valid_handle(owner))

    def matches(self, path: str) -> bool:
        """Return ``True`` when the pattern matches repository-relative ``path``."""
        return self._regex is not None and self._regex.fullmatch(path) is not None

    @property
    def _body(self) -> str:
        return self.pattern[1:] if self.pattern.startswith("\\#") else self.pattern

    @cached_property
    def _regex(self) -> re.Pattern[str] | None:
        body = self._body.strip("/")
        if not body:
            return None
        prefix = "" if self.anchored else "(?:.*/)?"
        if self._body.endswith("/"):
            suffix = "/.*"
        elif body == "*" or body.endswith("/*"):
            suffix = ""
        else:
            suffix = "(?:/.*)?"
        return re.compile(prefix + _translate(body) + suffix)


@dataclass(frozen=True)
class InvalidOwner:
    """An owner ``handle`` on ``line`` that is not a user, team, or email."""

    line: int
    handle: str


@dataclass(frozen=True)
class DeadRule:
    """A rule that is the effective rule for no file.

    ``reason`` is ``"unmatched"`` when the pattern matches no file, or
    ``"shadowed"`` when every matching file is claimed by the later rules on
    ``shadowed_by``.
    """

    line: int
    pattern: str
    reason: str
    shadowed_by: tuple[int, ...] = ()


@dataclass(frozen=True)
class CoverageReport:
    """Result of :func:`audit_coverage`; every collection is sorted.

    ``assignments`` maps each file to its effective owners (``()`` when
    unowned).  ``owner_counts`` maps each owner to the number of files it owns.
    """

    assignments: dict[str, tuple[str, ...]]
    unowned: tuple[str, ...]
    dead_rules: tuple[DeadRule, ...]
    invalid_owners: tuple[InvalidOwner, ...]
    owner_counts: dict[str, int]

    @property
    def coverage_percent(self) -> float:
        """Share of owned files as a percentage rounded to two decimals."""
        if not self.assignments:
            return 100.0
        owned = len(self.assignments) - len(self.unowned)
        return round(100 * owned / len(self.assignments), 2)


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


def effective_owners(rules: Iterable[OwnerRule], path: str) -> tuple[str, ...]:
    """Return the owners of ``path`` from the last matching valid rule."""
    rule = _effective_rule(tuple(rules), repo_path(path))
    return rule.owners if rule else ()


def audit_coverage(content: str, files: Iterable[str]) -> CoverageReport:
    """Audit ``CODEOWNERS`` text against a repository file list."""
    rules = parse_rules(content)
    paths = sorted(set(map(repo_path, files)))

    winners = {path: _effective_rule(rules, path) for path in paths}
    assignments = {path: rule.owners if rule else () for path, rule in winners.items()}
    unowned = tuple(path for path, owners in assignments.items() if not owners)
    counts = Counter(owner for owners in assignments.values() for owner in owners)

    invalid = tuple(
        InvalidOwner(rule.line, handle) for rule in rules for handle in rule.invalid_owners
    )

    dead = []
    for rule in rules:
        if rule.invalid_owners:
            continue
        matched = [path for path in paths if rule.matches(path)]
        if not matched:
            dead.append(DeadRule(rule.line, rule.pattern, "unmatched"))
        elif all(winners[path] is not rule for path in matched):
            later = tuple(sorted({winners[path].line for path in matched}))
            dead.append(DeadRule(rule.line, rule.pattern, "shadowed", later))

    return CoverageReport(
        assignments=assignments,
        unowned=unowned,
        dead_rules=tuple(dead),
        invalid_owners=invalid,
        owner_counts=dict(sorted(counts.items())),
    )


def _effective_rule(rules: tuple[OwnerRule, ...], path: str) -> OwnerRule | None:
    for rule in reversed(rules):
        if not rule.invalid_owners and rule.matches(path):
            return rule
    return None


def _translate(body: str) -> str:
    out = []
    i = 0
    while i < len(body):
        at_segment_start = i == 0 or body[i - 1] == "/"
        if at_segment_start and body.startswith("**/", i):
            out.append("(?:.*/)?")
            i += 3
        elif at_segment_start and i > 0 and body[i:] == "**":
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
    return "".join(out)
