"""Parse GitHub ``CODEOWNERS`` files, resolve owners, and audit coverage.

``parse_codeowners`` turns the file into ordered :class:`OwnerRule` entries,
``effective_owners`` applies *last match wins* precedence to one path, and
``audit_coverage`` resolves a whole repository file list, reporting unowned
paths, dead rules, invalid owner handles, per-owner file counts, and the
coverage percentage.

Pattern semantics follow the gitignore subset GitHub documents:

- a pattern containing a ``/`` other than a trailing one is anchored at the
  repository root; otherwise it matches at any depth;
- a trailing ``/`` matches directories only, i.e. everything beneath them;
- a pattern naming a directory owns everything beneath it, except that a
  final ``*`` segment (``docs/*``) only matches direct children;
- ``*`` and ``?`` never cross ``/``; a leading or inner ``**/`` and a trailing
  ``/**`` span any number of directories.

A line with an invalid owner handle is skipped when resolving, as GitHub
does, and a pattern without owners leaves matching paths unowned.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field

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
    _regex: re.Pattern[str] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "_regex", _compile(self.pattern))

    @property
    def anchored(self) -> bool:
        """Return ``True`` when the pattern only matches from the repository root."""
        return "/" in _unescape(self.pattern).rstrip("/")

    @property
    def invalid_owners(self) -> tuple[str, ...]:
        """Return the owner handles that are not a user, team, or email."""
        return tuple(owner for owner in self.owners if not is_valid_owner(owner))

    def matches(self, path: str) -> bool:
        """Return ``True`` when the pattern matches repository ``path``."""
        return bool(self._regex.fullmatch(path))


@dataclass(frozen=True)
class InvalidOwner:
    """An owner handle on ``line`` that GitHub would reject."""

    line: int
    handle: str


@dataclass(frozen=True)
class DeadRule:
    """A rule that never decides ownership of any file.

    ``reason`` is ``"no-match"`` when the pattern matches no file, or
    ``"shadowed"`` when every matching file is won by a later rule; then
    ``shadowed_by`` lists the winning rules' line numbers.
    """

    rule: OwnerRule
    reason: str
    shadowed_by: tuple[int, ...] = ()


@dataclass(frozen=True)
class CoverageReport:
    """Result of :func:`audit_coverage`.

    ``assignments`` maps every de-duplicated path, in sorted order, to its
    effective owners (``()`` when unowned).  ``owner_file_counts`` is ordered
    by owner handle.  ``coverage_percent`` is rounded to two decimals and is
    ``100.0`` for an empty file list.
    """

    assignments: dict[str, tuple[str, ...]]
    unowned: tuple[str, ...]
    dead_rules: tuple[DeadRule, ...]
    invalid_owners: tuple[InvalidOwner, ...]
    owner_file_counts: dict[str, int]
    coverage_percent: float


def parse_codeowners(content: str) -> tuple[OwnerRule, ...]:
    """Parse ``CODEOWNERS`` text into rules in file order.

    Blank lines and comments are skipped; a token starting with ``#`` ends the
    line, and ``\\#`` escapes a pattern that starts with ``#``.  Owner handles
    are kept verbatim so invalid ones can be reported.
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


def winning_rule(rules: Iterable[OwnerRule], path: str) -> OwnerRule | None:
    """Return the last rule with valid owners that matches ``path``."""
    path = repo_path(path)
    for rule in reversed(tuple(rules)):
        if not rule.invalid_owners and rule.matches(path):
            return rule
    return None


def effective_owners(rules: Iterable[OwnerRule], path: str) -> tuple[str, ...]:
    """Return the owners of ``path``, or ``()`` when it is unowned."""
    rule = winning_rule(rules, path)
    return rule.owners if rule else ()


def audit_coverage(content: str, files: Iterable[str]) -> CoverageReport:
    """Audit ``CODEOWNERS`` text against a repository file list."""
    rules = parse_codeowners(content)
    paths = sorted(set(map(repo_path, files)))

    winners = {path: winning_rule(rules, path) for path in paths}
    assignments = {path: rule.owners if rule else () for path, rule in winners.items()}
    unowned = tuple(path for path, owners in assignments.items() if not owners)

    counts = Counter(owner for owners in assignments.values() for owner in owners)
    owned = len(paths) - len(unowned)
    coverage = round(100 * owned / len(paths), 2) if paths else 100.0

    dead_rules = []
    for rule in rules:
        if rule.invalid_owners:
            continue
        matched = [path for path in paths if rule.matches(path)]
        if not matched:
            dead_rules.append(DeadRule(rule, "no-match"))
        elif all(winners[path] is not rule for path in matched):
            shadowed_by = tuple(sorted({winners[path].line for path in matched}))
            dead_rules.append(DeadRule(rule, "shadowed", shadowed_by))

    invalid = tuple(
        InvalidOwner(rule.line, handle) for rule in rules for handle in rule.invalid_owners
    )
    return CoverageReport(
        assignments=assignments,
        unowned=unowned,
        dead_rules=tuple(dead_rules),
        invalid_owners=invalid,
        owner_file_counts=dict(sorted(counts.items())),
        coverage_percent=coverage,
    )


def _unescape(pattern: str) -> str:
    return pattern[1:] if pattern.startswith("\\#") else pattern


def _compile(pattern: str) -> re.Pattern[str]:
    body = _unescape(pattern)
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
    elif body != "*" and not body.endswith("/*"):
        out.append("(?:/.*)?")
    return re.compile("".join(out))
