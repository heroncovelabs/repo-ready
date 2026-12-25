"""Parse GitHub ``CODEOWNERS`` files and audit ownership coverage.

``parse_codeowners`` turns the file into ordered :class:`OwnerRule` entries,
``resolve_owners`` applies GitHub's *last match wins* precedence to a single
path, and ``audit_codeowners`` resolves a whole file list, reporting unowned
paths, dead rules, invalid owner handles, per-owner file counts, and the
coverage percentage.

Pattern semantics follow the gitignore-style subset GitHub supports:

- a pattern with no ``/`` except a trailing one matches at any depth; any
  other pattern (including one with a leading ``/``) is anchored at the root;
- a pattern naming a directory owns everything beneath it, and a trailing
  ``/`` restricts it to directories;
- a final ``*`` segment (``docs/*``) matches direct children only;
- ``*`` and ``?`` never cross ``/``; a leading or inner ``**/`` and a trailing
  ``/**`` span any number of directories.

Invalid owner handles are reported and ignored when resolving, so a rule whose
handles are all invalid leaves its matching paths unowned.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from functools import lru_cache

from .models import repo_path

_MAX_HANDLE_LENGTH = 39
_USER_RE = re.compile(r"^@([A-Za-z0-9](?:-?[A-Za-z0-9])*)$")
_TEAM_RE = re.compile(r"^@([A-Za-z0-9](?:-?[A-Za-z0-9])*)/[A-Za-z0-9][A-Za-z0-9_.-]*$")
_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+$")


def is_valid_owner(handle: str) -> bool:
    """Return ``True`` for ``@user``, ``@org/team``, or an email address."""
    match = _USER_RE.match(handle) or _TEAM_RE.match(handle)
    if match:
        return len(match.group(1)) <= _MAX_HANDLE_LENGTH
    return bool(_EMAIL_RE.match(handle))


@dataclass(frozen=True)
class OwnerRule:
    """One ``pattern owner...`` line; ``line`` is its 1-based line number."""

    line: int
    pattern: str
    owners: tuple[str, ...]

    @property
    def valid_owners(self) -> tuple[str, ...]:
        return tuple(owner for owner in self.owners if is_valid_owner(owner))

    @property
    def invalid_owners(self) -> tuple[str, ...]:
        return tuple(owner for owner in self.owners if not is_valid_owner(owner))

    def matches(self, path: str) -> bool:
        """Return ``True`` when the pattern matches repository ``path``."""
        regex = _pattern_regex(self.pattern)
        return regex is not None and regex.fullmatch(path) is not None


@dataclass(frozen=True)
class DeadRule:
    """A rule that never decides ownership.

    ``reason`` is ``"unmatched"`` when the pattern matches no file, or
    ``"shadowed"`` when every matching file is claimed by the later rules on
    ``shadowed_by`` lines.
    """

    rule: OwnerRule
    reason: str
    shadowed_by: tuple[int, ...] = ()


@dataclass(frozen=True)
class InvalidOwner:
    """An owner handle on ``line`` that is not a user, team, or email."""

    line: int
    handle: str


@dataclass(frozen=True)
class CoverageReport:
    """Result of :func:`audit_codeowners`.

    ``owners_by_path`` maps every de-duplicated file, in sorted order, to its
    effective owners (``()`` when unowned).  ``owner_file_counts`` maps each
    owner, in sorted order, to the number of files it owns.
    """

    owners_by_path: dict[str, tuple[str, ...]]
    unowned: tuple[str, ...]
    dead_rules: tuple[DeadRule, ...]
    invalid_owners: tuple[InvalidOwner, ...]
    owner_file_counts: dict[str, int]

    @property
    def total(self) -> int:
        return len(self.owners_by_path)

    @property
    def owned(self) -> int:
        return self.total - len(self.unowned)

    @property
    def coverage_percent(self) -> float:
        """Share of owned files as a percentage rounded to two decimals.

        A repository with no files is reported as fully covered.
        """
        if not self.total:
            return 100.0
        return round(100 * self.owned / self.total, 2)


def parse_codeowners(content: str) -> tuple[OwnerRule, ...]:
    """Parse ``CODEOWNERS`` text into rules in file order.

    Blank lines and ``#`` comment lines are skipped, an owner token starting
    with ``#`` begins a trailing comment, and ``\\#`` escapes a pattern that
    starts with ``#``.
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
    """Return the valid owners of ``path`` from the last matching rule."""
    rule = _winning_rule(tuple(rules), repo_path(path))
    return rule.valid_owners if rule else ()


def audit_codeowners(content: str, paths: Iterable[str]) -> CoverageReport:
    """Resolve ownership for ``paths`` and audit the ``CODEOWNERS`` text."""
    rules = parse_codeowners(content)
    files = sorted(set(map(repo_path, paths)))

    winners = {path: _winning_rule(rules, path) for path in files}
    owners_by_path = {
        path: rule.valid_owners if rule else () for path, rule in winners.items()
    }
    unowned = tuple(path for path, owners in owners_by_path.items() if not owners)
    counts = Counter(owner for owners in owners_by_path.values() for owner in owners)

    dead_rules = []
    for rule in rules:
        matched = [path for path in files if rule.matches(path)]
        if not matched:
            dead_rules.append(DeadRule(rule, "unmatched"))
        elif all(winners[path] is not rule for path in matched):
            later = tuple(sorted({winners[path].line for path in matched}))
            dead_rules.append(DeadRule(rule, "shadowed", later))

    invalid = tuple(
        InvalidOwner(rule.line, handle) for rule in rules for handle in rule.invalid_owners
    )
    return CoverageReport(
        owners_by_path=owners_by_path,
        unowned=unowned,
        dead_rules=tuple(dead_rules),
        invalid_owners=invalid,
        owner_file_counts=dict(sorted(counts.items())),
    )


def _winning_rule(rules: tuple[OwnerRule, ...], path: str) -> OwnerRule | None:
    for rule in reversed(rules):
        if rule.matches(path):
            return rule
    return None


@lru_cache(maxsize=None)
def _pattern_regex(pattern: str) -> re.Pattern[str] | None:
    body = pattern[1:] if pattern.startswith("\\#") else pattern
    dir_only = body.endswith("/")
    body = body.strip("/")
    if not body:
        return None
    anchored = pattern.startswith("/") or "/" in body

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
    elif not (body == "*" or body.endswith("/*")):
        out.append("(?:/.*)?")
    return re.compile("".join(out))
