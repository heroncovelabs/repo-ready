"""Parse GitHub ``CODEOWNERS`` files and audit ownership coverage.

``parse_codeowners`` turns the file into ordered :class:`OwnerRule` entries,
``resolve_owners`` applies GitHub's *last match wins* precedence to a single
path, and ``audit_coverage`` resolves a whole repository file list, reporting
unowned files, dead rules, invalid owner handles, per-owner file counts, and
the coverage percentage.

Pattern semantics follow GitHub's gitignore-style subset:

- a pattern containing a ``/`` (other than a trailing one) is anchored at the
  repository root, otherwise it matches at any depth;
- a pattern naming a directory owns everything beneath it, and a trailing
  ``/`` restricts it to directories;
- an anchored pattern ending in ``/*`` only matches direct children;
- ``*`` and ``?`` never cross ``/``, while ``**`` spans directories.

As on GitHub, a rule with any invalid owner handle is ignored when resolving,
and a rule with no owners leaves matching files unowned.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from functools import lru_cache

_HANDLE = r"[A-Za-z0-9](?:-?[A-Za-z0-9]){0,38}"
_USER_RE = re.compile(rf"@{_HANDLE}")
_TEAM_RE = re.compile(rf"@{_HANDLE}/[A-Za-z0-9][A-Za-z0-9_.-]*")
_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+")


@dataclass(frozen=True)
class OwnerRule:
    """One ``pattern owner...`` line; ``line`` is its 1-based line number."""

    line: int
    pattern: str
    owners: tuple[str, ...]

    @property
    def invalid_owners(self) -> tuple[str, ...]:
        """Return the owner tokens that are not a user, team, or email."""
        return tuple(owner for owner in self.owners if not is_valid_owner(owner))

    def matches(self, path: str) -> bool:
        """Return ``True`` when the pattern matches repository file ``path``."""
        return _compile_pattern(self.pattern).fullmatch(normalize_path(path)) is not None


@dataclass(frozen=True)
class DeadRule:
    """A valid rule that never determines ownership of any file.

    ``reason`` is ``"unmatched"`` when the pattern matches no file, or
    ``"shadowed"`` when later rules override it for every file it matches;
    ``shadowed_by`` lists the line numbers of those overriding rules.
    """

    rule: OwnerRule
    reason: str
    shadowed_by: tuple[int, ...] = ()


@dataclass(frozen=True)
class InvalidOwner:
    """An owner handle that is not ``@user``, ``@org/team``, or an email."""

    line: int
    handle: str


@dataclass(frozen=True)
class CoverageReport:
    """Result of :func:`audit_coverage`.

    ``owners`` maps every de-duplicated file, in sorted order, to its effective
    owners.  ``owner_counts`` maps each owner, in sorted order, to the number
    of files it owns.  ``coverage_percent`` is the share of owned files rounded
    to two decimals, and ``100.0`` when there are no files.
    """

    owners: dict[str, tuple[str, ...]]
    unowned: tuple[str, ...]
    dead_rules: tuple[DeadRule, ...]
    invalid_owners: tuple[InvalidOwner, ...]
    owner_counts: dict[str, int]
    coverage_percent: float


def is_valid_owner(token: str) -> bool:
    """Return ``True`` for ``@user``, ``@org/team``, or an email address."""
    return any(regex.fullmatch(token) for regex in (_USER_RE, _TEAM_RE, _EMAIL_RE))


def normalize_path(path: str) -> str:
    """Return ``path`` as a repository-relative POSIX path."""
    path = path.replace("\\", "/")
    while path.startswith("./"):
        path = path[2:]
    return path.lstrip("/")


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


def resolve_owners(rules: Iterable[OwnerRule], path: str) -> tuple[str, ...]:
    """Return the owners of ``path`` from the last matching valid rule.

    Returns ``()`` when no valid rule matches or the winning rule has no owners.
    """
    rule = _winning_rule(tuple(rules), normalize_path(path))
    return rule.owners if rule else ()


def audit_coverage(content: str, files: Iterable[str]) -> CoverageReport:
    """Audit ``CODEOWNERS`` text against a repository file list."""
    rules = parse_codeowners(content)
    paths = sorted({normalize_path(path) for path in files})
    winners = {path: _winning_rule(rules, path) for path in paths}

    owners = {path: rule.owners if rule else () for path, rule in winners.items()}
    unowned = tuple(path for path, path_owners in owners.items() if not path_owners)
    counts = Counter(owner for path_owners in owners.values() for owner in path_owners)

    dead_rules = []
    for rule in rules:
        if rule.invalid_owners:
            continue
        matched = [path for path in paths if rule.matches(path)]
        if not matched:
            dead_rules.append(DeadRule(rule, "unmatched"))
        elif all(winners[path] is not rule for path in matched):
            overriding = tuple(sorted({winners[path].line for path in matched}))
            dead_rules.append(DeadRule(rule, "shadowed", overriding))

    invalid = tuple(
        InvalidOwner(rule.line, handle) for rule in rules for handle in rule.invalid_owners
    )
    owned = len(paths) - len(unowned)
    percent = round(100 * owned / len(paths), 2) if paths else 100.0
    return CoverageReport(
        owners=owners,
        unowned=unowned,
        dead_rules=tuple(dead_rules),
        invalid_owners=invalid,
        owner_counts=dict(sorted(counts.items())),
        coverage_percent=percent,
    )


def _winning_rule(rules: tuple[OwnerRule, ...], path: str) -> OwnerRule | None:
    for rule in reversed(rules):
        if not rule.invalid_owners and rule.matches(path):
            return rule
    return None


@lru_cache(maxsize=None)
def _compile_pattern(pattern: str) -> re.Pattern[str]:
    body = pattern[1:] if pattern.startswith("\\#") else pattern
    dir_only = body.endswith("/")
    body = body.rstrip("/")
    anchored = "/" in body
    body = body.lstrip("/")
    if not body:
        return re.compile(r"(?!)")

    out = [] if anchored else ["(?:.*/)?"]
    i = 0
    while i < len(body):
        if body.startswith("**/", i) and (i == 0 or body[i - 1] == "/"):
            out.append("(?:.*/)?")
            i += 3
        elif body.startswith("**", i):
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
        out.append("/.+")
    elif not (anchored and body.endswith("/*")):
        out.append("(?:/.*)?")
    return re.compile("".join(out))
