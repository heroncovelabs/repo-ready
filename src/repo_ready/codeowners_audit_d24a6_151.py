"""Audit GitHub ``CODEOWNERS`` coverage for a repository file list.

``parse_codeowners`` turns the file into ordered :class:`OwnerRule` entries,
``effective_owners`` applies GitHub's *last match wins* precedence to one
path, and ``audit_codeowners`` reports unowned files, dead rules, invalid
owner handles, per-owner file counts, and the coverage percentage.

Pattern semantics follow the gitignore subset GitHub documents:

- a pattern with no ``/`` except a trailing one matches at any depth; any
  other pattern is anchored at the repository root;
- a pattern naming a directory owns everything beneath it, a trailing ``/``
  restricts it to directories, and a final ``*`` segment (``docs/*``) only
  matches direct children;
- ``*`` and ``?`` never cross ``/``, while ``**`` spans directories.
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

    def matches(self, path: str) -> bool:
        """Return ``True`` when the pattern matches repository ``path``."""
        return _pattern_regex(self.pattern).fullmatch(path) is not None


@dataclass(frozen=True)
class DeadRule:
    """A rule that is the effective rule for no file.

    ``shadowed_by`` lists the lines of the later rules that win for every file
    the rule matches; it is empty when the rule matches no file at all.
    """

    rule: OwnerRule
    shadowed_by: tuple[int, ...]


@dataclass(frozen=True)
class InvalidOwner:
    """An owner handle that is not ``@user``, ``@org/team``, or an email."""

    line: int
    handle: str


@dataclass(frozen=True)
class CodeownersAudit:
    """Result of :func:`audit_codeowners`; every collection is sorted.

    ``owners`` maps each file to its effective owners (``()`` when unowned),
    ``owner_file_counts`` counts owned files per owner, and
    ``coverage_percent`` is the share of owned files rounded to two decimals
    (``100.0`` for an empty file list).
    """

    owners: dict[str, tuple[str, ...]]
    unowned: tuple[str, ...]
    dead_rules: tuple[DeadRule, ...]
    invalid_owners: tuple[InvalidOwner, ...]
    owner_file_counts: dict[str, int]
    coverage_percent: float


def is_valid_owner(handle: str) -> bool:
    """Return ``True`` for ``@user``, ``@org/team``, or an email address."""
    return any(regex.match(handle) for regex in (_USER_RE, _TEAM_RE, _EMAIL_RE))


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


def effective_owners(rules: Iterable[OwnerRule], path: str) -> tuple[str, ...]:
    """Return the owners from the last rule matching ``path``, or ``()``."""
    rule = _winning_rule(tuple(rules), repo_path(path))
    return rule.owners if rule else ()


def audit_codeowners(content: str, files: Iterable[str]) -> CodeownersAudit:
    """Audit ``CODEOWNERS`` text against the repository's ``files``.

    A file is unowned when no rule matches it or the winning rule lists no
    owners.
    """
    rules = parse_codeowners(content)
    paths = sorted(set(map(repo_path, files)))

    winners = {path: _winning_rule(rules, path) for path in paths}
    owners = {path: rule.owners if rule else () for path, rule in winners.items()}
    unowned = tuple(path for path, found in owners.items() if not found)

    dead_rules = []
    for rule in rules:
        matched = [path for path in paths if rule.matches(path)]
        if all(winners[path] is not rule for path in matched):
            shadowed_by = sorted({winners[path].line for path in matched})
            dead_rules.append(DeadRule(rule, tuple(shadowed_by)))

    invalid = tuple(
        InvalidOwner(rule.line, handle)
        for rule in rules
        for handle in rule.owners
        if not is_valid_owner(handle)
    )

    counts = Counter(owner for found in owners.values() for owner in set(found))
    owned = len(paths) - len(unowned)
    coverage = round(100 * owned / len(paths), 2) if paths else 100.0

    return CodeownersAudit(
        owners=owners,
        unowned=unowned,
        dead_rules=tuple(dead_rules),
        invalid_owners=invalid,
        owner_file_counts=dict(sorted(counts.items())),
        coverage_percent=coverage,
    )


def _winning_rule(rules: tuple[OwnerRule, ...], path: str) -> OwnerRule | None:
    return next((rule for rule in reversed(rules) if rule.matches(path)), None)


@lru_cache(maxsize=None)
def _pattern_regex(pattern: str) -> re.Pattern[str]:
    body = pattern[1:] if pattern.startswith("\\#") else pattern
    dir_only = body.endswith("/")
    body = body.strip("/")
    anchored = pattern.startswith("/") or "/" in body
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
        out.append("/.*")
    elif body != "*" and not body.endswith("/*"):
        out.append("(?:/.*)?")
    return re.compile("".join(out))
