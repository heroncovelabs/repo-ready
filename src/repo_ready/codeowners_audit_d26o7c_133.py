"""Audit GitHub ``CODEOWNERS`` coverage of a repository file list.

``parse_rules`` reads ``CODEOWNERS`` text into ordered :class:`OwnerRule`
entries, ``effective_owners`` applies GitHub's *last match wins* precedence to
one path, and ``audit_coverage`` reports unowned files, dead (shadowed or
unmatched) rules, invalid owner handles, per-owner file counts and the
coverage percentage.

Pattern semantics follow the gitignore subset GitHub supports:

- a pattern containing a ``/`` other than a trailing one is anchored at the
  repository root; otherwise it matches at any depth;
- a trailing ``/`` matches a directory and everything beneath it;
- a pattern naming a directory also owns its contents, except that a final
  ``*`` segment (``docs/*``) only matches direct children;
- ``*`` and ``?`` never cross ``/``, while ``**`` spans directories.

As on GitHub, a rule with any invalid owner handle is ignored when resolving
owners, and a rule without owners leaves matching files unowned.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field

from .models import repo_path

_HANDLE_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9]){0,38}(?:/[A-Za-z0-9][A-Za-z0-9_.-]*)?$")
_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+$")


def is_valid_owner(handle: str) -> bool:
    """Return ``True`` for ``@user``, ``@org/team`` or an email address."""
    return bool(_HANDLE_RE.match(handle) or _EMAIL_RE.match(handle))


@dataclass(frozen=True)
class OwnerRule:
    """One ``pattern owner...`` line; ``line`` is its 1-based line number."""

    line: int
    pattern: str
    owners: tuple[str, ...]
    _regex: re.Pattern[str] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        body = self.pattern[1:] if self.pattern.startswith("\\#") else self.pattern
        anchored = "/" in body.rstrip("/")
        dir_only = body.endswith("/")
        object.__setattr__(self, "_regex", _compile(body.strip("/"), anchored, dir_only))

    @property
    def invalid_owners(self) -> tuple[str, ...]:
        """Return the owner handles that are not a user, team or email."""
        return tuple(owner for owner in self.owners if not is_valid_owner(owner))

    def matches(self, path: str) -> bool:
        """Return ``True`` when the pattern matches repository ``path``."""
        return bool(self._regex.fullmatch(path))


@dataclass(frozen=True)
class DeadRule:
    """A rule that never decides ownership.

    ``reason`` is ``"shadowed"`` when every matching file is won by a later
    rule (listed in ``shadowed_by``), or ``"unmatched"`` when no file matches.
    """

    rule: OwnerRule
    reason: str
    shadowed_by: tuple[int, ...] = ()


@dataclass(frozen=True)
class InvalidOwner:
    """An owner handle that GitHub would reject, with its rule's line."""

    line: int
    handle: str


@dataclass(frozen=True)
class CoverageReport:
    """Result of :func:`audit_coverage`; every collection is sorted.

    ``assignments`` maps each de-duplicated file to its effective owners (empty
    when unowned).  ``owner_counts`` counts the files each owner owns, sorted
    by owner.  ``coverage_percent`` is rounded to two decimals and is ``100.0``
    for an empty file list.
    """

    rules: tuple[OwnerRule, ...]
    assignments: tuple[tuple[str, tuple[str, ...]], ...]
    unowned: tuple[str, ...]
    dead_rules: tuple[DeadRule, ...]
    invalid_owners: tuple[InvalidOwner, ...]
    owner_counts: tuple[tuple[str, int], ...]
    coverage_percent: float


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
    rule = _winning_rule(tuple(rules), repo_path(path))
    return rule.owners if rule else ()


def audit_coverage(content: str, files: Iterable[str]) -> CoverageReport:
    """Audit ``CODEOWNERS`` text against a repository file list."""
    rules = parse_rules(content)
    paths = sorted(set(map(repo_path, files)))

    winners = {path: _winning_rule(rules, path) for path in paths}
    assignments = tuple((path, rule.owners if rule else ()) for path, rule in winners.items())
    unowned = tuple(path for path, owners in assignments if not owners)

    counts: dict[str, int] = {}
    for _, owners in assignments:
        for owner in set(owners):
            counts[owner] = counts.get(owner, 0) + 1

    dead_rules = []
    for rule in rules:
        if rule.invalid_owners:
            continue
        matched = [path for path in paths if rule.matches(path)]
        if not matched:
            dead_rules.append(DeadRule(rule, "unmatched"))
        elif all(winners[path] is not rule for path in matched):
            later = sorted({winners[path].line for path in matched})
            dead_rules.append(DeadRule(rule, "shadowed", tuple(later)))

    invalid = tuple(
        InvalidOwner(rule.line, handle) for rule in rules for handle in rule.invalid_owners
    )
    owned = len(paths) - len(unowned)
    percent = round(100 * owned / len(paths), 2) if paths else 100.0
    return CoverageReport(
        rules=rules,
        assignments=assignments,
        unowned=unowned,
        dead_rules=tuple(dead_rules),
        invalid_owners=invalid,
        owner_counts=tuple(sorted(counts.items())),
        coverage_percent=percent,
    )


def _winning_rule(rules: tuple[OwnerRule, ...], path: str) -> OwnerRule | None:
    for rule in reversed(rules):
        if not rule.invalid_owners and rule.matches(path):
            return rule
    return None


def _compile(body: str, anchored: bool, dir_only: bool) -> re.Pattern[str]:
    if not body:
        return re.compile(r"(?!)")
    out = [] if anchored else ["(?:.*/)?"]
    i = 0
    while i < len(body):
        if body.startswith("**/", i):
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
    children_only = body == "*" or body.endswith("/*")
    if dir_only:
        out.append("/.+")
    elif not children_only:
        out.append("(?:/.+)?")
    return re.compile("".join(out))
