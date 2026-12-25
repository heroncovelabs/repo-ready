"""Parse GitHub ``CODEOWNERS`` files and audit ownership coverage.

``parse_codeowners`` turns the file into ordered :class:`OwnerRule` entries,
``effective_rule`` applies *last match wins* precedence to one path, and
``audit_ownership`` resolves a whole file list into owned and unowned paths,
dead rules, invalid owner handles, per-owner file counts, and coverage.

Pattern semantics follow GitHub's gitignore-style subset:

- a pattern containing a ``/`` other than a trailing one is anchored at the
  repository root; otherwise it matches at any depth;
- a trailing ``/`` (``docs/``) matches everything beneath that directory, and
  a pattern naming a directory without it also owns its contents;
- a final ``*`` segment (``docs/*``) matches direct children only;
- ``*`` and ``?`` never cross ``/``, while ``**`` spans directories.

As on GitHub, a rule containing an invalid owner handle is ignored when
resolving owners, and a rule without owners leaves its paths unowned.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass

from .models import repo_path

_MAX_HANDLE_LENGTH = 39
_USER_RE = re.compile(r"@([A-Za-z0-9](?:-?[A-Za-z0-9])*)")
_TEAM_RE = re.compile(r"@([A-Za-z0-9](?:-?[A-Za-z0-9])*)/[A-Za-z0-9][A-Za-z0-9_.-]*")
_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+")


def is_valid_owner(handle: str) -> bool:
    """Return ``True`` for ``@user``, ``@org/team``, or an email address."""
    for regex in (_USER_RE, _TEAM_RE):
        match = regex.fullmatch(handle)
        if match:
            return len(match.group(1)) <= _MAX_HANDLE_LENGTH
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
        return "/" in self.pattern.rstrip("/")

    @property
    def invalid_owners(self) -> tuple[str, ...]:
        return tuple(owner for owner in self.owners if not is_valid_owner(owner))

    def matches(self, path: str) -> bool:
        """Return ``True`` when the pattern matches repository-relative ``path``."""
        regex = _compile(self.pattern)
        return regex is not None and regex.fullmatch(repo_path(path)) is not None


@dataclass(frozen=True)
class DeadRule:
    """A rule that is the effective rule for no file.

    ``reason`` is ``"unmatched"`` when the rule matches no file, or
    ``"shadowed"`` when every file it matches is claimed by the later rules on
    lines ``shadowed_by``.
    """

    rule: OwnerRule
    reason: str
    shadowed_by: tuple[int, ...] = ()


@dataclass(frozen=True)
class InvalidOwner:
    line: int
    handle: str


@dataclass(frozen=True)
class OwnershipAudit:
    """Result of :func:`audit_ownership`; every collection is sorted.

    ``assignments`` maps each de-duplicated file to its effective owners
    (``()`` when unowned).  ``owner_counts`` holds ``(owner, files)`` pairs
    ordered by descending count, then owner.
    """

    assignments: tuple[tuple[str, tuple[str, ...]], ...]
    unowned: tuple[str, ...]
    dead_rules: tuple[DeadRule, ...]
    invalid_owners: tuple[InvalidOwner, ...]
    owner_counts: tuple[tuple[str, int], ...]

    @property
    def coverage_percent(self) -> float:
        """Percentage of files with an owner, rounded to two decimals.

        An empty file list counts as fully covered.
        """
        total = len(self.assignments)
        if not total:
            return 100.0
        return round(100 * (total - len(self.unowned)) / total, 2)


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


def effective_rule(rules: Iterable[OwnerRule], path: str) -> OwnerRule | None:
    """Return the last rule with valid owners that matches ``path``."""
    for rule in reversed(tuple(rules)):
        if not rule.invalid_owners and rule.matches(path):
            return rule
    return None


def audit_ownership(content: str, files: Iterable[str]) -> OwnershipAudit:
    """Resolve owners for ``files`` and report gaps in ``CODEOWNERS`` text."""
    rules = parse_codeowners(content)
    paths = sorted(set(map(repo_path, files)))

    winners = {path: effective_rule(rules, path) for path in paths}
    assignments = tuple((path, rule.owners if rule else ()) for path, rule in winners.items())
    unowned = tuple(path for path, owners in assignments if not owners)

    dead_rules = []
    for rule in rules:
        if rule.invalid_owners:
            continue
        matched = [path for path in paths if rule.matches(path)]
        if not matched:
            dead_rules.append(DeadRule(rule, "unmatched"))
        elif all(winners[path] is not rule for path in matched):
            shadowed_by = tuple(sorted({winners[path].line for path in matched}))
            dead_rules.append(DeadRule(rule, "shadowed", shadowed_by))

    invalid_owners = tuple(
        InvalidOwner(rule.line, handle) for rule in rules for handle in rule.invalid_owners
    )

    counts = Counter(owner for _, owners in assignments for owner in owners)
    owner_counts = tuple(sorted(counts.items(), key=lambda item: (-item[1], item[0])))

    return OwnershipAudit(assignments, unowned, tuple(dead_rules), invalid_owners, owner_counts)


def _compile(pattern: str) -> re.Pattern[str] | None:
    anchored = "/" in pattern.rstrip("/")
    directory = pattern.endswith("/")
    body = pattern.strip("/")
    if body.startswith("\\#"):
        body = body[1:]
    if not body:
        return None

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

    if directory:
        out.append("/.+")
    elif body != "*" and not body.endswith("/*"):
        out.append("(?:/.+)?")
    return re.compile("".join(out))
