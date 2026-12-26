"""Parse GitHub ``CODEOWNERS`` files and audit ownership coverage.

``parse_codeowners`` turns the file into ordered :class:`OwnerRule` entries,
``resolve_owners`` applies GitHub's *last match wins* precedence to one path,
and ``audit_ownership`` resolves a whole file list, reporting unowned paths,
dead (never winning) rules, invalid owner handles, per-owner file counts, and
the coverage percentage.

Pattern semantics follow the gitignore subset GitHub supports:

- a pattern with a leading or inner ``/`` is anchored at the repository root;
  otherwise it matches at any depth;
- a trailing ``/`` matches a directory, i.e. everything beneath it;
- a pattern naming a directory owns everything beneath it, except that a final
  ``*`` segment (``docs/*``) only matches direct children;
- ``*`` and ``?`` never cross ``/``; ``**`` segments span any number of
  directories.

As on GitHub, a rule with an invalid owner handle is ignored when resolving.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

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

    @property
    def invalid_owners(self) -> tuple[str, ...]:
        """Return owner tokens that are not ``@user``, ``@org/team`` or an email."""
        return tuple(owner for owner in self.owners if not is_valid_owner(owner))

    @property
    def anchored(self) -> bool:
        """Return ``True`` when the pattern only matches from the repository root."""
        return "/" in self.pattern.rstrip("/")

    def matches(self, path: str) -> bool:
        """Return ``True`` when the pattern matches repository-relative ``path``."""
        return _matches(self.pattern, self.anchored, path)


@dataclass(frozen=True)
class DeadRule:
    """A rule that never decides ownership of any audited path.

    ``reason`` is ``"shadowed"`` when every path it matches is won by a later
    rule (listed in ``shadowed_by``), or ``"unmatched"`` when it matches none.
    """

    rule: OwnerRule
    reason: str
    shadowed_by: tuple[int, ...] = ()


@dataclass(frozen=True)
class InvalidOwner:
    """An owner handle on ``line`` that GitHub would reject."""

    line: int
    owner: str


@dataclass(frozen=True)
class OwnershipAudit:
    """Result of :func:`audit_ownership`.

    ``owners`` maps every de-duplicated path (sorted) to its effective owners;
    ``owner_counts`` maps each owner to the number of files it owns, sorted by
    owner; ``coverage_percent`` is the owned share rounded to two decimals and
    ``100.0`` when there are no paths.
    """

    owners: dict[str, tuple[str, ...]]
    unowned: tuple[str, ...]
    dead_rules: tuple[DeadRule, ...]
    invalid_owners: tuple[InvalidOwner, ...]
    owner_counts: dict[str, int]
    coverage_percent: float


def is_valid_owner(token: str) -> bool:
    """Return ``True`` for ``@user``, ``@org/team``, or an email address."""
    return bool(_USER_RE.match(token) or _TEAM_RE.match(token) or _EMAIL_RE.match(token))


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
        if pattern.startswith("\\#"):
            pattern = pattern[1:]
        owners = []
        for token in rest:
            if token.startswith("#"):
                break
            owners.append(token)
        rules.append(OwnerRule(number, pattern, tuple(owners)))
    return tuple(rules)


def resolve_owners(rules: Sequence[OwnerRule], path: str) -> tuple[str, ...]:
    """Return the owners of ``path`` from the last matching valid rule, or ``()``."""
    rule = _winning_rule(rules, repo_path(path))
    return rule.owners if rule else ()


def audit_ownership(content: str, paths: Iterable[str]) -> OwnershipAudit:
    """Resolve ownership for ``paths`` against ``CODEOWNERS`` text and audit it."""
    rules = parse_codeowners(content)
    files = sorted(set(map(repo_path, paths)))

    winners = {path: _winning_rule(rules, path) for path in files}
    owners = {path: rule.owners if rule else () for path, rule in winners.items()}
    unowned = tuple(path for path, owned_by in owners.items() if not owned_by)
    counts = Counter(owner for owned_by in owners.values() for owner in owned_by)

    dead_rules = []
    for rule in rules:
        if rule.invalid_owners:
            continue
        matched = [path for path in files if rule.matches(path)]
        if not matched:
            dead_rules.append(DeadRule(rule, "unmatched"))
        elif all(winners[path] is not rule for path in matched):
            overriding = sorted({winners[path].line for path in matched})
            dead_rules.append(DeadRule(rule, "shadowed", tuple(overriding)))

    invalid = tuple(
        InvalidOwner(rule.line, owner) for rule in rules for owner in rule.invalid_owners
    )
    owned = len(files) - len(unowned)
    coverage = round(100 * owned / len(files), 2) if files else 100.0
    return OwnershipAudit(
        owners=owners,
        unowned=unowned,
        dead_rules=tuple(dead_rules),
        invalid_owners=invalid,
        owner_counts=dict(sorted(counts.items())),
        coverage_percent=coverage,
    )


def _winning_rule(rules: Sequence[OwnerRule], path: str) -> OwnerRule | None:
    for rule in reversed(rules):
        if not rule.invalid_owners and rule.matches(path):
            return rule
    return None


def _matches(pattern: str, anchored: bool, path: str) -> bool:
    dir_only = pattern.endswith("/")
    body = pattern.strip("/")
    if not body:
        return False
    regex = _compile(body, anchored)

    parts = path.split("/")
    candidates = ["/".join(parts[:end]) for end in range(1, len(parts))]
    if not dir_only:
        if body == "*" or body.endswith("/*"):
            candidates = []
        candidates.append(path)
    return any(regex.fullmatch(candidate) for candidate in candidates)


def _compile(body: str, anchored: bool) -> re.Pattern[str]:
    out = [] if anchored else ["(?:.*/)?"]
    segments = body.split("/")
    for index, segment in enumerate(segments):
        last = index == len(segments) - 1
        if segment == "**":
            out.append(".*" if last else "(?:.*/)?")
            continue
        for char in segment:
            if char == "*":
                out.append("[^/]*")
            elif char == "?":
                out.append("[^/]")
            else:
                out.append(re.escape(char))
        if not last:
            out.append("/")
    return re.compile("".join(out))
