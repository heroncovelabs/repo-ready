"""Parse GitHub ``CODEOWNERS`` files and audit ownership coverage.

``parse_codeowners`` turns the file into ordered :class:`OwnerRule` entries,
``effective_rule`` applies GitHub's *last match wins* precedence to one path,
and ``audit_ownership`` resolves a whole file list into owned and unowned
paths, dead rules, invalid owner handles, per-owner file counts, and a
coverage percentage.

Supported pattern syntax (the gitignore subset GitHub honours):

- ``#`` starts a comment, either on its own line or after the owners; ``\\#``
  escapes a pattern that begins with ``#``;
- a pattern containing a ``/`` other than a trailing one is anchored at the
  repository root, otherwise it matches at any depth;
- a trailing ``/`` matches a directory and everything beneath it, and a
  pattern naming a directory also owns everything beneath it;
- ``*`` and ``?`` never cross ``/``; ``**/`` and a trailing ``/**`` span any
  number of directories; a final ``/*`` segment matches direct children only.

A rule with an invalid owner handle is skipped when resolving, as GitHub
does, and a rule with no owners leaves the paths it wins unowned.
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
        """Return ``True`` when the pattern matches repository-relative ``path``."""
        regex = _compile(self.pattern)
        return bool(regex and regex.fullmatch(path))


@dataclass(frozen=True)
class DeadRule:
    """A rule that is the effective rule for none of the audited paths.

    ``shadowed_by`` lists the lines of the later rules that win every path the
    rule matches; it is empty when the rule matches no path at all.
    """

    rule: OwnerRule
    shadowed_by: tuple[int, ...]


@dataclass(frozen=True)
class InvalidOwner:
    """An owner handle that is not ``@user``, ``@org/team``, or an email."""

    line: int
    owner: str


@dataclass(frozen=True)
class OwnershipReport:
    """Result of :func:`audit_ownership`.

    ``owners`` maps every audited path (sorted) to its effective owners, which
    is ``()`` for unowned paths.  ``owner_counts`` maps each owner (sorted) to
    the number of paths it owns.
    """

    owners: dict[str, tuple[str, ...]]
    dead_rules: tuple[DeadRule, ...]
    invalid_owners: tuple[InvalidOwner, ...]
    owner_counts: dict[str, int]

    @property
    def unowned(self) -> tuple[str, ...]:
        return tuple(path for path, owners in self.owners.items() if not owners)

    @property
    def coverage_percent(self) -> float:
        """Return the owned share of paths as a percentage rounded to 2 places."""
        if not self.owners:
            return 100.0
        owned = len(self.owners) - len(self.unowned)
        return round(100 * owned / len(self.owners), 2)


def is_valid_owner(token: str) -> bool:
    """Return ``True`` for ``@user``, ``@org/team``, or an email address."""
    handle = _USER_RE.match(token) or _TEAM_RE.match(token)
    if handle:
        return len(handle.group(1)) <= _MAX_HANDLE_LENGTH
    return bool(_EMAIL_RE.match(token))


def parse_codeowners(content: str) -> tuple[OwnerRule, ...]:
    """Parse ``CODEOWNERS`` text into rules in file order.

    Blank and comment lines are skipped and a token starting with ``#`` ends
    the owner list.  Owner tokens are kept verbatim so invalid ones can be
    reported.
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


def audit_ownership(content: str, paths: Iterable[str]) -> OwnershipReport:
    """Resolve ``CODEOWNERS`` text against a repository file list."""
    rules = parse_codeowners(content)
    files = sorted(set(map(repo_path, paths)))
    winners = {path: effective_rule(rules, path) for path in files}
    owners = {path: rule.owners if rule else () for path, rule in winners.items()}

    dead_rules = []
    for rule in rules:
        if rule.invalid_owners:
            continue
        matched = [path for path in files if rule.matches(path)]
        if all(winners[path] is not rule for path in matched):
            shadowed_by = sorted({winners[path].line for path in matched})
            dead_rules.append(DeadRule(rule, tuple(shadowed_by)))

    invalid_owners = tuple(
        InvalidOwner(rule.line, owner) for rule in rules for owner in rule.invalid_owners
    )
    counts = Counter(owner for path_owners in owners.values() for owner in path_owners)
    return OwnershipReport(
        owners=owners,
        dead_rules=tuple(dead_rules),
        invalid_owners=invalid_owners,
        owner_counts=dict(sorted(counts.items())),
    )


@lru_cache(maxsize=None)
def _compile(pattern: str) -> re.Pattern[str] | None:
    body = pattern[1:] if pattern.startswith("\\#") else pattern
    dir_only = body.endswith("/")
    anchored = "/" in body.rstrip("/")
    body = body.strip("/")
    if not body:
        return None

    out = [] if anchored else ["(?:.*/)?"]
    i = 0
    while i < len(body):
        if body.startswith("**/", i) and (i == 0 or body[i - 1] == "/"):
            out.append("(?:.*/)?")
            i += 3
        elif body.endswith("/**") and i == len(body) - 2:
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
