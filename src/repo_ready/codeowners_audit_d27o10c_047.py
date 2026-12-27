"""Parse GitHub ``CODEOWNERS`` files and audit ownership coverage of a file list.

``parse_codeowners`` turns the file into ordered :class:`OwnerRule` entries,
``effective_owners`` applies *last match wins* precedence to one path, and
``audit_coverage`` resolves a whole repository file list, reporting unowned
paths, dead rules, invalid owner handles, per-owner file counts and the
coverage percentage.

Pattern semantics follow the gitignore subset GitHub documents:

- a pattern with a leading or inner ``/`` is anchored at the repository root,
  otherwise it matches at any depth;
- a trailing ``/`` matches directories only, i.e. everything beneath them;
- a pattern naming a directory owns everything beneath it, except that a final
  ``*`` segment (``docs/*``) matches direct children only;
- ``*`` and ``?`` never cross ``/``; ``**/`` and a trailing ``/**`` span any
  number of directories.

As on GitHub, a line containing an invalid owner handle is ignored when
resolving owners, and a matching rule without owners leaves paths unowned.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field

_USER_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9]){0,38}$")
_TEAM_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9]){0,38}/[A-Za-z0-9][A-Za-z0-9_.-]*$")
_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+$")


def is_valid_owner(handle: str) -> bool:
    """Return ``True`` for ``@user``, ``@org/team`` or an email address."""
    return bool(_USER_RE.match(handle) or _TEAM_RE.match(handle) or _EMAIL_RE.match(handle))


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
        return "/" in _body(self.pattern).rstrip("/")

    @property
    def invalid_owners(self) -> tuple[str, ...]:
        """Return the owner handles that are not a user, team or email."""
        return tuple(owner for owner in self.owners if not is_valid_owner(owner))

    def matches(self, path: str) -> bool:
        """Return ``True`` when the pattern matches repository-relative ``path``."""
        return self._regex.match(path.lstrip("/")) is not None


@dataclass(frozen=True)
class DeadRule:
    """A rule that never decides ownership.

    ``reason`` is ``"unmatched"`` when no file matches the rule, or
    ``"shadowed"`` when every matching file is won by a later rule; the
    winning lines are listed in ``shadowed_by``.
    """

    rule: OwnerRule
    reason: str
    shadowed_by: tuple[int, ...] = ()


@dataclass(frozen=True)
class InvalidOwner:
    """An owner handle that is not a valid user, team or email."""

    line: int
    handle: str


@dataclass(frozen=True)
class CoverageReport:
    """Result of :func:`audit_coverage`; every sequence is sorted.

    ``owners`` maps each de-duplicated file to its effective owners.
    ``owner_counts`` lists ``(owner, files)`` by descending count, then owner.
    """

    owners: dict[str, tuple[str, ...]]
    unowned: tuple[str, ...]
    dead_rules: tuple[DeadRule, ...]
    invalid_owners: tuple[InvalidOwner, ...]
    owner_counts: tuple[tuple[str, int], ...]

    @property
    def total(self) -> int:
        return len(self.owners)

    @property
    def coverage_percent(self) -> float:
        """Return the owned share of files as a percentage rounded to 2 places."""
        if not self.owners:
            return 100.0
        return round(100 * (self.total - len(self.unowned)) / self.total, 2)


def parse_codeowners(text: str) -> tuple[OwnerRule, ...]:
    """Parse ``CODEOWNERS`` text into rules in file order.

    Blank lines and comments are skipped; a token starting with ``#`` ends the
    line, and ``\\#`` escapes a pattern that starts with ``#``.
    """
    rules = []
    for number, raw in enumerate(text.splitlines(), start=1):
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
    """Return the last valid rule matching ``path``, or ``None``."""
    for rule in reversed(tuple(rules)):
        if not rule.invalid_owners and rule.matches(path):
            return rule
    return None


def effective_owners(rules: Iterable[OwnerRule], path: str) -> tuple[str, ...]:
    """Return the owners of ``path``; ``()`` when it is unowned."""
    rule = winning_rule(rules, path)
    return rule.owners if rule else ()


def audit_coverage(text: str, files: Iterable[str]) -> CoverageReport:
    """Resolve owners for ``files`` against ``CODEOWNERS`` ``text``."""
    rules = parse_codeowners(text)
    paths = sorted({path.lstrip("/") for path in files})
    winners = {path: winning_rule(rules, path) for path in paths}
    owners = {path: rule.owners if rule else () for path, rule in winners.items()}

    dead = []
    for rule in rules:
        if rule.invalid_owners:
            continue
        matched = [path for path in paths if rule.matches(path)]
        if not matched:
            dead.append(DeadRule(rule, "unmatched"))
        elif all(winners[path] is not rule for path in matched):
            lines = tuple(sorted({winners[path].line for path in matched}))
            dead.append(DeadRule(rule, "shadowed", lines))

    counts = Counter(owner for path_owners in owners.values() for owner in path_owners)
    return CoverageReport(
        owners=owners,
        unowned=tuple(path for path in paths if not owners[path]),
        dead_rules=tuple(dead),
        invalid_owners=tuple(
            InvalidOwner(rule.line, handle) for rule in rules for handle in rule.invalid_owners
        ),
        owner_counts=tuple(sorted(counts.items(), key=lambda item: (-item[1], item[0]))),
    )


def _body(pattern: str) -> str:
    return pattern[1:] if pattern.startswith("\\#") else pattern


def _compile(pattern: str) -> re.Pattern[str]:
    body = _body(pattern)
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
        elif body.startswith("/**", i) and i + 3 == len(body):
            out.append("/.*")
            i += 3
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
    elif body != "*" and not body.endswith("/*"):
        out.append("(?:/.+)?")
    return re.compile("".join(out) + r"\Z")
