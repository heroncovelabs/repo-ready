"""Parse GitHub ``CODEOWNERS`` files and audit ownership coverage.

``parse_codeowners`` turns the file into ordered :class:`OwnerRule` entries,
``resolve_owners`` applies GitHub's *last match wins* precedence to a single
path, and ``audit_ownership`` resolves a whole repository file list, reporting
unowned paths, dead rules, invalid owner handles, per-owner file counts, and
the coverage percentage.

Pattern semantics follow the gitignore subset GitHub documents:

- a pattern with a leading or inner ``/`` is anchored at the repository root,
  otherwise it matches at any depth;
- a trailing ``/`` matches directories only (everything beneath them), and a
  pattern naming a directory also owns everything beneath it;
- a final ``/*`` segment matches direct children only;
- ``*`` and ``?`` never cross ``/``; a ``**`` segment spans any number of
  directories.

As on GitHub, a line containing an invalid owner handle is skipped when
resolving owners, and a pattern with no owners leaves matching paths unowned.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

_USER_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9]){0,38}$")
_TEAM_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9]){0,38}/[A-Za-z0-9][A-Za-z0-9_.-]*$")
_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+$")


def is_valid_owner(handle: str) -> bool:
    """Return ``True`` for ``@user``, ``@org/team``, or an email address."""
    return bool(_USER_RE.match(handle) or _TEAM_RE.match(handle) or _EMAIL_RE.match(handle))


@dataclass(frozen=True)
class OwnerRule:
    """One ``pattern owner...`` line; ``line`` is its 1-based line number."""

    line: int
    pattern: str
    owners: tuple[str, ...]
    _regex: re.Pattern[str] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "_regex", compile_pattern(self.pattern))

    @property
    def invalid_owners(self) -> tuple[str, ...]:
        """Return the owner handles that are not a user, team, or email."""
        return tuple(owner for owner in self.owners if not is_valid_owner(owner))

    def matches(self, path: str) -> bool:
        """Return ``True`` when the pattern matches repository ``path``."""
        return bool(self._regex.match(normalize_path(path)))


@dataclass(frozen=True)
class InvalidOwner:
    """An owner handle on ``line`` that GitHub would reject."""

    line: int
    handle: str


@dataclass(frozen=True)
class DeadRule:
    """A rule that never decides ownership for any audited path.

    ``reason`` is ``"no-match"`` when the pattern matches no path, or
    ``"shadowed"`` when every matching path is won by the later rules listed
    in ``shadowed_by``.
    """

    rule: OwnerRule
    reason: str
    shadowed_by: tuple[int, ...] = ()


@dataclass(frozen=True)
class OwnershipAudit:
    """Result of :func:`audit_ownership`.

    ``owners`` maps every de-duplicated path (sorted) to its effective owners,
    ``()`` when unowned.  ``owner_file_counts`` is ordered by descending count,
    then owner.  ``coverage_percent`` is the owned share rounded to two
    decimals, and ``100.0`` when there are no paths.
    """

    owners: dict[str, tuple[str, ...]]
    unowned: tuple[str, ...]
    dead_rules: tuple[DeadRule, ...]
    invalid_owners: tuple[InvalidOwner, ...]
    owner_file_counts: dict[str, int]
    coverage_percent: float


def normalize_path(path: str) -> str:
    """Return ``path`` as a repository-relative, ``/``-separated path."""
    path = path.replace("\\", "/")
    while path.startswith("./"):
        path = path[2:]
    return path.strip("/")


def parse_codeowners(text: str) -> list[OwnerRule]:
    """Parse ``CODEOWNERS`` text into rules in file order.

    Blank lines and comments are skipped: a token starting with ``#`` ends the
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
    return rules


def compile_pattern(pattern: str) -> re.Pattern[str]:
    """Translate a ``CODEOWNERS`` pattern into a regex over repository paths."""
    body = pattern[1:] if pattern.startswith("\\#") else pattern
    dir_only = body.endswith("/")
    anchored = "/" in body.rstrip("/")
    segments = body.strip("/").split("/")

    regex = "^" if anchored else "^(?:.*/)?"
    for index, segment in enumerate(segments):
        last = index == len(segments) - 1
        if segment == "**":
            regex += ".*" if last else "(?:[^/]+/)*"
        else:
            regex += _translate_segment(segment) + ("" if last else "/")

    if segments[-1] == "**":
        regex += "$"
    elif dir_only:
        regex += "/.+$"
    elif segments[-1] == "*" and len(segments) > 1:
        regex += "$"
    else:
        regex += "(?:/.*)?$"
    return re.compile(regex)


def _translate_segment(segment: str) -> str:
    return "".join(
        "[^/]*" if char == "*" else "[^/]" if char == "?" else re.escape(char)
        for char in segment
    )


def _winning_rule(rules: Sequence[OwnerRule], path: str) -> OwnerRule | None:
    for rule in reversed(rules):
        if not rule.invalid_owners and rule.matches(path):
            return rule
    return None


def resolve_owners(rules: Sequence[OwnerRule], path: str) -> tuple[str, ...]:
    """Return the owners from the last valid rule matching ``path``."""
    rule = _winning_rule(rules, path)
    return rule.owners if rule else ()


def audit_ownership(rules: Sequence[OwnerRule], paths: Iterable[str]) -> OwnershipAudit:
    """Resolve owners for ``paths`` and report coverage gaps and rule issues.

    Rules with invalid owner handles are reported in ``invalid_owners`` and,
    since GitHub ignores them, excluded from resolution and dead-rule checks.
    """
    files = sorted({normalize_path(path) for path in paths} - {""})
    winners = {path: _winning_rule(rules, path) for path in files}
    owners = {path: rule.owners if rule else () for path, rule in winners.items()}
    unowned = tuple(path for path in files if not owners[path])

    dead_rules = []
    for rule in rules:
        if rule.invalid_owners:
            continue
        matched = [path for path in files if rule.matches(path)]
        if not matched:
            dead_rules.append(DeadRule(rule, "no-match"))
        elif all(winners[path] is not rule for path in matched):
            later = tuple(sorted({winners[path].line for path in matched}))
            dead_rules.append(DeadRule(rule, "shadowed", later))

    invalid = tuple(
        InvalidOwner(rule.line, handle) for rule in rules for handle in rule.invalid_owners
    )

    counts = Counter(owner for path in files for owner in dict.fromkeys(owners[path]))
    owner_file_counts = dict(sorted(counts.items(), key=lambda item: (-item[1], item[0])))

    owned = len(files) - len(unowned)
    coverage = round(100 * owned / len(files), 2) if files else 100.0
    return OwnershipAudit(
        owners, unowned, tuple(dead_rules), invalid, owner_file_counts, coverage
    )
