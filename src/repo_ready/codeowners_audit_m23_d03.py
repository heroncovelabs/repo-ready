"""Parse GitHub ``CODEOWNERS`` files and audit ownership coverage.

``parse_codeowners`` turns the file into ordered :class:`OwnerRule` entries,
``effective_owners`` applies *last match wins* precedence to one path, and
``audit_coverage`` resolves a whole repository file list into an
:class:`OwnershipReport` with unowned paths, dead rules, invalid owner
handles, per-owner file counts, and a coverage percentage.

Pattern semantics follow the gitignore subset GitHub documents:

- a pattern containing a ``/`` (other than a trailing one) is anchored at the
  repository root, otherwise it matches at any depth;
- a trailing ``/`` matches a directory prefix, i.e. everything beneath it;
- a pattern naming a directory also owns everything beneath it, except that a
  final ``*`` segment (``docs/*``) only matches direct children;
- ``*`` and ``?`` never cross ``/``; ``**`` spans any number of directories.

As on GitHub, a rule with any invalid owner handle is ignored when resolving.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from functools import cached_property

_USER_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9]){0,38}$")
_TEAM_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9]){0,38}/[A-Za-z0-9][A-Za-z0-9_.-]*$")
_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+$")


def is_valid_owner(handle: str) -> bool:
    """Return ``True`` for ``@user``, ``@org/team``, or an email address."""
    return any(regex.match(handle) for regex in (_USER_RE, _TEAM_RE, _EMAIL_RE))


@dataclass(frozen=True)
class OwnerRule:
    """One ``pattern owner...`` line; ``line`` is its 1-based line number."""

    line: int
    pattern: str
    owners: tuple[str, ...]

    @property
    def invalid_owners(self) -> tuple[str, ...]:
        return tuple(owner for owner in self.owners if not is_valid_owner(owner))

    @cached_property
    def _matcher(self) -> tuple[re.Pattern[str], bool, bool]:
        """Return the compiled pattern and whether it may match ancestors / the file."""
        body = self.pattern[1:] if self.pattern.startswith("\\#") else self.pattern
        dir_only = body.endswith("/")
        anchored = body.startswith("/") or "/" in body.strip("/")
        body = body.strip("/")
        regex = _glob_to_regex(body, anchored) if body else re.compile(r"(?!)")
        # ``docs/*`` owns direct children only, so its ancestors must not match.
        last_segment_star = body.rsplit("/", 1)[-1] == "*"
        return regex, dir_only or not last_segment_star, not dir_only

    def matches(self, path: str) -> bool:
        """Return ``True`` when the rule matches repository-relative ``path``."""
        regex, match_ancestors, match_file = self._matcher
        parts = path.strip("/").split("/")
        candidates = []
        if match_ancestors:
            candidates = ["/".join(parts[:end]) for end in range(1, len(parts))]
        if match_file:
            candidates.append("/".join(parts))
        return any(regex.fullmatch(candidate) for candidate in candidates)


@dataclass(frozen=True)
class DeadRule:
    """A rule that never decides ownership.

    ``reason`` is ``"no-match"`` when no file matches the pattern, or
    ``"shadowed"`` when later rules override it for every matching file;
    ``shadowed_by`` lists the line numbers of those overriding rules.
    """

    rule: OwnerRule
    reason: str
    shadowed_by: tuple[int, ...] = ()


@dataclass(frozen=True)
class InvalidOwner:
    """An owner handle that is not a valid user, team, or email."""

    line: int
    handle: str


@dataclass(frozen=True)
class OwnershipReport:
    """Result of :func:`audit_coverage`; every collection is sorted.

    ``owners_by_path`` maps each de-duplicated file to its effective owners
    (``()`` when unowned).  ``coverage_percent`` is the share of owned files,
    rounded to two decimals, and ``100.0`` for an empty file list.
    """

    owners_by_path: dict[str, tuple[str, ...]]
    unowned: tuple[str, ...]
    dead_rules: tuple[DeadRule, ...]
    invalid_owners: tuple[InvalidOwner, ...]
    owner_file_counts: dict[str, int]
    coverage_percent: float


def parse_codeowners(content: str) -> tuple[OwnerRule, ...]:
    """Parse ``CODEOWNERS`` text into rules in file order.

    Blank lines and ``#`` comments are skipped, an owner token starting with
    ``#`` starts an inline comment, and ``\\#`` escapes a leading ``#`` in a
    pattern.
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
    rule = _winning_rule(tuple(rules), path)
    return rule.owners if rule else ()


def audit_coverage(content: str, paths: Iterable[str]) -> OwnershipReport:
    """Audit ``CODEOWNERS`` text against a repository file list."""
    rules = parse_codeowners(content)
    files = sorted({path.strip("/") for path in paths})

    winners = {path: _winning_rule(rules, path) for path in files}
    owners_by_path = {path: rule.owners if rule else () for path, rule in winners.items()}
    unowned = tuple(path for path, owners in owners_by_path.items() if not owners)
    counts = Counter(owner for owners in owners_by_path.values() for owner in set(owners))

    dead_rules = []
    for rule in rules:
        if rule.invalid_owners:
            continue
        matched = [path for path in files if rule.matches(path)]
        if not matched:
            dead_rules.append(DeadRule(rule, "no-match"))
        elif all(winners[path] is not rule for path in matched):
            overriding = tuple(sorted({winners[path].line for path in matched}))
            dead_rules.append(DeadRule(rule, "shadowed", overriding))

    invalid = tuple(
        InvalidOwner(rule.line, handle) for rule in rules for handle in rule.invalid_owners
    )
    owned = len(files) - len(unowned)
    coverage = round(100 * owned / len(files), 2) if files else 100.0
    return OwnershipReport(
        owners_by_path=owners_by_path,
        unowned=unowned,
        dead_rules=tuple(dead_rules),
        invalid_owners=invalid,
        owner_file_counts=dict(sorted(counts.items())),
        coverage_percent=coverage,
    )


def _winning_rule(rules: tuple[OwnerRule, ...], path: str) -> OwnerRule | None:
    for rule in reversed(rules):
        if not rule.invalid_owners and rule.matches(path):
            return rule
    return None


def _glob_to_regex(body: str, anchored: bool) -> re.Pattern[str]:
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
    return re.compile("".join(out))
