"""Parse GitHub ``CODEOWNERS`` files and audit ownership coverage.

``parse_rules`` turns ``CODEOWNERS`` text into ordered :class:`OwnerRule`
entries, ``effective_owners`` resolves a path with GitHub's *last match wins*
precedence, and ``audit_ownership`` reports unowned files, dead rules, invalid
owner handles, per-owner file counts, and the coverage percentage.

Supported pattern syntax (the gitignore subset GitHub honours):

- ``#`` starts a comment, either on its own line or after the owners; ``\\#``
  escapes a pattern that begins with ``#``;
- a pattern containing ``/`` (other than a trailing one) is anchored at the
  repository root, otherwise it matches at any depth;
- a trailing ``/`` matches a directory and everything beneath it, and a
  pattern naming a directory also owns its contents, except that a final
  ``/*`` only matches direct children;
- ``*`` and ``?`` never cross ``/``; ``**`` spans any number of directories.

As on GitHub, a rule with an invalid owner handle is ignored when resolving
owners, and a rule without owners makes matching paths unowned.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field

from .models import repo_path

_MAX_USERNAME_LENGTH = 39
_HANDLE_RE = re.compile(r"^@([A-Za-z0-9](?:-?[A-Za-z0-9])*)(?:/[A-Za-z0-9][A-Za-z0-9_.-]*)?$")
_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+$")


def is_valid_handle(owner: str) -> bool:
    """Return ``True`` for ``@user``, ``@org/team``, or an email address."""
    match = _HANDLE_RE.match(owner)
    if match:
        return len(match.group(1)) <= _MAX_USERNAME_LENGTH
    return bool(_EMAIL_RE.match(owner))


@dataclass(frozen=True)
class OwnerRule:
    """One ``pattern owner...`` line; ``line`` is its 1-based line number."""

    line: int
    pattern: str
    owners: tuple[str, ...]
    _regex: re.Pattern[str] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "_regex", _compile_pattern(self.pattern))

    @property
    def anchored(self) -> bool:
        """Return ``True`` when the pattern only matches from the repository root."""
        return "/" in self.pattern.rstrip("/")

    @property
    def invalid_handles(self) -> tuple[str, ...]:
        """Return the owner tokens that are not a valid user, team, or email."""
        return tuple(owner for owner in self.owners if not is_valid_handle(owner))

    def matches(self, path: str) -> bool:
        """Return ``True`` when the pattern matches repository-relative ``path``."""
        return self._regex.fullmatch(path) is not None


@dataclass(frozen=True)
class DeadRule:
    """A rule that never decides ownership of any file.

    ``reason`` is ``"unmatched"`` when no file matches the rule, or
    ``"shadowed"`` when every matching file is claimed by the later rules on
    ``shadowed_by`` (sorted line numbers).
    """

    rule: OwnerRule
    reason: str
    shadowed_by: tuple[int, ...] = ()


@dataclass(frozen=True)
class InvalidHandle:
    """An owner token on ``line`` that is not a valid handle or email."""

    line: int
    handle: str


@dataclass(frozen=True)
class OwnershipReport:
    """Result of :func:`audit_ownership`; every collection is sorted.

    ``assignments`` maps each owned file to its owners, ``owner_counts`` pairs
    each owner with the number of files it owns, and ``coverage_percent`` is
    the share of owned files rounded to two decimals (``100.0`` for no files).
    """

    assignments: tuple[tuple[str, tuple[str, ...]], ...]
    unowned: tuple[str, ...]
    dead_rules: tuple[DeadRule, ...]
    invalid_handles: tuple[InvalidHandle, ...]
    owner_counts: tuple[tuple[str, int], ...]

    @property
    def total_files(self) -> int:
        return len(self.assignments) + len(self.unowned)

    @property
    def coverage_percent(self) -> float:
        if not self.total_files:
            return 100.0
        return round(100 * len(self.assignments) / self.total_files, 2)


def parse_rules(content: str) -> tuple[OwnerRule, ...]:
    """Parse ``CODEOWNERS`` text into rules in file order, skipping comments."""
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


def winning_rule(rules: Iterable[OwnerRule], path: str) -> OwnerRule | None:
    """Return the last valid rule matching ``path``, or ``None``."""
    normalized = repo_path(path)
    for rule in reversed(tuple(rules)):
        if not rule.invalid_handles and rule.matches(normalized):
            return rule
    return None


def effective_owners(rules: Iterable[OwnerRule], path: str) -> tuple[str, ...]:
    """Return the owners of ``path``; ``()`` when it is unowned."""
    rule = winning_rule(rules, path)
    return rule.owners if rule else ()


def audit_ownership(content: str, files: Iterable[str]) -> OwnershipReport:
    """Audit ``CODEOWNERS`` text against a repository file list."""
    rules = parse_rules(content)
    paths = sorted(set(map(repo_path, files)))

    winners = {path: winning_rule(rules, path) for path in paths}
    assignments = []
    unowned = []
    counts: Counter[str] = Counter()
    for path, rule in winners.items():
        if rule and rule.owners:
            assignments.append((path, rule.owners))
            counts.update(set(rule.owners))
        else:
            unowned.append(path)

    dead_rules = []
    for rule in rules:
        if rule.invalid_handles:
            continue
        matched = [path for path in paths if rule.matches(path)]
        if not matched:
            dead_rules.append(DeadRule(rule, "unmatched"))
        elif all(winners[path] is not rule for path in matched):
            shadowed_by = tuple(sorted({winners[path].line for path in matched}))
            dead_rules.append(DeadRule(rule, "shadowed", shadowed_by))

    invalid = [
        InvalidHandle(rule.line, handle) for rule in rules for handle in rule.invalid_handles
    ]
    return OwnershipReport(
        assignments=tuple(assignments),
        unowned=tuple(unowned),
        dead_rules=tuple(dead_rules),
        invalid_handles=tuple(invalid),
        owner_counts=tuple(sorted(counts.items())),
    )


def _compile_pattern(pattern: str) -> re.Pattern[str]:
    body = pattern[1:] if pattern.startswith("\\#") else pattern
    dir_only = body.endswith("/")
    body = body.strip("/")
    if not body:
        return re.compile(r"(?!)")
    anchored = "/" in pattern.rstrip("/")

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

    if dir_only:
        out.append("/.*")
    elif not (body == "*" or body.endswith("/*")):
        out.append("(?:/.*)?")
    return re.compile("".join(out))
