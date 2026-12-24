"""Parse GitHub ``CODEOWNERS`` files and audit ownership coverage of a file list.

``parse_codeowners`` turns the file into ordered :class:`Rule` entries,
``effective_rule`` applies GitHub's *last match wins* precedence to a single
path, and ``audit`` resolves every path of a repository file list, reporting
unowned paths, dead rules, invalid owner handles, per-owner file counts, and
the coverage percentage.

Pattern semantics follow the subset GitHub documents:

- ``#`` starts a comment (``\\#`` at the start of a pattern is a literal ``#``);
- a pattern containing a ``/`` other than a trailing one is anchored at the
  repository root, otherwise it matches at any depth;
- a trailing ``/`` matches directories only, i.e. everything beneath them;
- a pattern naming a directory also owns everything beneath it, except that an
  anchored pattern ending in ``/*`` (``docs/*``) only matches direct children;
- ``*`` and ``?`` never cross ``/``; ``**`` segments span any number of
  directories.

As on GitHub, a line with an invalid owner handle is skipped when resolving,
and a pattern with no owners leaves matching paths unowned.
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


def is_valid_owner(owner: str) -> bool:
    """Return ``True`` for an ``@user``, ``@org/team``, or email owner handle."""
    return bool(_USER_RE.match(owner) or _TEAM_RE.match(owner) or _EMAIL_RE.match(owner))


def _normalize_path(path: str) -> str:
    path = path.strip().replace("\\", "/")
    while path.startswith("./"):
        path = path[2:]
    return path.lstrip("/")


def _translate(pattern: str) -> re.Pattern[str]:
    directory_only = pattern.endswith("/")
    body = pattern.rstrip("/")
    anchored = "/" in body
    body = body.lstrip("/")

    parts: list[str] = []
    index = 0
    while index < len(body):
        if body.startswith("**/", index):
            parts.append("(?:.*/)?")
            index += 3
        elif body.startswith("**", index):
            parts.append(".*")
            index += 2
        elif body[index] == "*":
            parts.append("[^/]*")
            index += 1
        elif body[index] == "?":
            parts.append("[^/]")
            index += 1
        else:
            parts.append(re.escape(body[index]))
            index += 1

    prefix = "" if anchored else "(?:.*/)?"
    if directory_only:
        suffix = "/.*"
    elif anchored and body.endswith("/*") and not body.endswith("/**"):
        suffix = ""
    else:
        suffix = "(?:/.*)?"
    return re.compile(f"^{prefix}{''.join(parts)}{suffix}$", re.DOTALL)


@dataclass(frozen=True)
class Rule:
    """One ``pattern owner...`` line; ``line`` is its 1-based line number."""

    line: int
    pattern: str
    owners: tuple[str, ...]

    @cached_property
    def _regex(self) -> re.Pattern[str]:
        return _translate(self.pattern)

    @property
    def invalid_owners(self) -> tuple[str, ...]:
        """Return the owner tokens that are not a valid handle."""
        return tuple(owner for owner in self.owners if not is_valid_owner(owner))

    def matches(self, path: str) -> bool:
        """Return ``True`` when the pattern matches repository ``path``."""
        return bool(self._regex.match(_normalize_path(path)))


@dataclass(frozen=True)
class InvalidOwner:
    """An owner handle on ``line`` that GitHub would reject."""

    line: int
    owner: str


@dataclass(frozen=True)
class DeadRule:
    """A rule that owns no file.

    ``reason`` is ``"unmatched"`` when the pattern matches no file, or
    ``"shadowed"`` when every file it matches is claimed by later rules, whose
    line numbers are listed in ``shadowed_by``.
    """

    rule: Rule
    reason: str
    shadowed_by: tuple[int, ...] = ()


@dataclass(frozen=True)
class AuditReport:
    """Result of :func:`audit`; all collections are deterministically ordered."""

    owners_by_path: dict[str, tuple[str, ...]]
    unowned: tuple[str, ...]
    dead_rules: tuple[DeadRule, ...]
    invalid_owners: tuple[InvalidOwner, ...]
    owner_file_counts: tuple[tuple[str, int], ...]
    coverage_percent: float


def parse_codeowners(text: str) -> tuple[Rule, ...]:
    """Parse ``CODEOWNERS`` text into rules in file order, skipping comments."""
    rules: list[Rule] = []
    for number, raw in enumerate(text.splitlines(), start=1):
        tokens = raw.split()
        if not tokens or tokens[0].startswith("#"):
            continue
        pattern = tokens[0]
        if pattern.startswith("\\#"):
            pattern = pattern[1:]
        owners: list[str] = []
        for token in tokens[1:]:
            if token.startswith("#"):
                break
            owners.append(token)
        rules.append(Rule(line=number, pattern=pattern, owners=tuple(owners)))
    return tuple(rules)


def effective_rule(rules: Iterable[Rule], path: str) -> Rule | None:
    """Return the last valid rule matching ``path``, or ``None``.

    Rules with an invalid owner handle are ignored, as GitHub skips them.
    """
    winner: Rule | None = None
    for rule in rules:
        if not rule.invalid_owners and rule.matches(path):
            winner = rule
    return winner


def audit(rules: Iterable[Rule], paths: Iterable[str]) -> AuditReport:
    """Resolve owners for ``paths`` and summarise coverage and rule health."""
    rules = tuple(rules)
    files = sorted({_normalize_path(path) for path in paths if _normalize_path(path)})

    winners = {path: effective_rule(rules, path) for path in files}
    owners_by_path = {
        path: rule.owners if rule is not None else () for path, rule in winners.items()
    }
    unowned = tuple(path for path, owners in owners_by_path.items() if not owners)

    owner_counts = Counter(owner for owners in owners_by_path.values() for owner in owners)
    owner_file_counts = tuple(sorted(owner_counts.items(), key=lambda item: (-item[1], item[0])))

    invalid_owners = tuple(
        InvalidOwner(line=rule.line, owner=owner) for rule in rules for owner in rule.invalid_owners
    )

    dead_rules: list[DeadRule] = []
    winning_lines = {rule.line for rule in winners.values() if rule is not None}
    for rule in rules:
        if rule.invalid_owners or rule.line in winning_lines:
            continue
        matched = [path for path in files if rule.matches(path)]
        if not matched:
            dead_rules.append(DeadRule(rule=rule, reason="unmatched"))
        else:
            shadowed_by = sorted({winners[path].line for path in matched})
            dead_rules.append(DeadRule(rule=rule, reason="shadowed", shadowed_by=tuple(shadowed_by)))

    owned = len(files) - len(unowned)
    coverage = round(100.0 * owned / len(files), 2) if files else 100.0
    return AuditReport(
        owners_by_path=owners_by_path,
        unowned=unowned,
        dead_rules=tuple(dead_rules),
        invalid_owners=invalid_owners,
        owner_file_counts=owner_file_counts,
        coverage_percent=coverage,
    )
