"""Parse GitHub ``CODEOWNERS`` files and audit ownership coverage.

``parse_codeowners`` turns the file into ordered :class:`OwnerRule` entries,
``effective_owners`` resolves one path with GitHub's *last match wins*
precedence, and ``audit_codeowners`` checks a repository file list for unowned
paths, dead rules, and invalid owner handles, and reports per-owner file
counts and a coverage percentage.

Supported pattern syntax (the gitignore subset GitHub honours):

- ``#`` starts a comment, either on its own line or after the owners; ``\\#``
  escapes a pattern that begins with ``#``;
- a pattern containing a ``/`` other than a trailing one is anchored at the
  repository root, otherwise it matches at any depth;
- a pattern naming a directory owns everything beneath it, and a trailing
  ``/`` restricts the pattern to directories;
- ``*`` and ``?`` never cross ``/``, ``**`` spans directories, and a final
  ``/*`` segment matches direct children only.

As on GitHub, a rule containing an invalid owner handle is ignored when
resolving owners, and a rule with no owners leaves matching paths unowned.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass

from .models import repo_path

_USER_RE = re.compile(r"@[A-Za-z0-9](?:-?[A-Za-z0-9]){0,38}")
_TEAM_RE = re.compile(r"@[A-Za-z0-9](?:-?[A-Za-z0-9]){0,38}/[A-Za-z0-9][A-Za-z0-9_.-]*")
_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+")


def is_valid_owner(handle: str) -> bool:
    """Return ``True`` for ``@user``, ``@org/team``, or an email address."""
    return any(regex.fullmatch(handle) for regex in (_USER_RE, _TEAM_RE, _EMAIL_RE))


@dataclass(frozen=True)
class OwnerRule:
    """One ``pattern owner...`` line; ``line`` is its 1-based line number."""

    line: int
    pattern: str
    owners: tuple[str, ...]

    @property
    def invalid_owners(self) -> tuple[str, ...]:
        return tuple(owner for owner in self.owners if not is_valid_owner(owner))

    def matches(self, path: str) -> bool:
        """Return ``True`` when the pattern matches repository ``path``."""
        regex = _compile(self.pattern)
        return regex is not None and regex.fullmatch(path) is not None


@dataclass(frozen=True)
class DeadRule:
    """A rule that never decides ownership of any audited file.

    ``reason`` is ``"unmatched"`` when no file matches the pattern, or
    ``"shadowed"`` when every matching file is claimed by the later rules on
    lines ``shadowed_by``.
    """

    line: int
    pattern: str
    reason: str
    shadowed_by: tuple[int, ...] = ()


@dataclass(frozen=True)
class InvalidOwner:
    line: int
    handle: str


@dataclass(frozen=True)
class CodeownersReport:
    """Result of :func:`audit_codeowners`.

    ``assignments`` maps every audited file (sorted) to its effective owners.
    ``owner_file_counts`` maps each owner, sorted by handle, to the number of
    files they own.  ``coverage_percent`` is the share of owned files rounded
    to two decimals, and ``100.0`` when there are no files.
    """

    assignments: dict[str, tuple[str, ...]]
    unowned: tuple[str, ...]
    dead_rules: tuple[DeadRule, ...]
    invalid_owners: tuple[InvalidOwner, ...]
    owner_file_counts: dict[str, int]
    coverage_percent: float


def parse_codeowners(content: str) -> tuple[OwnerRule, ...]:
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


def effective_owners(rules: Iterable[OwnerRule], path: str) -> tuple[str, ...]:
    """Return the owners of ``path`` from the last matching valid rule."""
    rule = _winning_rule(tuple(rules), repo_path(path))
    return rule.owners if rule else ()


def audit_codeowners(content: str, files: Iterable[str]) -> CodeownersReport:
    """Audit ``CODEOWNERS`` text against a list of repository files."""
    rules = parse_codeowners(content)
    paths = sorted(set(map(repo_path, files)))

    winners = {path: _winning_rule(rules, path) for path in paths}
    assignments = {path: rule.owners if rule else () for path, rule in winners.items()}
    unowned = tuple(path for path, owners in assignments.items() if not owners)

    dead_rules = []
    for rule in rules:
        if rule.invalid_owners:
            continue
        matched = [path for path in paths if rule.matches(path)]
        if not matched:
            dead_rules.append(DeadRule(rule.line, rule.pattern, "unmatched"))
        elif all(winners[path] is not rule for path in matched):
            shadowed_by = tuple(sorted({winners[path].line for path in matched}))
            dead_rules.append(DeadRule(rule.line, rule.pattern, "shadowed", shadowed_by))

    invalid_owners = tuple(
        InvalidOwner(rule.line, handle) for rule in rules for handle in rule.invalid_owners
    )

    counts = Counter(owner for owners in assignments.values() for owner in owners)
    owned = len(paths) - len(unowned)
    coverage = round(100 * owned / len(paths), 2) if paths else 100.0

    return CodeownersReport(
        assignments=assignments,
        unowned=unowned,
        dead_rules=tuple(dead_rules),
        invalid_owners=invalid_owners,
        owner_file_counts=dict(sorted(counts.items())),
        coverage_percent=coverage,
    )


def _winning_rule(rules: tuple[OwnerRule, ...], path: str) -> OwnerRule | None:
    for rule in reversed(rules):
        if not rule.invalid_owners and rule.matches(path):
            return rule
    return None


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
        out.append("/.+")
    elif body != "*" and not body.endswith("/*"):
        out.append("(?:/.*)?")
    return re.compile("".join(out))
