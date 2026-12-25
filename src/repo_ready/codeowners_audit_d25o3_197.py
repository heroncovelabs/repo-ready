"""Parse GitHub ``CODEOWNERS`` files and audit ownership coverage.

``parse_codeowners`` turns the file into ordered :class:`OwnerRule` entries,
``effective_owners`` applies *last match wins* to one path, and
``audit_coverage`` resolves a whole repository file list into a deterministic
:class:`CoverageReport`: per-file owners, unowned paths, dead rules, invalid
owner handles, per-owner file counts, and a coverage percentage.

Pattern semantics follow GitHub's gitignore-style subset:

- a pattern containing a ``/`` other than a trailing one (including a leading
  ``/``) is anchored at the repository root, otherwise it matches at any depth;
- a pattern naming a directory owns everything beneath it, and a trailing
  ``/`` restricts it to directories;
- a final ``/*`` segment matches direct children only (``docs/*``);
- ``*`` and ``?`` never cross ``/``, while ``**`` spans directories.

As on GitHub, a rule with any invalid owner handle is ignored when resolving,
and a rule with no owners leaves matching paths unowned.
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
        return tuple(owner for owner in self.owners if not is_valid_owner(owner))

    def matches(self, path: str) -> bool:
        return bool(self._regex.match(normalize_path(path)))


@dataclass(frozen=True)
class DeadRule:
    """A rule that owns no file in the audited list.

    ``reason`` is ``"shadowed"`` when the rule matches files but later rules
    (``shadowed_by`` line numbers) always win, or ``"no-match"`` when it
    matches no file at all.
    """

    rule: OwnerRule
    reason: str
    shadowed_by: tuple[int, ...] = ()


@dataclass(frozen=True)
class InvalidOwner:
    line: int
    handle: str


@dataclass(frozen=True)
class CoverageReport:
    """Result of :func:`audit_coverage`; every collection is sorted."""

    assignments: tuple[tuple[str, tuple[str, ...]], ...]
    unowned: tuple[str, ...]
    dead_rules: tuple[DeadRule, ...]
    invalid_owners: tuple[InvalidOwner, ...]
    owner_counts: tuple[tuple[str, int], ...]

    @property
    def total_files(self) -> int:
        return len(self.assignments)

    @property
    def owned_files(self) -> int:
        return self.total_files - len(self.unowned)

    @property
    def coverage_percent(self) -> float:
        """Share of files with an owner, rounded to two decimals; 100 when empty."""
        if not self.total_files:
            return 100.0
        return round(100 * self.owned_files / self.total_files, 2)


def normalize_path(path: str) -> str:
    """Return ``path`` as a repository-relative POSIX path."""
    path = path.replace("\\", "/")
    while path.startswith("./"):
        path = path[2:]
    return path.strip("/")


def compile_pattern(pattern: str) -> re.Pattern[str]:
    """Translate a ``CODEOWNERS`` pattern into a regex over repository paths."""
    body = pattern[1:] if pattern.startswith("\\#") else pattern
    dir_only = body.endswith("/")
    anchored = "/" in body.rstrip("/")
    body = body.strip("/")
    children_only = (body == "*" and anchored) or body.endswith("/*")

    out = ["^"] if anchored else ["^(?:.*/)?"]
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

    if children_only:
        out.append("$")
    elif dir_only:
        out.append("/.+$")
    else:
        out.append("(?:/.*)?$")
    return re.compile("".join(out))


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


def audit_coverage(content: str, files: Iterable[str]) -> CoverageReport:
    """Resolve owners for ``files`` and report coverage gaps and rule problems."""
    rules = parse_codeowners(content)
    paths = sorted({normalize_path(path) for path in files} - {""})

    winners = {path: winning_rule(rules, path) for path in paths}
    assignments = tuple((path, rule.owners if rule else ()) for path, rule in winners.items())
    unowned = tuple(path for path, owners in assignments if not owners)

    dead_rules = []
    for rule in rules:
        if rule.invalid_owners:
            continue
        matched = [path for path in paths if rule.matches(path)]
        if not matched:
            dead_rules.append(DeadRule(rule, "no-match"))
        elif all(winners[path] is not rule for path in matched):
            overriding = sorted({winners[path].line for path in matched})
            dead_rules.append(DeadRule(rule, "shadowed", tuple(overriding)))

    invalid = tuple(
        InvalidOwner(rule.line, handle) for rule in rules for handle in rule.invalid_owners
    )

    counts = Counter(owner for _, owners in assignments for owner in set(owners))
    owner_counts = tuple(sorted(counts.items(), key=lambda item: (-item[1], item[0])))

    return CoverageReport(assignments, unowned, tuple(dead_rules), invalid, owner_counts)
