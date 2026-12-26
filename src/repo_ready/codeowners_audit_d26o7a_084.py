"""Parse GitHub ``CODEOWNERS`` files and audit ownership coverage.

``parse_codeowners`` turns the file text into ordered :class:`CodeownersRule`
entries, ``resolve_rule`` applies GitHub's *last match wins* precedence to a
single path, and ``audit_coverage`` resolves a whole repository file list into
a deterministic :class:`CoverageReport`.

Supported pattern syntax (the gitignore subset GitHub documents):

- blank lines and ``#`` comments (full-line or trailing) are ignored; ``\\#``
  starts a literal ``#`` pattern;
- a leading ``/`` or any inner ``/`` anchors the pattern at the repository
  root, otherwise it matches at any depth;
- a trailing ``/`` matches a directory and everything beneath it;
- a pattern naming a directory also owns everything beneath it, except that a
  final ``/*`` only matches direct children;
- ``*`` and ``?`` never cross ``/``; ``**`` spans any number of directories.

A rule with no owners makes matching paths unowned. Invalid owner handles are
reported and ignored, so a rule whose handles are all invalid owns nothing.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from functools import cached_property

_USER_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9]){0,38}$")
_TEAM_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9])*/[A-Za-z0-9][A-Za-z0-9_.-]*$")
_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+$")


def is_valid_owner(owner: str) -> bool:
    """Return ``True`` for an ``@user``, ``@org/team``, or email handle."""
    return bool(_USER_RE.match(owner) or _TEAM_RE.match(owner) or _EMAIL_RE.match(owner))


def normalize_path(path: str) -> str:
    """Return ``path`` as a repository-relative POSIX path."""
    path = path.replace("\\", "/")
    while path.startswith("./"):
        path = path[2:]
    return path.strip("/")


def pattern_to_regex(pattern: str) -> re.Pattern[str]:
    """Compile a CODEOWNERS ``pattern`` into a full-path regular expression."""
    body = pattern
    anchored = body.startswith("/")
    body = body.lstrip("/")
    directory_only = body.endswith("/")
    body = body.rstrip("/")
    anchored = anchored or "/" in body

    parts: list[str] = []
    i = 0
    while i < len(body):
        if body.startswith("**/", i):
            parts.append("(?:.*/)?")
            i += 3
        elif body.startswith("**", i):
            parts.append(".*")
            i += 2
        elif body[i] == "*":
            parts.append("[^/]*")
            i += 1
        elif body[i] == "?":
            parts.append("[^/]")
            i += 1
        else:
            parts.append(re.escape(body[i]))
            i += 1

    prefix = "" if anchored else "(?:.*/)?"
    if directory_only:
        suffix = "/.*"
    elif body.endswith("/*") or body == "*":
        suffix = ""
    else:
        suffix = "(?:/.*)?"
    return re.compile(prefix + "".join(parts) + suffix + r"\Z")


@dataclass(frozen=True)
class CodeownersRule:
    """One ``pattern owner...`` line; ``line`` is its 1-based line number."""

    line: int
    pattern: str
    owners: tuple[str, ...]

    @cached_property
    def _regex(self) -> re.Pattern[str]:
        return pattern_to_regex(self.pattern)

    @property
    def valid_owners(self) -> tuple[str, ...]:
        """Return the owner handles that GitHub would honour."""
        return tuple(owner for owner in self.owners if is_valid_owner(owner))

    @property
    def invalid_owners(self) -> tuple[str, ...]:
        """Return the owner handles that are not a user, team, or email."""
        return tuple(owner for owner in self.owners if not is_valid_owner(owner))

    def matches(self, path: str) -> bool:
        """Return ``True`` when the pattern matches repository ``path``."""
        return self._regex.match(normalize_path(path)) is not None


def parse_codeowners(text: str) -> list[CodeownersRule]:
    """Parse CODEOWNERS ``text`` into rules in file order."""
    rules: list[CodeownersRule] = []
    for number, raw in enumerate(text.splitlines(), start=1):
        tokens: list[str] = []
        for token in raw.split():
            if token.startswith("#"):
                break
            tokens.append(token)
        if not tokens:
            continue
        pattern = tokens[0].replace("\\#", "#")
        rules.append(CodeownersRule(line=number, pattern=pattern, owners=tuple(tokens[1:])))
    return rules


def resolve_rule(rules: Iterable[CodeownersRule], path: str) -> CodeownersRule | None:
    """Return the last rule matching ``path`` (GitHub precedence), if any."""
    winner = None
    for rule in rules:
        if rule.matches(path):
            winner = rule
    return winner


def resolve_owners(rules: Iterable[CodeownersRule], path: str) -> tuple[str, ...]:
    """Return the effective valid owners of ``path``; empty when unowned."""
    rule = resolve_rule(rules, path)
    return rule.valid_owners if rule else ()


@dataclass(frozen=True)
class DeadRule:
    """A rule that is never the effective rule for any audited file.

    ``reason`` is ``"shadowed"`` when every file it matches is claimed by a
    later rule (listed in ``shadowed_by``), or ``"unmatched"`` when it matches
    no file at all.
    """

    rule: CodeownersRule
    reason: str
    shadowed_by: tuple[int, ...] = ()


@dataclass(frozen=True)
class InvalidOwner:
    """An owner handle on ``line`` that is not a user, team, or email."""

    line: int
    owner: str


@dataclass(frozen=True)
class CoverageReport:
    """Deterministic result of :func:`audit_coverage`.

    ``effective_owners`` maps every file (sorted) to its owners, ``unowned``
    lists files with none, and ``owner_file_counts`` is sorted by owner.
    ``coverage_percent`` is rounded to two decimals and is ``100.0`` for an
    empty file list.
    """

    effective_owners: dict[str, tuple[str, ...]]
    unowned: tuple[str, ...]
    dead_rules: tuple[DeadRule, ...]
    invalid_owners: tuple[InvalidOwner, ...]
    owner_file_counts: dict[str, int]
    total_files: int
    owned_files: int
    coverage_percent: float


def audit_coverage(codeowners: str | Iterable[CodeownersRule], files: Iterable[str]) -> CoverageReport:
    """Resolve owners for ``files`` and report gaps in the CODEOWNERS rules."""
    rules = parse_codeowners(codeowners) if isinstance(codeowners, str) else list(codeowners)
    paths = sorted({normalize_path(path) for path in files} - {""})

    effective: dict[str, tuple[str, ...]] = {}
    winners: set[int] = set()
    shadowers: dict[int, set[int]] = {}
    for path in paths:
        matched = [rule for rule in rules if rule.matches(path)]
        if not matched:
            effective[path] = ()
            continue
        winner = matched[-1]
        winners.add(winner.line)
        effective[path] = winner.valid_owners
        for rule in matched[:-1]:
            shadowers.setdefault(rule.line, set()).add(winner.line)

    dead_rules = tuple(
        DeadRule(rule, "shadowed", tuple(sorted(shadowers[rule.line])))
        if rule.line in shadowers
        else DeadRule(rule, "unmatched")
        for rule in rules
        if rule.line not in winners
    )
    invalid = tuple(InvalidOwner(rule.line, owner) for rule in rules for owner in rule.invalid_owners)

    counts = Counter(owner for owners in effective.values() for owner in owners)
    unowned = tuple(path for path, owners in effective.items() if not owners)
    owned = len(paths) - len(unowned)
    coverage = round(100.0 * owned / len(paths), 2) if paths else 100.0
    return CoverageReport(
        effective_owners=effective,
        unowned=unowned,
        dead_rules=dead_rules,
        invalid_owners=invalid,
        owner_file_counts=dict(sorted(counts.items())),
        total_files=len(paths),
        owned_files=owned,
        coverage_percent=coverage,
    )
