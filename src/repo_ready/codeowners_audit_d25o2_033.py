"""Parse GitHub ``CODEOWNERS`` files and audit ownership coverage of a file list.

``parse_codeowners`` turns the file text into ordered :class:`OwnerRule`
entries, ``resolve_owners`` applies *last match wins* precedence to one
repository path, and ``audit_coverage`` resolves a whole file list, reporting
unowned paths, dead rules, invalid owner handles, per-owner file counts, and
the coverage percentage.

Pattern semantics follow the gitignore subset GitHub documents:

- ``#`` starts a comment, either on its own line or after the owners; a
  pattern that really starts with ``#`` is written ``\\#``;
- a pattern containing ``/`` (other than a trailing one) is anchored at the
  repository root, otherwise it matches at any depth;
- a trailing ``/`` matches a directory, i.e. every path beneath it, and a
  pattern whose last segment has no wildcard also owns paths beneath it;
- ``*`` and ``?`` never cross ``/``, so ``docs/*`` only matches direct
  children; ``**/``, ``/**/`` and a trailing ``/**`` span any directories.

As on GitHub, a line with an invalid owner handle is skipped when resolving,
and a pattern listed without owners makes matching paths unowned.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field

from .models import repo_path

_USER_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9])*$")
_TEAM_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9])*/[A-Za-z0-9][A-Za-z0-9_.-]*$")
_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+$")

SHADOWED = "shadowed"
UNMATCHED = "unmatched"


def is_valid_owner(owner: str) -> bool:
    """Return ``True`` for an ``@user``, ``@org/team``, or email handle."""
    return bool(_USER_RE.match(owner) or _TEAM_RE.match(owner) or _EMAIL_RE.match(owner))


def compile_pattern(pattern: str) -> re.Pattern[str]:
    """Translate a CODEOWNERS ``pattern`` into a full-match regular expression."""
    anchored = "/" in pattern.rstrip("/")
    directory = pattern.endswith("/")
    body = pattern.strip("/")
    parts: list[str] = []
    i = 0
    while i < len(body):
        at_segment_start = i == 0 or body[i - 1] == "/"
        if at_segment_start and body.startswith("**/", i):
            parts.append("(?:.*/)?")
            i += 3
        elif at_segment_start and body[i:] == "**":
            parts.append(".*")
            i += 2
        else:
            char = body[i]
            parts.append({"*": "[^/]*", "?": "[^/]"}.get(char, re.escape(char)))
            i += 1
    last_segment = body.rsplit("/", 1)[-1]
    if directory:
        suffix = "/.*"
    elif "*" in last_segment or "?" in last_segment:
        suffix = ""
    else:
        suffix = "(?:/.*)?"
    prefix = "" if anchored else "(?:.*/)?"
    return re.compile(prefix + "".join(parts) + suffix)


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
        return self._regex.fullmatch(repo_path(path)) is not None


@dataclass(frozen=True)
class DeadRule:
    """An active rule that is never the effective rule for any audited file.

    ``reason`` is ``"shadowed"`` when the rule matched files but later rules
    won all of them (their lines are in ``shadowed_by``), or ``"unmatched"``
    when it matched no file at all.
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
class CoverageReport:
    """Deterministic result of :func:`audit_coverage`; all tuples are sorted."""

    owners_by_path: tuple[tuple[str, tuple[str, ...]], ...]
    unowned: tuple[str, ...]
    dead_rules: tuple[DeadRule, ...]
    invalid_owners: tuple[InvalidOwner, ...]
    owner_file_counts: tuple[tuple[str, int], ...]
    coverage_percent: float


def parse_codeowners(text: str) -> tuple[OwnerRule, ...]:
    """Parse CODEOWNERS ``text`` into rules in file order, dropping comments."""
    rules = []
    for number, raw in enumerate(text.splitlines(), start=1):
        tokens = raw.split()
        if not tokens or tokens[0].startswith("#"):
            continue
        pattern = tokens[0]
        if pattern.startswith("\\#"):
            pattern = pattern[1:]
        owners = []
        for token in tokens[1:]:
            if token.startswith("#"):
                break
            owners.append(token)
        rules.append(OwnerRule(line=number, pattern=pattern, owners=tuple(owners)))
    return tuple(rules)


def _active(rules: Iterable[OwnerRule]) -> list[OwnerRule]:
    return [rule for rule in rules if not rule.invalid_owners]


def _effective_rule(rules: list[OwnerRule], path: str) -> OwnerRule | None:
    for rule in reversed(rules):
        if rule.matches(path):
            return rule
    return None


def resolve_owners(rules: Iterable[OwnerRule], path: str) -> tuple[str, ...]:
    """Return the owners of ``path``: those of the last matching valid rule."""
    rule = _effective_rule(_active(rules), path)
    return rule.owners if rule else ()


def audit_coverage(rules: Iterable[OwnerRule], files: Iterable[str]) -> CoverageReport:
    """Resolve every path in ``files`` against ``rules`` and summarise coverage.

    Paths are normalised, de-duplicated and sorted. ``coverage_percent`` is the
    share of paths with at least one owner, rounded to two decimals; an empty
    file list counts as fully covered.
    """
    rules = tuple(rules)
    active = _active(rules)
    paths = sorted({repo_path(path) for path in files})

    winning_line: dict[str, int] = {}
    owners_by_path = []
    for path in paths:
        rule = _effective_rule(active, path)
        if rule:
            winning_line[path] = rule.line
        owners_by_path.append((path, rule.owners if rule else ()))

    dead_rules = []
    for rule in active:
        # Any path this rule matches has some effective rule, so the lookup is safe.
        winning_lines = {winning_line[path] for path in paths if rule.matches(path)}
        if rule.line in winning_lines:
            continue
        reason = SHADOWED if winning_lines else UNMATCHED
        dead_rules.append(DeadRule(rule, reason, tuple(sorted(winning_lines))))

    invalid = tuple(
        InvalidOwner(rule.line, owner) for rule in rules for owner in rule.invalid_owners
    )
    unowned = tuple(path for path, owners in owners_by_path if not owners)
    counts = Counter(owner for _, owners in owners_by_path for owner in set(owners))
    coverage = 100.0 if not paths else round(100 * (len(paths) - len(unowned)) / len(paths), 2)
    return CoverageReport(
        owners_by_path=tuple(owners_by_path),
        unowned=unowned,
        dead_rules=tuple(dead_rules),
        invalid_owners=invalid,
        owner_file_counts=tuple(sorted(counts.items())),
        coverage_percent=coverage,
    )
