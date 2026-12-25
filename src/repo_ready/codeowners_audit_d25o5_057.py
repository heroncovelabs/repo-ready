"""Parse GitHub ``CODEOWNERS`` files and audit ownership coverage.

``parse_codeowners`` turns the file text into ordered :class:`OwnerRule`
entries, ``resolve_owners`` applies *last match wins* precedence to one path,
and ``audit_coverage`` reports, for a list of repository files, the effective
owners, unowned files, dead rules, invalid owner handles, per-owner file
counts, and the coverage percentage.

Pattern semantics (the gitignore subset GitHub documents):

- blank lines and lines starting with ``#`` are ignored; `` #`` starts an
  inline comment and ``\\#`` is a literal ``#``;
- a pattern without a ``/`` (ignoring a trailing one) matches at any depth,
  otherwise it is anchored at the repository root;
- a trailing ``/`` matches everything beneath that directory;
- a pattern naming a directory also owns everything beneath it, except that a
  final ``*`` segment (``docs/*``) only matches direct children;
- ``*`` and ``?`` never cross ``/``; ``**`` spans any number of directories.

Invalid owner handles are reported and ignored when resolving; a matching rule
whose owners are all invalid or absent leaves the path unowned.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field

_USER_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9]){0,38}$")
_TEAM_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9]){0,38}/[A-Za-z0-9][A-Za-z0-9_.-]*$")
_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+$")
_INLINE_COMMENT_RE = re.compile(r"\s#.*$")


def is_valid_owner(owner: str) -> bool:
    """Return ``True`` for ``@user``, ``@org/team``, or an email address."""
    return bool(_USER_RE.match(owner) or _TEAM_RE.match(owner) or _EMAIL_RE.match(owner))


def normalize_path(path: str) -> str:
    """Return ``path`` as a repository-relative POSIX path."""
    path = path.replace("\\", "/")
    while path.startswith("./"):
        path = path[2:]
    return path.lstrip("/")


def pattern_to_regex(pattern: str) -> re.Pattern[str]:
    """Compile a CODEOWNERS ``pattern`` into a regex over repository paths."""
    directory_only = pattern.endswith("/")
    body = pattern.rstrip("/")
    anchored = "/" in body
    body = body.lstrip("/")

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
    elif body.endswith("/*"):
        suffix = ""
    else:
        suffix = "(?:/.*)?"
    return re.compile(f"^{prefix}{''.join(parts)}{suffix}$")


@dataclass(frozen=True)
class OwnerRule:
    """One ``pattern owner...`` line; ``line`` is its 1-based line number."""

    line: int
    pattern: str
    owners: tuple[str, ...]
    regex: re.Pattern[str] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "regex", pattern_to_regex(self.pattern))

    @property
    def valid_owners(self) -> tuple[str, ...]:
        """Return the owner handles that are well formed."""
        return tuple(owner for owner in self.owners if is_valid_owner(owner))

    @property
    def invalid_owners(self) -> tuple[str, ...]:
        """Return the owner handles that are not a user, team, or email."""
        return tuple(owner for owner in self.owners if not is_valid_owner(owner))

    def matches(self, path: str) -> bool:
        """Return ``True`` when this rule's pattern matches ``path``."""
        return bool(self.regex.match(normalize_path(path)))


def parse_codeowners(text: str) -> list[OwnerRule]:
    """Parse CODEOWNERS ``text`` into rules in file order."""
    rules: list[OwnerRule] = []
    for number, raw in enumerate(text.splitlines(), start=1):
        line = _INLINE_COMMENT_RE.sub("", raw).strip()
        if not line or line.startswith("#"):
            continue
        pattern, *owners = line.split()
        rules.append(OwnerRule(number, pattern.replace("\\#", "#"), tuple(owners)))
    return rules


def find_rule(rules: Iterable[OwnerRule], path: str) -> OwnerRule | None:
    """Return the last rule matching ``path``, or ``None``."""
    winner = None
    for rule in rules:
        if rule.matches(path):
            winner = rule
    return winner


def resolve_owners(rules: Iterable[OwnerRule], path: str) -> tuple[str, ...]:
    """Return the effective valid owners of ``path`` (empty when unowned)."""
    rule = find_rule(rules, path)
    return rule.valid_owners if rule else ()


@dataclass(frozen=True)
class DeadRule:
    """A rule that owns no file: ``reason`` is ``"shadowed"`` or ``"no-match"``.

    A shadowed rule matches files that later rules all take over.
    """

    rule: OwnerRule
    reason: str


@dataclass(frozen=True)
class InvalidOwner:
    """A malformed owner handle and the line it appears on."""

    line: int
    owner: str


@dataclass(frozen=True)
class CoverageReport:
    """Ownership audit of a file list against CODEOWNERS rules."""

    owners_by_file: dict[str, tuple[str, ...]]
    unowned: tuple[str, ...]
    dead_rules: tuple[DeadRule, ...]
    invalid_owners: tuple[InvalidOwner, ...]
    owner_file_counts: dict[str, int]
    coverage_percent: float

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serialisable, deterministically ordered summary."""
        return {
            "coverage_percent": self.coverage_percent,
            "owner_file_counts": dict(self.owner_file_counts),
            "unowned": list(self.unowned),
            "dead_rules": [
                {"line": dead.rule.line, "pattern": dead.rule.pattern, "reason": dead.reason}
                for dead in self.dead_rules
            ],
            "invalid_owners": [
                {"line": invalid.line, "owner": invalid.owner} for invalid in self.invalid_owners
            ],
        }


def audit_coverage(rules: Iterable[OwnerRule], files: Iterable[str]) -> CoverageReport:
    """Resolve owners for every file and summarise coverage and rule health."""
    rules = list(rules)
    paths = sorted({normalize_path(path) for path in files})

    owners_by_file: dict[str, tuple[str, ...]] = {}
    matched: set[int] = set()
    winning: set[int] = set()
    for path in paths:
        winner = None
        for index, rule in enumerate(rules):
            if rule.matches(path):
                matched.add(index)
                winner = index
        if winner is not None:
            winning.add(winner)
        owners_by_file[path] = rules[winner].valid_owners if winner is not None else ()

    dead_rules = tuple(
        DeadRule(rule, "shadowed" if index in matched else "no-match")
        for index, rule in enumerate(rules)
        if index not in winning
    )
    invalid_owners = tuple(
        InvalidOwner(rule.line, owner) for rule in rules for owner in rule.invalid_owners
    )

    counts: dict[str, int] = {}
    for owners in owners_by_file.values():
        for owner in owners:
            counts[owner] = counts.get(owner, 0) + 1
    owner_file_counts = {owner: counts[owner] for owner in sorted(counts)}

    unowned = tuple(path for path, owners in owners_by_file.items() if not owners)
    owned = len(paths) - len(unowned)
    coverage = round(100.0 * owned / len(paths), 2) if paths else 100.0

    return CoverageReport(
        owners_by_file=owners_by_file,
        unowned=unowned,
        dead_rules=dead_rules,
        invalid_owners=invalid_owners,
        owner_file_counts=owner_file_counts,
        coverage_percent=coverage,
    )
