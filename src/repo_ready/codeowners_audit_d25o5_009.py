"""Parse GitHub ``CODEOWNERS`` files and audit ownership coverage.

``parse_codeowners`` turns the file text into ordered :class:`OwnerRule`
entries, ``resolve_owners`` applies *last match wins* precedence to a single
path, and ``audit_ownership`` resolves a whole file list, reporting unowned
paths, dead (shadowed or unmatched) rules, invalid owner handles, per-owner
file counts, and the coverage percentage.

Pattern semantics follow the subset of gitignore syntax GitHub supports:

- a leading ``/`` or a ``/`` inside the pattern anchors it at the repository
  root; otherwise it matches at any depth;
- a trailing ``/`` matches the directory's contents only;
- a pattern naming a directory also owns everything beneath it, except that a
  final ``*`` segment (``docs/*``) only matches direct children;
- ``*`` and ``?`` never cross ``/``; ``**`` spans any number of directories.

A rule without owners explicitly leaves matching paths unowned. Invalid owner
handles are reported and ignored when computing effective owners.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from functools import lru_cache

_USER_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9]){0,38}$")
_TEAM_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9])*/[A-Za-z0-9][A-Za-z0-9_.-]*$")
_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+$")
_INLINE_COMMENT_RE = re.compile(r"\s#.*$")


def is_valid_owner(handle: str) -> bool:
    """Return ``True`` for ``@user``, ``@org/team``, or an email address."""
    return bool(_USER_RE.match(handle) or _TEAM_RE.match(handle) or _EMAIL_RE.match(handle))


@lru_cache(maxsize=None)
def _translate(pattern: str) -> re.Pattern[str]:
    """Compile a CODEOWNERS pattern into a regex over repository paths."""
    directory_only = pattern.endswith("/")
    body = pattern.strip("/")
    anchored = pattern.startswith("/") or "/" in body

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
    elif body.rsplit("/", 1)[-1] == "*":
        suffix = ""
    else:
        suffix = "(?:/.*)?"
    return re.compile(prefix + "".join(parts) + suffix)


@dataclass(frozen=True)
class OwnerRule:
    """One ``pattern owner...`` line; ``line`` is its 1-based line number."""

    line: int
    pattern: str
    owners: tuple[str, ...]

    @property
    def valid_owners(self) -> tuple[str, ...]:
        """Return the owner handles that are well-formed."""
        return tuple(owner for owner in self.owners if is_valid_owner(owner))

    @property
    def invalid_owners(self) -> tuple[str, ...]:
        """Return the owner handles that are not a user, team, or email."""
        return tuple(owner for owner in self.owners if not is_valid_owner(owner))

    def matches(self, path: str) -> bool:
        """Return ``True`` when the rule's pattern matches repository ``path``."""
        return _translate(self.pattern).fullmatch(normalize_path(path)) is not None


@dataclass(frozen=True)
class DeadRule:
    """A rule that owns no file; ``reason`` is ``"shadowed"`` or ``"no-match"``."""

    rule: OwnerRule
    reason: str


@dataclass(frozen=True)
class InvalidOwner:
    """A malformed owner handle and the line it appears on."""

    line: int
    handle: str


@dataclass(frozen=True)
class OwnershipReport:
    """Result of :func:`audit_ownership`; all collections are sorted."""

    owners_by_path: dict[str, tuple[str, ...]]
    unowned: tuple[str, ...]
    dead_rules: tuple[DeadRule, ...]
    invalid_owners: tuple[InvalidOwner, ...]
    owner_file_counts: dict[str, int]
    coverage_percent: float


def normalize_path(path: str) -> str:
    """Return ``path`` as a ``/``-separated path relative to the repo root."""
    normalized = path.replace("\\", "/")
    while normalized.startswith("./"):
        normalized = normalized[2:]
    return normalized.lstrip("/")


def parse_codeowners(text: str) -> list[OwnerRule]:
    """Parse CODEOWNERS ``text`` into rules in file order.

    Blank lines and ``#`` comments (full-line or after whitespace) are skipped;
    a pattern starting with ``\\#`` matches a literal ``#``.
    """
    rules: list[OwnerRule] = []
    for number, raw in enumerate(text.splitlines(), start=1):
        line = _INLINE_COMMENT_RE.sub("", raw).strip()
        if not line or line.startswith("#"):
            continue
        pattern, *owners = line.split()
        if pattern.startswith("\\#"):
            pattern = pattern[1:]
        rules.append(OwnerRule(line=number, pattern=pattern, owners=tuple(owners)))
    return rules


def _last_match(rules: list[OwnerRule], path: str) -> int | None:
    """Return the index of the last rule matching ``path``, if any."""
    for index in range(len(rules) - 1, -1, -1):
        if rules[index].matches(path):
            return index
    return None


def resolve_owners(rules: list[OwnerRule], path: str) -> tuple[str, ...]:
    """Return the effective valid owners of ``path``; empty when unowned."""
    index = _last_match(rules, path)
    return () if index is None else rules[index].valid_owners


def audit_ownership(rules: list[OwnerRule], paths: Iterable[str]) -> OwnershipReport:
    """Resolve owners for every path and summarise ownership coverage."""
    files = sorted({normalize_path(path) for path in paths})
    owners_by_path: dict[str, tuple[str, ...]] = {}
    winning: set[int] = set()
    counts: dict[str, int] = {}

    for path in files:
        index = _last_match(rules, path)
        owners = () if index is None else rules[index].valid_owners
        if index is not None:
            winning.add(index)
        owners_by_path[path] = owners
        for owner in owners:
            counts[owner] = counts.get(owner, 0) + 1

    dead_rules = tuple(
        DeadRule(rule, "shadowed" if any(rule.matches(path) for path in files) else "no-match")
        for index, rule in enumerate(rules)
        if index not in winning
    )
    invalid = tuple(
        InvalidOwner(rule.line, handle) for rule in rules for handle in rule.invalid_owners
    )
    unowned = tuple(path for path in files if not owners_by_path[path])
    coverage = 100.0 if not files else round(100 * (len(files) - len(unowned)) / len(files), 2)

    return OwnershipReport(
        owners_by_path=owners_by_path,
        unowned=unowned,
        dead_rules=dead_rules,
        invalid_owners=invalid,
        owner_file_counts=dict(sorted(counts.items())),
        coverage_percent=coverage,
    )
