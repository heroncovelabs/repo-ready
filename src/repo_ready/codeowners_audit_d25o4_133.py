"""Parse GitHub ``CODEOWNERS`` files and audit ownership coverage of a file list.

``parse_codeowners`` turns the file text into ordered :class:`OwnerRule`
entries; ``effective_rule`` applies GitHub's *last match wins* precedence to a
single path; ``audit_ownership`` resolves every file in a repository listing
and reports unowned paths, dead (shadowed or unmatched) rules, invalid owner
handles, per-owner file counts, and the coverage percentage.

Pattern semantics follow the gitignore subset GitHub supports:

- a leading ``/`` or a ``/`` inside the pattern anchors it at the repository
  root; otherwise it matches at any depth;
- a trailing ``/`` matches a directory and everything beneath it;
- a pattern naming a directory also owns everything beneath it, except that a
  final ``*`` segment (``docs/*``) matches direct children only;
- ``*`` and ``?`` never cross ``/``; ``**`` spans any number of directories.

As on GitHub, a rule with an invalid owner handle is ignored when resolving,
and a rule with no owners makes matching paths unowned.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass

_USER_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9]){0,38}$")
_TEAM_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9])*/[A-Za-z0-9][A-Za-z0-9_.-]*$")
_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+$")
_COMMENT_RE = re.compile(r"(?:^|(?<=\s))(?<!\\)#.*$")


def is_valid_owner(handle: str) -> bool:
    """Return ``True`` for ``@user``, ``@org/team``, or an email address."""
    return bool(_USER_RE.match(handle) or _TEAM_RE.match(handle) or _EMAIL_RE.match(handle))


def normalize_path(path: str) -> str:
    """Return ``path`` as a repository-relative POSIX path."""
    path = path.replace("\\", "/")
    while path.startswith("./"):
        path = path[2:]
    return path.strip("/")


def pattern_to_regex(pattern: str) -> re.Pattern[str]:
    """Compile a CODEOWNERS ``pattern`` into a regex matching whole paths."""
    anchored = pattern.startswith("/")
    body = pattern.strip("/")
    dir_only = pattern.endswith("/") and body != ""
    if "/" in body:
        anchored = True

    parts: list[str] = []
    i = 0
    while i < len(body):
        char = body[i]
        if body.startswith("**/", i) and (i == 0 or body[i - 1] == "/"):
            parts.append("(?:.*/)?")
            i += 3
        elif body.startswith("**", i):
            parts.append(".*")
            i += 2
        elif char == "*":
            parts.append("[^/]*")
            i += 1
        elif char == "?":
            parts.append("[^/]")
            i += 1
        elif char == "\\" and i + 1 < len(body):
            parts.append(re.escape(body[i + 1]))
            i += 2
        else:
            parts.append(re.escape(char))
            i += 1

    prefix = "" if anchored else "(?:.*/)?"
    last_segment = body.rsplit("/", 1)[-1]
    if dir_only:
        suffix = "/.*"
    elif last_segment == "*" and "/" in body:
        suffix = ""
    else:
        suffix = "(?:/.*)?"
    return re.compile(f"^{prefix}{''.join(parts)}{suffix}$", re.DOTALL)


@dataclass(frozen=True)
class OwnerRule:
    """One ``pattern owner...`` line; ``line`` is its 1-based line number."""

    line: int
    pattern: str
    owners: tuple[str, ...]

    @property
    def invalid_owners(self) -> tuple[str, ...]:
        """Return the owner handles that are not a user, team, or email."""
        return tuple(owner for owner in self.owners if not is_valid_owner(owner))

    @property
    def is_valid(self) -> bool:
        """Return ``True`` when every owner handle is well formed."""
        return not self.invalid_owners

    def matches(self, path: str) -> bool:
        """Return ``True`` when the pattern matches repository ``path``."""
        return bool(pattern_to_regex(self.pattern).match(normalize_path(path)))


def parse_codeowners(text: str) -> tuple[OwnerRule, ...]:
    """Parse CODEOWNERS ``text`` into rules in file order.

    Blank lines and ``#`` comments (whole-line or trailing) are skipped; an
    escaped ``\\#`` is kept as part of the pattern.
    """
    rules: list[OwnerRule] = []
    for number, raw in enumerate(text.splitlines(), start=1):
        tokens = _COMMENT_RE.sub("", raw).split()
        if tokens:
            rules.append(OwnerRule(number, tokens[0], tuple(tokens[1:])))
    return tuple(rules)


def effective_rule(rules: Iterable[OwnerRule], path: str) -> OwnerRule | None:
    """Return the last valid rule matching ``path``, or ``None``."""
    winner = None
    for rule in rules:
        if rule.is_valid and rule.matches(path):
            winner = rule
    return winner


def resolve_owners(rules: Iterable[OwnerRule], path: str) -> tuple[str, ...]:
    """Return the effective owners of ``path`` (empty when unowned)."""
    rule = effective_rule(rules, path)
    return rule.owners if rule else ()


@dataclass(frozen=True)
class DeadRule:
    """A rule that is the effective rule for no file.

    ``reason`` is ``"unmatched"`` when the pattern matches no file, or
    ``"shadowed"`` when every matching file is claimed by a later rule;
    ``shadowed_by`` lists those later rules' line numbers.
    """

    rule: OwnerRule
    reason: str
    shadowed_by: tuple[int, ...] = ()


@dataclass(frozen=True)
class InvalidOwner:
    """An owner handle that is not a user, team, or email address."""

    line: int
    owner: str


@dataclass(frozen=True)
class OwnershipAudit:
    """Result of :func:`audit_ownership`; all collections are sorted."""

    owners_by_file: dict[str, tuple[str, ...]]
    unowned: tuple[str, ...]
    dead_rules: tuple[DeadRule, ...]
    invalid_owners: tuple[InvalidOwner, ...]
    owner_counts: dict[str, int]
    coverage_percent: float


def audit_ownership(rules: Iterable[OwnerRule], files: Iterable[str]) -> OwnershipAudit:
    """Resolve owners for ``files`` and report coverage gaps and rule problems.

    Files are normalized and de-duplicated. ``owner_counts`` maps each owner to
    the number of files it effectively owns, ordered by owner name.
    ``coverage_percent`` is the owned share of files rounded to two decimals,
    and ``100.0`` for an empty file list.
    """
    rules = tuple(rules)
    paths = sorted({normalize_path(path) for path in files} - {""})

    owners_by_file: dict[str, tuple[str, ...]] = {}
    winners: dict[str, OwnerRule | None] = {}
    for path in paths:
        winners[path] = effective_rule(rules, path)
        owners_by_file[path] = winners[path].owners if winners[path] else ()

    unowned = tuple(path for path in paths if not owners_by_file[path])
    winning_lines = {rule.line for rule in winners.values() if rule}

    dead: list[DeadRule] = []
    for rule in rules:
        if not rule.is_valid or rule.line in winning_lines:
            continue
        matched = [path for path in paths if rule.matches(path)]
        if matched:
            shadowers = {winners[path].line for path in matched if winners[path]}
            dead.append(DeadRule(rule, "shadowed", tuple(sorted(shadowers))))
        else:
            dead.append(DeadRule(rule, "unmatched"))

    invalid = tuple(
        InvalidOwner(rule.line, owner) for rule in rules for owner in rule.invalid_owners
    )

    counts = Counter(owner for owners in owners_by_file.values() for owner in set(owners))
    owner_counts = {owner: counts[owner] for owner in sorted(counts)}

    owned = len(paths) - len(unowned)
    coverage = round(100.0 * owned / len(paths), 2) if paths else 100.0

    return OwnershipAudit(
        owners_by_file=owners_by_file,
        unowned=unowned,
        dead_rules=tuple(dead),
        invalid_owners=invalid,
        owner_counts=owner_counts,
        coverage_percent=coverage,
    )
