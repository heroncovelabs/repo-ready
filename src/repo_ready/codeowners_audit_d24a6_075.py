"""Parse GitHub ``CODEOWNERS`` files, match paths, and audit ownership coverage.

``parse_codeowners`` turns the file text into ordered :class:`CodeownersRule`
entries, ``effective_rule`` applies GitHub's *last match wins* precedence to one
repository path, and ``audit_codeowners`` reports, for a list of repository
files, the owners of every file, unowned files, dead (shadowed or unmatched)
rules, invalid owner handles, per-owner file counts and coverage percentage.

Pattern semantics (the gitignore-style subset GitHub supports):

- ``#`` starts a comment at the start of a line or after whitespace; ``\\#``
  is a literal ``#``;
- a pattern containing a ``/`` other than a trailing one is anchored at the
  repository root, otherwise it matches at any depth;
- a trailing ``/`` matches a directory and everything beneath it; a pattern
  without one matches a file or a directory with everything beneath it;
- a final ``*`` segment (``docs/*``) matches direct children only;
- ``*`` and ``?`` never cross ``/``; ``**`` spans any number of directories.

As on GitHub, a rule with an invalid owner handle is ignored when resolving,
and a rule without owners makes the paths it matches unowned.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

_USER_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9]){0,38}$")
_TEAM_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9])*/[A-Za-z0-9][A-Za-z0-9_.-]*$")
_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+$")
_COMMENT_RE = re.compile(r"(?:^|\s)(?<!\\)#.*$")


def is_valid_owner(owner: str) -> bool:
    """Return ``True`` for an ``@user``, ``@org/team`` or email owner handle."""
    return bool(_USER_RE.match(owner) or _TEAM_RE.match(owner) or _EMAIL_RE.match(owner))


def _pattern_regex(pattern: str) -> re.Pattern[str]:
    directory_only = pattern.endswith("/")
    body = pattern.rstrip("/")
    anchored = body.startswith("/") or "/" in body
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
    elif body == "*" or body.endswith("/*") or body.endswith("**"):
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

    @property
    def invalid_owners(self) -> tuple[str, ...]:
        """Return the owner tokens that are not a valid handle."""
        return tuple(owner for owner in self.owners if not is_valid_owner(owner))

    def matches(self, path: str) -> bool:
        """Return ``True`` when the pattern matches repository ``path``."""
        return _pattern_regex(self.pattern).match(normalize_path(path)) is not None


@dataclass(frozen=True)
class DeadRule:
    """A rule that is never the effective rule for any audited file.

    ``reason`` is ``"shadowed"`` when the rule matches files but a later rule
    always wins, or ``"unmatched"`` when it matches no file at all.
    """

    rule: CodeownersRule
    reason: str
    shadowed_by: tuple[int, ...] = ()


@dataclass(frozen=True)
class InvalidOwner:
    """An owner handle on ``line`` that is not a user, team or email."""

    line: int
    owner: str


@dataclass(frozen=True)
class CoverageReport:
    """Result of :func:`audit_codeowners`; all collections are sorted."""

    owners_by_file: dict[str, tuple[str, ...]]
    unowned: tuple[str, ...]
    dead_rules: tuple[DeadRule, ...]
    invalid_owners: tuple[InvalidOwner, ...]
    owner_file_counts: dict[str, int]
    total_files: int
    owned_files: int

    @property
    def coverage_percent(self) -> float:
        """Return the owned share of files as a percentage rounded to 2 places.

        An empty file list counts as fully covered.
        """
        if not self.total_files:
            return 100.0
        return round(100 * self.owned_files / self.total_files, 2)


def normalize_path(path: str) -> str:
    """Return ``path`` as a repository-relative, ``/``-separated path."""
    path = path.replace("\\", "/")
    while path.startswith("./"):
        path = path[2:]
    return path.lstrip("/")


def parse_codeowners(text: str) -> list[CodeownersRule]:
    """Parse CODEOWNERS ``text`` into rules in file order, dropping comments."""
    rules = []
    for number, raw in enumerate(text.splitlines(), start=1):
        tokens = _COMMENT_RE.sub("", raw).split()
        if not tokens:
            continue
        pattern = tokens[0].replace("\\#", "#")
        rules.append(CodeownersRule(number, pattern, tuple(tokens[1:])))
    return rules


def effective_rule(rules: Sequence[CodeownersRule], path: str) -> CodeownersRule | None:
    """Return the last valid rule matching ``path``, or ``None``."""
    for rule in reversed(rules):
        if not rule.invalid_owners and rule.matches(path):
            return rule
    return None


def resolve_owners(rules: Sequence[CodeownersRule], path: str) -> tuple[str, ...]:
    """Return the owners of ``path``; an empty tuple means it is unowned."""
    rule = effective_rule(rules, path)
    return rule.owners if rule else ()


def audit_codeowners(
    rules: Sequence[CodeownersRule] | str, files: Iterable[str]
) -> CoverageReport:
    """Audit ownership of repository ``files`` against CODEOWNERS ``rules``.

    ``rules`` may be parsed rules or raw CODEOWNERS text.
    """
    if isinstance(rules, str):
        rules = parse_codeowners(rules)
    paths = sorted({normalize_path(path) for path in files})

    winners = {path: effective_rule(rules, path) for path in paths}
    owners_by_file = {path: rule.owners if rule else () for path, rule in winners.items()}
    effective_lines = {rule.line for rule in winners.values() if rule}

    # Rules with invalid owners are ignored when resolving and reported separately.
    dead_rules = []
    for rule in rules:
        if rule.line in effective_lines or rule.invalid_owners:
            continue
        matched = [path for path in paths if rule.matches(path)]
        if not matched:
            dead_rules.append(DeadRule(rule, "unmatched"))
            continue
        shadowing = sorted({winner.line for path in matched if (winner := winners[path])})
        dead_rules.append(DeadRule(rule, "shadowed", tuple(shadowing)))

    invalid = tuple(
        InvalidOwner(rule.line, owner) for rule in rules for owner in rule.invalid_owners
    )

    counts: dict[str, int] = {}
    for owners in owners_by_file.values():
        for owner in owners:
            counts[owner] = counts.get(owner, 0) + 1

    unowned = tuple(path for path, owners in owners_by_file.items() if not owners)
    return CoverageReport(
        owners_by_file=owners_by_file,
        unowned=unowned,
        dead_rules=tuple(dead_rules),
        invalid_owners=invalid,
        owner_file_counts=dict(sorted(counts.items())),
        total_files=len(paths),
        owned_files=len(paths) - len(unowned),
    )
