"""Parse GitHub ``CODEOWNERS`` files and audit ownership coverage.

``parse_codeowners`` turns the file text into ordered :class:`OwnerRule`
entries, ``pattern_matches`` tests one pattern against a repository path,
``resolve_owners`` applies *last match wins* precedence, and
``audit_coverage`` reports unowned files, dead rules, invalid owner handles,
per-owner file counts, and the coverage percentage for a file list.

Pattern semantics (the gitignore subset GitHub supports):

- ``#`` starts a comment at the start of a line or after whitespace; ``\\#``
  is a literal ``#``;
- a leading ``/`` or any inner ``/`` anchors the pattern at the repository
  root, otherwise it matches at any depth;
- a trailing ``/`` matches everything beneath that directory;
- a pattern naming a directory also owns everything beneath it, except that a
  final ``/*`` segment only matches direct children;
- ``*`` and ``?`` never cross ``/``; ``**`` spans any number of directories.

Invalid owner handles are reported and never counted as effective owners; a
rule left without valid owners makes the paths it wins unowned.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

_USER_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9]){0,38}$")
_TEAM_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9])*/[A-Za-z0-9][A-Za-z0-9_.-]*$")
_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+$")
_COMMENT_RE = re.compile(r"(?:^|(?<=\s))(?<!\\)#")


@dataclass(frozen=True)
class OwnerRule:
    """One ``pattern owner...`` line; ``line`` is its 1-based line number."""

    line: int
    pattern: str
    owners: tuple[str, ...]

    @property
    def valid_owners(self) -> tuple[str, ...]:
        return tuple(owner for owner in self.owners if is_valid_owner(owner))

    @property
    def invalid_owners(self) -> tuple[str, ...]:
        return tuple(owner for owner in self.owners if not is_valid_owner(owner))

    def matches(self, path: str) -> bool:
        return pattern_matches(self.pattern, path)


@dataclass(frozen=True)
class DeadRule:
    """A rule that is never the effective rule for any audited file.

    ``reason`` is ``"unmatched"`` when the pattern matches no file, or
    ``"shadowed"`` when every file it matches is claimed by a later rule;
    ``shadowed_by`` lists the line numbers of those later rules.
    """

    rule: OwnerRule
    reason: str
    shadowed_by: tuple[int, ...] = ()


@dataclass(frozen=True)
class InvalidOwner:
    """An owner token that is not a ``@user``, ``@org/team`` or email."""

    line: int
    owner: str


@dataclass(frozen=True)
class CoverageReport:
    """Result of :func:`audit_coverage`; every collection is sorted."""

    owners_by_file: dict[str, tuple[str, ...]]
    unowned: tuple[str, ...]
    dead_rules: tuple[DeadRule, ...]
    invalid_owners: tuple[InvalidOwner, ...]
    owner_file_counts: dict[str, int]
    total_files: int
    owned_files: int
    coverage_percent: float


def is_valid_owner(owner: str) -> bool:
    """Return ``True`` for a ``@user``, ``@org/team`` or email owner handle."""
    return bool(_USER_RE.match(owner) or _TEAM_RE.match(owner) or _EMAIL_RE.match(owner))


def parse_codeowners(text: str) -> list[OwnerRule]:
    """Parse ``CODEOWNERS`` text into rules, in file order."""
    rules: list[OwnerRule] = []
    for number, raw in enumerate(text.splitlines(), start=1):
        content = _COMMENT_RE.split(raw, maxsplit=1)[0]
        tokens = content.split()
        if not tokens:
            continue
        pattern = tokens[0].replace("\\#", "#")
        rules.append(OwnerRule(line=number, pattern=pattern, owners=tuple(tokens[1:])))
    return rules


def pattern_matches(pattern: str, path: str) -> bool:
    """Return ``True`` when CODEOWNERS ``pattern`` matches repository ``path``."""
    return _compile(pattern).fullmatch(_normalize(path)) is not None


def resolve_owners(rules: Sequence[OwnerRule], path: str) -> OwnerRule | None:
    """Return the last rule matching ``path``, or ``None`` if none does."""
    for rule in reversed(rules):
        if rule.matches(path):
            return rule
    return None


def audit_coverage(rules: Sequence[OwnerRule], files: Iterable[str]) -> CoverageReport:
    """Resolve owners for ``files`` and summarize coverage deterministically."""
    paths = sorted({_normalize(path) for path in files})
    owners_by_file: dict[str, tuple[str, ...]] = {}
    unowned: list[str] = []
    counts: dict[str, int] = {}
    winners: set[int] = set()
    shadowers: dict[int, set[int]] = {}

    for path in paths:
        matching = [index for index, rule in enumerate(rules) if rule.matches(path)]
        if not matching:
            unowned.append(path)
            continue
        winner = matching[-1]
        winners.add(winner)
        for index in matching[:-1]:
            shadowers.setdefault(index, set()).add(rules[winner].line)
        owners = rules[winner].valid_owners
        if not owners:
            unowned.append(path)
            continue
        owners_by_file[path] = owners
        for owner in owners:
            counts[owner] = counts.get(owner, 0) + 1

    dead_rules = tuple(
        DeadRule(rule, "shadowed", tuple(sorted(shadowers[index])))
        if index in shadowers
        else DeadRule(rule, "unmatched")
        for index, rule in enumerate(rules)
        if index not in winners
    )
    invalid = tuple(
        InvalidOwner(rule.line, owner) for rule in rules for owner in rule.invalid_owners
    )
    total = len(paths)
    owned = len(owners_by_file)
    return CoverageReport(
        owners_by_file=owners_by_file,
        unowned=tuple(unowned),
        dead_rules=dead_rules,
        invalid_owners=invalid,
        owner_file_counts=dict(sorted(counts.items())),
        total_files=total,
        owned_files=owned,
        coverage_percent=round(100.0 * owned / total, 2) if total else 100.0,
    )


def _normalize(path: str) -> str:
    path = path.replace("\\", "/")
    while path.startswith("./"):
        path = path[2:]
    return path.strip("/")


def _compile(pattern: str) -> re.Pattern[str]:
    dir_only = pattern.endswith("/")
    body = pattern.strip("/")
    anchored = pattern.startswith("/") or "/" in body
    prefix = "" if anchored else "(?:.*/)?"
    if dir_only:
        suffix = "/.*"
    elif body.endswith("/*"):
        suffix = ""
    else:
        suffix = "(?:/.*)?"
    return re.compile(prefix + _translate(body) + suffix)


def _translate(body: str) -> str:
    out: list[str] = []
    index = 0
    while index < len(body):
        if body.startswith("**/", index):
            out.append("(?:.*/)?")
            index += 3
        elif body.startswith("**", index):
            out.append(".*")
            index += 2
        elif body[index] == "*":
            out.append("[^/]*")
            index += 1
        elif body[index] == "?":
            out.append("[^/]")
            index += 1
        else:
            out.append(re.escape(body[index]))
            index += 1
    return "".join(out)
