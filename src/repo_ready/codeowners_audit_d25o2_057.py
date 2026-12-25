"""Parse GitHub ``CODEOWNERS`` files and audit ownership coverage.

``parse_codeowners`` turns the file text into ordered :class:`Rule` entries,
``resolve_owners`` applies *last match wins* precedence to one path, and
``audit_codeowners`` resolves a whole file list, reporting unowned paths, dead
rules, invalid owner handles, per-owner file counts, and coverage.

Pattern semantics (the gitignore subset GitHub supports):

- ``#`` starts a comment (at line start or after whitespace); ``\\#`` is a
  literal hash;
- a leading ``/`` or any inner ``/`` anchors the pattern at the repository
  root, otherwise it matches at any depth;
- a trailing ``/`` matches a directory and everything beneath it; a pattern
  without one matches a file or a directory of that name;
- ``*`` and ``?`` never cross ``/``; a final ``/*`` matches direct children
  only; ``**`` spans any number of directories.

A rule's invalid owner handles are reported and ignored; a matching rule with
no valid owners leaves the path unowned.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from functools import cached_property

_USER_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9]){0,38}$")
_TEAM_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9]){0,38}/[A-Za-z0-9][A-Za-z0-9_.-]*$")
_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+$")
_COMMENT_RE = re.compile(r"(?:^|(?<=\s))(?<!\\)#.*$")


def is_valid_owner(owner: str) -> bool:
    """Return ``True`` for ``@user``, ``@org/team``, or an email address."""
    return bool(_USER_RE.match(owner) or _TEAM_RE.match(owner) or _EMAIL_RE.match(owner))


@dataclass(frozen=True)
class Rule:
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

    @cached_property
    def _regex(self) -> re.Pattern[str]:
        return compile_pattern(self.pattern)

    def matches(self, path: str) -> bool:
        """Return ``True`` when the pattern matches repository ``path``."""
        return bool(self._regex.fullmatch(normalize_path(path)))


@dataclass(frozen=True)
class InvalidOwner:
    line: int
    owner: str


@dataclass(frozen=True)
class DeadRule:
    """A rule that owns no file.

    ``reason`` is ``"no-match"`` when the pattern matches no file, or
    ``"shadowed"`` when every matching file is claimed by the later rules
    listed in ``shadowed_by`` (line numbers, ascending).
    """

    rule: Rule
    reason: str
    shadowed_by: tuple[int, ...] = ()


@dataclass(frozen=True)
class AuditReport:
    owners_by_file: dict[str, tuple[str, ...]]
    unowned: tuple[str, ...]
    dead_rules: tuple[DeadRule, ...]
    invalid_owners: tuple[InvalidOwner, ...]
    owner_file_counts: dict[str, int]
    coverage_percent: float


def normalize_path(path: str) -> str:
    """Return ``path`` as a ``/``-separated path relative to the repo root."""
    path = path.replace("\\", "/")
    while path.startswith("./"):
        path = path[2:]
    return path.strip("/")


def parse_codeowners(text: str) -> list[Rule]:
    """Parse CODEOWNERS ``text`` into rules in file order."""
    rules = []
    for number, raw in enumerate(text.splitlines(), start=1):
        tokens = _COMMENT_RE.sub("", raw).split()
        if tokens:
            pattern = tokens[0].replace("\\#", "#")
            rules.append(Rule(line=number, pattern=pattern, owners=tuple(tokens[1:])))
    return rules


def compile_pattern(pattern: str) -> re.Pattern[str]:
    """Translate a CODEOWNERS pattern into a regex matched against full paths."""
    directory_only = pattern.endswith("/")
    body = pattern.strip("/")
    anchored = pattern.startswith("/") or "/" in body

    regex = _translate(body)
    if not anchored:
        regex = "(?:.*/)?" + regex
    if directory_only:
        regex += "/.*"
    elif not (body.endswith("/*") or body.endswith("**")):
        regex += "(?:/.*)?"
    return re.compile(regex)


def _translate(body: str) -> str:
    parts = []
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
    return "".join(parts)


def matching_rule(rules: Iterable[Rule], path: str) -> Rule | None:
    """Return the last rule matching ``path`` (last match wins), if any."""
    winner = None
    for rule in rules:
        if rule.matches(path):
            winner = rule
    return winner


def resolve_owners(rules: Iterable[Rule], path: str) -> tuple[str, ...]:
    """Return the effective (valid) owners of ``path``; empty when unowned."""
    rule = matching_rule(rules, path)
    return rule.valid_owners if rule else ()


def audit_codeowners(rules: Iterable[Rule], files: Iterable[str]) -> AuditReport:
    """Resolve every file against ``rules`` and summarise ownership."""
    rules = list(rules)
    paths = sorted({normalize_path(path) for path in files} - {""})

    owners_by_file: dict[str, tuple[str, ...]] = {}
    winner_line: dict[str, int] = {}
    matched: dict[int, list[str]] = {rule.line: [] for rule in rules}
    for path in paths:
        winner = None
        for rule in rules:
            if rule.matches(path):
                matched[rule.line].append(path)
                winner = rule
        if winner is not None:
            winner_line[path] = winner.line
        owners_by_file[path] = winner.valid_owners if winner else ()

    unowned = tuple(path for path in paths if not owners_by_file[path])

    winning_lines = set(winner_line.values())
    dead_rules = []
    for rule in rules:
        if not matched[rule.line]:
            dead_rules.append(DeadRule(rule, "no-match"))
        elif rule.line not in winning_lines:
            shadowers = sorted({winner_line[path] for path in matched[rule.line]})
            dead_rules.append(DeadRule(rule, "shadowed", tuple(shadowers)))

    invalid = tuple(InvalidOwner(rule.line, owner) for rule in rules for owner in rule.invalid_owners)

    counts: dict[str, int] = {}
    for owners in owners_by_file.values():
        for owner in owners:
            counts[owner] = counts.get(owner, 0) + 1

    owned = len(paths) - len(unowned)
    coverage = round(100.0 * owned / len(paths), 2) if paths else 100.0

    return AuditReport(
        owners_by_file=owners_by_file,
        unowned=unowned,
        dead_rules=tuple(dead_rules),
        invalid_owners=invalid,
        owner_file_counts=dict(sorted(counts.items())),
        coverage_percent=coverage,
    )
