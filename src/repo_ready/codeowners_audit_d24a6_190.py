"""Parse GitHub ``CODEOWNERS`` files and audit ownership coverage of a file list.

``parse_codeowners`` turns the file text into ordered :class:`OwnerRule`
entries, ``resolve_owners`` applies *last match wins* precedence to a single
repository path, and ``audit_codeowners`` resolves a whole file list, reporting
unowned paths, dead rules, invalid owner handles, per-owner file counts, and
the coverage percentage.

Pattern semantics follow the gitignore-style subset GitHub supports:

- ``#`` starts a comment at the start of a line or after whitespace;
  ``\\#`` is a literal ``#`` inside a pattern;
- a pattern containing a ``/`` other than a trailing one is anchored at the
  repository root, otherwise it matches at any depth;
- a trailing ``/`` matches a directory, i.e. everything beneath it;
- a pattern naming a directory also owns everything beneath it, except that a
  final ``*`` segment (``docs/*``) only matches direct children;
- ``*`` and ``?`` never cross ``/``; ``**`` spans any number of directories.

A rule listing no owners makes the paths it wins unowned.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from functools import lru_cache

_USER_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9])*$")
_TEAM_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9])*/[A-Za-z0-9][A-Za-z0-9_.-]*$")
_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+$")
_COMMENT_RE = re.compile(r"(?:^|(?<=\s))#.*$")


def is_valid_owner(owner: str) -> bool:
    """Return ``True`` for an ``@user``, ``@org/team``, or email owner handle."""
    return bool(_USER_RE.match(owner) or _TEAM_RE.match(owner) or _EMAIL_RE.match(owner))


@lru_cache(maxsize=None)
def _pattern_regex(pattern: str) -> re.Pattern[str]:
    """Compile a CODEOWNERS ``pattern`` into a regex over repository paths."""
    anchored = "/" in pattern.rstrip("/")
    directory_only = pattern.endswith("/")
    body = pattern.strip("/")
    direct_children_only = body == "*" or body.endswith("/*")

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
    elif direct_children_only and anchored:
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

    def matches(self, path: str) -> bool:
        """Return ``True`` when the pattern matches repository-relative ``path``."""
        return _pattern_regex(self.pattern).fullmatch(path.lstrip("/")) is not None

    @property
    def invalid_owners(self) -> tuple[str, ...]:
        """Return the owner tokens that are not a valid handle."""
        return tuple(owner for owner in self.owners if not is_valid_owner(owner))


@dataclass(frozen=True)
class DeadRule:
    """A rule that wins no path; ``reason`` is ``"unmatched"`` or ``"shadowed"``.

    ``shadowed_by`` lists the line numbers of the later rules that override
    every path the dead rule matches.
    """

    rule: OwnerRule
    reason: str
    shadowed_by: tuple[int, ...] = ()


@dataclass(frozen=True)
class InvalidOwner:
    """An owner handle on ``line`` that is not a user, team, or email."""

    line: int
    owner: str


@dataclass(frozen=True)
class CodeownersAudit:
    """Ownership resolution for a file list, with sorted, deterministic fields."""

    owners_by_path: dict[str, tuple[str, ...]]
    unowned: tuple[str, ...]
    dead_rules: tuple[DeadRule, ...]
    invalid_owners: tuple[InvalidOwner, ...]
    owner_file_counts: dict[str, int]
    coverage_percent: float


def parse_codeowners(text: str) -> list[OwnerRule]:
    """Parse CODEOWNERS ``text`` into rules, skipping blank and comment lines."""
    rules: list[OwnerRule] = []
    for number, raw in enumerate(text.splitlines(), start=1):
        tokens = _COMMENT_RE.sub("", raw).split()
        if not tokens:
            continue
        pattern = tokens[0].replace("\\#", "#")
        rules.append(OwnerRule(line=number, pattern=pattern, owners=tuple(tokens[1:])))
    return rules


def matching_rule(rules: Iterable[OwnerRule], path: str) -> OwnerRule | None:
    """Return the last rule matching ``path`` (last match wins), if any."""
    winner = None
    for rule in rules:
        if rule.matches(path):
            winner = rule
    return winner


def resolve_owners(rules: Iterable[OwnerRule], path: str) -> tuple[str, ...]:
    """Return the effective owners of ``path``; empty when it is unowned."""
    rule = matching_rule(rules, path)
    return rule.owners if rule else ()


def audit_codeowners(rules: Iterable[OwnerRule], paths: Iterable[str]) -> CodeownersAudit:
    """Resolve ``paths`` against ``rules`` and report coverage problems.

    An empty file list counts as fully covered (100.0%).
    """
    rule_list = list(rules)
    files = sorted({path.lstrip("/") for path in paths})

    owners_by_path: dict[str, tuple[str, ...]] = {}
    winning_lines: set[int] = set()
    overriders: dict[int, set[int]] = {rule.line: set() for rule in rule_list}
    owner_counts: Counter[str] = Counter()

    for path in files:
        matched = [rule for rule in rule_list if rule.matches(path)]
        winner = matched[-1] if matched else None
        owners = winner.owners if winner else ()
        owners_by_path[path] = owners
        owner_counts.update(set(owners))
        if winner:
            winning_lines.add(winner.line)
            for rule in matched[:-1]:
                overriders[rule.line].add(winner.line)

    dead_rules = tuple(
        DeadRule(rule, "shadowed", tuple(sorted(overriders[rule.line])))
        if overriders[rule.line]
        else DeadRule(rule, "unmatched")
        for rule in rule_list
        if rule.line not in winning_lines
    )
    invalid_owners = tuple(
        InvalidOwner(rule.line, owner) for rule in rule_list for owner in rule.invalid_owners
    )
    unowned = tuple(path for path, owners in owners_by_path.items() if not owners)
    coverage = 100.0 if not files else round(100 * (len(files) - len(unowned)) / len(files), 2)

    return CodeownersAudit(
        owners_by_path=owners_by_path,
        unowned=unowned,
        dead_rules=dead_rules,
        invalid_owners=invalid_owners,
        owner_file_counts=dict(sorted(owner_counts.items())),
        coverage_percent=coverage,
    )
