"""Parse GitHub ``CODEOWNERS`` files, match paths, and audit ownership coverage.

``parse_codeowners`` turns the file text into ordered :class:`Rule` entries,
``resolve_owners`` applies GitHub's *last match wins* precedence to a single
path, and ``audit_codeowners`` resolves a whole repository file list, reporting
unowned paths, dead rules, invalid owner handles, per-owner file counts, and
the coverage percentage.

Pattern semantics follow the gitignore subset GitHub documents:

- a pattern containing a ``/`` other than a trailing one is anchored at the
  repository root; otherwise it matches at any depth;
- a trailing ``/`` matches directories only, i.e. everything beneath them;
- a pattern naming a directory also owns everything beneath it, except that a
  final ``*`` segment (``docs/*``) only matches direct children;
- ``*`` and ``?`` never cross ``/``; ``**`` segments span any number of
  directories.

As on GitHub, a line with an invalid owner handle is skipped when resolving,
and a matching rule with no owners leaves the path unowned.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from functools import cached_property

_USER_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9]){0,38}$")
_TEAM_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9])*/[A-Za-z0-9][A-Za-z0-9_.-]*$")
_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+$")


def is_valid_owner(owner: str) -> bool:
    """Return ``True`` for an ``@user``, ``@org/team``, or email owner handle."""
    return bool(_USER_RE.match(owner) or _TEAM_RE.match(owner) or _EMAIL_RE.match(owner))


def pattern_to_regex(pattern: str) -> re.Pattern[str]:
    """Compile a CODEOWNERS ``pattern`` into a regex over repo-relative paths."""
    dir_only = pattern.endswith("/")
    body = pattern.strip("/")
    anchored = "/" in body or pattern.startswith("/")
    segments = body.split("/")

    parts: list[str] = []
    for index, segment in enumerate(segments):
        is_last = index == len(segments) - 1
        if segment == "**":
            # ``a/**`` owns everything below ``a``; ``**/b`` and ``a/**/b`` span
            # zero or more directories.
            parts.append(".*" if is_last else "(?:[^/]+/)*")
            continue
        parts.append(_translate_segment(segment) + ("" if is_last else "/"))

    prefix = "^" if anchored else "^(?:[^/]+/)*"
    if dir_only:
        suffix = "/.+$"
    elif segments[-1] in ("*", "**"):
        suffix = "$"
    else:
        suffix = "(?:/.+)?$"
    return re.compile(prefix + "".join(parts) + suffix)


def _translate_segment(segment: str) -> str:
    out: list[str] = []
    for char in segment:
        if char == "*":
            out.append("[^/]*")
        elif char == "?":
            out.append("[^/]")
        else:
            out.append(re.escape(char))
    return "".join(out)


@dataclass(frozen=True)
class Rule:
    """One ``pattern owner...`` line; ``line`` is its 1-based line number."""

    line: int
    pattern: str
    owners: tuple[str, ...]

    @cached_property
    def regex(self) -> re.Pattern[str]:
        return pattern_to_regex(self.pattern)

    @property
    def invalid_owners(self) -> tuple[str, ...]:
        """Return the owner handles that are not a user, team, or email."""
        return tuple(owner for owner in self.owners if not is_valid_owner(owner))

    def matches(self, path: str) -> bool:
        """Return ``True`` when this rule's pattern matches repository ``path``."""
        return bool(self.regex.match(normalize_path(path)))


@dataclass(frozen=True)
class DeadRule:
    """A rule that is never the effective match for any audited file.

    ``reason`` is ``"shadowed"`` when the rule matches files but a later rule
    always overrides it, or ``"no-match"`` when it matches no file at all.
    """

    rule: Rule
    reason: str
    shadowed_by: tuple[int, ...] = ()


@dataclass(frozen=True)
class InvalidOwner:
    """An owner handle on ``line`` that is not a user, team, or email."""

    line: int
    owner: str


@dataclass(frozen=True)
class AuditReport:
    """Result of :func:`audit_codeowners`; all collections are sorted."""

    owners_by_file: dict[str, tuple[str, ...]]
    unowned: tuple[str, ...]
    dead_rules: tuple[DeadRule, ...]
    invalid_owners: tuple[InvalidOwner, ...]
    owner_file_counts: dict[str, int]
    coverage_percent: float


def normalize_path(path: str) -> str:
    """Return ``path`` as a repo-relative POSIX path without a leading ``./`` or ``/``."""
    path = path.replace("\\", "/")
    while path.startswith("./"):
        path = path[2:]
    return path.lstrip("/")


def parse_codeowners(text: str) -> list[Rule]:
    """Parse CODEOWNERS ``text`` into rules in file order.

    Blank lines and ``#`` comments (whole-line or trailing) are ignored; ``\\#``
    escapes a literal ``#`` in a pattern.
    """
    rules: list[Rule] = []
    for number, raw in enumerate(text.splitlines(), start=1):
        tokens: list[str] = []
        for token in raw.split():
            if token.startswith("#"):
                break
            tokens.append(token.replace("\\#", "#"))
        if tokens:
            rules.append(Rule(line=number, pattern=tokens[0], owners=tuple(tokens[1:])))
    return rules


def _active_rules(rules: Iterable[Rule]) -> list[Rule]:
    return [rule for rule in rules if not rule.invalid_owners]


def _effective_rule(active: list[Rule], path: str) -> Rule | None:
    for rule in reversed(active):
        if rule.matches(path):
            return rule
    return None


def resolve_owners(rules: Iterable[Rule], path: str) -> tuple[str, ...]:
    """Return the owners of ``path`` under last-match-wins; ``()`` if unowned."""
    rule = _effective_rule(_active_rules(rules), path)
    return rule.owners if rule else ()


def audit_codeowners(rules: Iterable[Rule], files: Iterable[str]) -> AuditReport:
    """Resolve every path in ``files`` and audit the ruleset against them.

    Coverage is the share of files with at least one owner, rounded to two
    decimals; an empty file list counts as fully covered.
    """
    rules = list(rules)
    active = _active_rules(rules)
    paths = sorted({normalize_path(path) for path in files})

    owners_by_file: dict[str, tuple[str, ...]] = {}
    winners: dict[int, int] = {}
    shadowers: dict[int, set[int]] = {}
    counts: dict[str, int] = {}
    for path in paths:
        matching = [rule for rule in active if rule.matches(path)]
        winner = matching[-1] if matching else None
        owners_by_file[path] = winner.owners if winner else ()
        if winner is None:
            continue
        winners[winner.line] = winners.get(winner.line, 0) + 1
        for rule in matching[:-1]:
            shadowers.setdefault(rule.line, set()).add(winner.line)
        for owner in winner.owners:
            counts[owner] = counts.get(owner, 0) + 1

    dead_rules = tuple(
        DeadRule(rule, "shadowed", tuple(sorted(shadowers[rule.line])))
        if rule.line in shadowers
        else DeadRule(rule, "no-match")
        for rule in active
        if rule.line not in winners
    )
    invalid = tuple(
        InvalidOwner(rule.line, owner) for rule in rules for owner in rule.invalid_owners
    )
    unowned = tuple(path for path, owners in owners_by_file.items() if not owners)
    coverage = 100.0 if not paths else round(100 * (len(paths) - len(unowned)) / len(paths), 2)
    return AuditReport(
        owners_by_file=owners_by_file,
        unowned=unowned,
        dead_rules=dead_rules,
        invalid_owners=invalid,
        owner_file_counts=dict(sorted(counts.items())),
        coverage_percent=coverage,
    )
