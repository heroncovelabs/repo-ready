"""Parse GitHub ``CODEOWNERS`` files and audit ownership coverage.

``parse_codeowners`` turns the file text into ordered :class:`CodeownersRule`
entries, ``resolve_owners`` applies GitHub's *last match wins* precedence to a
single path, and ``audit_codeowners`` resolves a whole file list, reporting
unowned paths, dead rules, invalid owner handles, per-owner file counts, and
the coverage percentage.

Pattern semantics follow the gitignore subset GitHub supports:

- ``#`` starts a comment (``\\#`` is a literal hash); blank lines are ignored;
- a pattern with a leading or inner ``/`` is anchored at the repository root,
  otherwise it matches at any depth;
- a trailing ``/`` matches a directory, i.e. everything beneath it;
- a pattern naming a directory owns everything beneath it, except that a final
  ``*`` segment (``docs/*``) only matches direct children;
- ``*`` and ``?`` never cross ``/``; ``**`` spans any number of directories.

Invalid owner handles are reported and ignored; a rule left with no valid
owners makes the paths it wins unowned.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

_USER_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9]){0,38}$")
_TEAM_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9])*/[A-Za-z0-9][A-Za-z0-9_.-]*$")
_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+$")


def is_valid_owner(handle: str) -> bool:
    """Return ``True`` for ``@user``, ``@org/team``, or an email address."""
    return bool(_USER_RE.match(handle) or _TEAM_RE.match(handle) or _EMAIL_RE.match(handle))


def normalize_path(path: str) -> str:
    """Return ``path`` as a repository-relative POSIX path."""
    path = path.replace("\\", "/")
    while path.startswith("./"):
        path = path[2:]
    return path.lstrip("/")


def compile_pattern(pattern: str) -> re.Pattern[str]:
    """Translate a CODEOWNERS ``pattern`` into a regex over repository paths."""
    dir_only = pattern.endswith("/")
    body = pattern.strip("/")
    anchored = pattern.startswith("/") or "/" in body
    regex = []
    i = 0
    while i < len(body):
        if body.startswith("**/", i):
            regex.append("(?:.*/)?")
            i += 3
        elif body.startswith("**", i):
            regex.append(".*")
            i += 2
        elif body[i] == "*":
            regex.append("[^/]*")
            i += 1
        elif body[i] == "?":
            regex.append("[^/]")
            i += 1
        else:
            regex.append(re.escape(body[i]))
            i += 1
    prefix = "^" if anchored else "^(?:.*/)?"
    if dir_only:
        suffix = "/.+$"
    elif body.endswith("/*"):
        suffix = "$"
    else:
        suffix = "(?:/.*)?$"
    return re.compile(prefix + "".join(regex) + suffix)


@dataclass(frozen=True)
class CodeownersRule:
    """One ``pattern owner...`` line; ``line`` is its 1-based line number."""

    line: int
    pattern: str
    owners: tuple[str, ...]

    @property
    def valid_owners(self) -> tuple[str, ...]:
        """Return the owner handles that are a user, team, or email."""
        return tuple(owner for owner in self.owners if is_valid_owner(owner))

    @property
    def invalid_owners(self) -> tuple[str, ...]:
        """Return the owner handles that are not a user, team, or email."""
        return tuple(owner for owner in self.owners if not is_valid_owner(owner))

    def matches(self, path: str) -> bool:
        """Return ``True`` when the rule's pattern matches repository ``path``."""
        return compile_pattern(self.pattern).match(normalize_path(path)) is not None


def _strip_comment(line: str) -> str:
    """Drop everything from the first unescaped ``#`` onwards."""
    for index, char in enumerate(line):
        if char == "#" and (index == 0 or line[index - 1] != "\\"):
            return line[:index]
    return line


def parse_codeowners(text: str) -> list[CodeownersRule]:
    """Parse CODEOWNERS ``text`` into rules, in file order."""
    rules = []
    for number, raw in enumerate(text.splitlines(), start=1):
        tokens = _strip_comment(raw).split()
        if tokens:
            pattern = tokens[0].replace("\\#", "#")
            rules.append(CodeownersRule(number, pattern, tuple(tokens[1:])))
    return rules


def resolve_rule(rules: Iterable[CodeownersRule], path: str) -> CodeownersRule | None:
    """Return the last rule matching ``path``, or ``None`` if none does."""
    winner = None
    for rule in rules:
        if rule.matches(path):
            winner = rule
    return winner


def resolve_owners(rules: Iterable[CodeownersRule], path: str) -> tuple[str, ...]:
    """Return the effective valid owners of ``path`` (empty when unowned)."""
    rule = resolve_rule(rules, path)
    return rule.valid_owners if rule else ()


@dataclass(frozen=True)
class DeadRule:
    """A rule that wins no file.

    ``reason`` is ``"shadowed"`` when the rule matches files that later rules
    always override, or ``"no-match"`` when it matches no file at all.
    """

    rule: CodeownersRule
    reason: str


@dataclass(frozen=True)
class InvalidOwner:
    """An owner handle that is not a user, team, or email."""

    line: int
    handle: str


@dataclass(frozen=True)
class CoverageReport:
    """Result of :func:`audit_codeowners`; every collection is sorted."""

    owners_by_path: dict[str, tuple[str, ...]]
    unowned: tuple[str, ...]
    dead_rules: tuple[DeadRule, ...]
    invalid_owners: tuple[InvalidOwner, ...]
    owner_file_counts: dict[str, int]
    coverage_percent: float


def audit_codeowners(text: str, files: Iterable[str]) -> CoverageReport:
    """Resolve ownership of ``files`` against CODEOWNERS ``text``.

    ``coverage_percent`` is the share of files with at least one valid owner,
    rounded to two decimals; an empty file list counts as fully covered.
    """
    rules = parse_codeowners(text)
    paths = sorted({normalize_path(path) for path in files})
    owners_by_path: dict[str, tuple[str, ...]] = {}
    winning_lines: set[int] = set()
    matched_lines: set[int] = set()
    counts: dict[str, int] = {}
    for path in paths:
        winner = None
        for rule in rules:
            if rule.matches(path):
                matched_lines.add(rule.line)
                winner = rule
        owners = winner.valid_owners if winner else ()
        if winner:
            winning_lines.add(winner.line)
        owners_by_path[path] = owners
        for owner in owners:
            counts[owner] = counts.get(owner, 0) + 1

    unowned = tuple(path for path, owners in owners_by_path.items() if not owners)
    dead_rules = tuple(
        DeadRule(rule, "shadowed" if rule.line in matched_lines else "no-match")
        for rule in rules
        if rule.line not in winning_lines
    )
    invalid_owners = tuple(
        InvalidOwner(rule.line, handle) for rule in rules for handle in rule.invalid_owners
    )
    coverage = 100.0 if not paths else round(100 * (len(paths) - len(unowned)) / len(paths), 2)
    return CoverageReport(
        owners_by_path=owners_by_path,
        unowned=unowned,
        dead_rules=dead_rules,
        invalid_owners=invalid_owners,
        owner_file_counts=dict(sorted(counts.items())),
        coverage_percent=coverage,
    )
