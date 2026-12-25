"""Parse GitHub ``CODEOWNERS`` files and audit ownership coverage.

``parse_codeowners`` turns the file text into ordered :class:`Rule` entries,
``resolve_owners`` applies GitHub's *last match wins* precedence to a single
path, and ``audit_codeowners`` reports, for a repository file list, the
effective owner of every file, unowned files, dead rules, invalid owner
handles, per-owner file counts, and the coverage percentage.

Pattern semantics follow the gitignore-style subset GitHub supports:

- ``#`` starts a comment (whole line, or after whitespace); ``\\#`` is literal;
- a pattern with a leading or inner ``/`` is anchored at the repository root,
  otherwise it matches at any depth;
- a trailing ``/`` matches a directory and everything beneath it; a pattern
  naming a directory also owns its contents, except that a final ``/*``
  segment only matches direct children;
- ``*`` and ``?`` never cross ``/``; ``**`` spans any number of directories.

As on GitHub, a rule containing an invalid owner handle is ignored when
resolving ownership, and a rule without owners leaves matching files unowned.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field

_USER_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9]){0,38}$")
_TEAM_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9])*/[A-Za-z0-9][A-Za-z0-9_.-]*$")
_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+$")
_COMMENT_RE = re.compile(r"(?:^|\s)(?<!\\)#.*$")


def is_valid_owner(owner: str) -> bool:
    """Return ``True`` for an ``@user``, ``@org/team``, or email handle."""
    return bool(_USER_RE.match(owner) or _TEAM_RE.match(owner) or _EMAIL_RE.match(owner))


def _glob_to_regex(glob: str) -> str:
    out: list[str] = []
    i = 0
    while i < len(glob):
        if glob.startswith("**/", i):
            out.append("(?:.*/)?")
            i += 3
        elif glob.startswith("**", i):
            out.append(".*")
            i += 2
        elif glob[i] == "*":
            out.append("[^/]*")
            i += 1
        elif glob[i] == "?":
            out.append("[^/]")
            i += 1
        else:
            out.append(re.escape(glob[i]))
            i += 1
    return "".join(out)


def compile_pattern(pattern: str) -> re.Pattern[str]:
    """Compile a CODEOWNERS ``pattern`` into a full-path regular expression."""
    dir_only = pattern.endswith("/")
    body = pattern.rstrip("/")
    anchored = "/" in body
    body = body.lstrip("/")
    prefix = "" if anchored else "(?:.*/)?"
    if dir_only:
        suffix = "/.*"
    elif body.endswith("/*") or body.endswith("**"):
        suffix = ""
    else:
        suffix = "(?:/.*)?"
    return re.compile(prefix + _glob_to_regex(body) + suffix + r"\Z")


@dataclass(frozen=True)
class Rule:
    """One ``pattern owner...`` line; ``line`` is its 1-based line number."""

    line: int
    pattern: str
    owners: tuple[str, ...]
    regex: re.Pattern[str] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "regex", compile_pattern(self.pattern))

    @property
    def invalid_owners(self) -> tuple[str, ...]:
        """Return the owner tokens that are not a valid handle."""
        return tuple(owner for owner in self.owners if not is_valid_owner(owner))

    def matches(self, path: str) -> bool:
        """Return ``True`` when the rule matches repository-relative ``path``."""
        return self.regex.match(path.lstrip("/")) is not None


def parse_codeowners(text: str) -> list[Rule]:
    """Parse CODEOWNERS ``text`` into rules, in file order."""
    rules: list[Rule] = []
    for number, raw in enumerate(text.splitlines(), start=1):
        tokens = _COMMENT_RE.sub("", raw).split()
        if not tokens:
            continue
        pattern = tokens[0].replace("\\#", "#")
        rules.append(Rule(line=number, pattern=pattern, owners=tuple(tokens[1:])))
    return rules


def resolve_rule(rules: Iterable[Rule], path: str) -> Rule | None:
    """Return the last valid rule matching ``path``, or ``None``."""
    winner = None
    for rule in rules:
        if not rule.invalid_owners and rule.matches(path):
            winner = rule
    return winner


def resolve_owners(rules: Iterable[Rule], path: str) -> tuple[str, ...]:
    """Return the effective owners of ``path`` (empty when unowned)."""
    rule = resolve_rule(rules, path)
    return rule.owners if rule else ()


@dataclass(frozen=True)
class DeadRule:
    """A rule that owns no file; ``reason`` is ``"no-match"`` or ``"shadowed"``."""

    rule: Rule
    reason: str


@dataclass(frozen=True)
class InvalidOwner:
    """An owner handle that is not a user, team, or email."""

    line: int
    owner: str


@dataclass(frozen=True)
class AuditReport:
    """Result of :func:`audit_codeowners`; every collection is sorted."""

    owners_by_file: dict[str, tuple[str, ...]]
    unowned: tuple[str, ...]
    dead_rules: tuple[DeadRule, ...]
    invalid_owners: tuple[InvalidOwner, ...]
    owner_file_counts: dict[str, int]
    coverage_percent: float


def audit_codeowners(source: str | Iterable[Rule], files: Iterable[str]) -> AuditReport:
    """Audit ownership of ``files`` against CODEOWNERS text or parsed rules."""
    rules = parse_codeowners(source) if isinstance(source, str) else list(source)
    paths = sorted({path.lstrip("/") for path in files})

    owners_by_file: dict[str, tuple[str, ...]] = {}
    winning_lines: set[int] = set()
    counts: dict[str, int] = {}
    for path in paths:
        rule = resolve_rule(rules, path)
        owners = rule.owners if rule else ()
        owners_by_file[path] = owners
        if rule:
            winning_lines.add(rule.line)
        for owner in owners:
            counts[owner] = counts.get(owner, 0) + 1

    dead_rules = tuple(
        DeadRule(rule, "shadowed" if any(rule.matches(p) for p in paths) else "no-match")
        for rule in rules
        if not rule.invalid_owners and rule.line not in winning_lines
    )
    invalid = tuple(
        InvalidOwner(rule.line, owner) for rule in rules for owner in rule.invalid_owners
    )
    unowned = tuple(path for path, owners in owners_by_file.items() if not owners)
    owned = len(paths) - len(unowned)
    coverage = round(100.0 * owned / len(paths), 2) if paths else 100.0
    return AuditReport(
        owners_by_file=owners_by_file,
        unowned=unowned,
        dead_rules=dead_rules,
        invalid_owners=invalid,
        owner_file_counts=dict(sorted(counts.items())),
        coverage_percent=coverage,
    )
