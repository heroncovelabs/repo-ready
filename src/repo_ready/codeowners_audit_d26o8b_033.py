"""Parse GitHub ``CODEOWNERS`` files and audit ownership coverage.

``parse_codeowners`` turns the file text into ordered :class:`Rule` entries,
``resolve_owners`` applies *last match wins* precedence to a single path, and
``audit_codeowners`` reports unowned paths, dead rules, invalid owner handles,
per-owner file counts and the coverage percentage for a list of files.

Pattern semantics (the gitignore subset GitHub supports):

- a pattern containing a ``/`` anywhere but at its end is anchored at the
  repository root; otherwise it matches at any depth;
- a trailing ``/`` matches directories only, i.e. everything beneath them;
- a pattern naming a directory owns everything beneath it, except that a
  final ``/*`` only matches direct children;
- ``*`` and ``?`` never cross ``/``; ``**`` segments span any number of
  directories.

Owners that are not ``@user``, ``@org/team`` or an email address are reported
as invalid and ignored; a path whose last matching rule has no valid owners is
unowned.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

_USER_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9]){0,38}$")
_TEAM_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9])*/[A-Za-z0-9][A-Za-z0-9_.-]*$")
_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+$")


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

    def matches(self, path: str) -> bool:
        return compile_pattern(self.pattern).fullmatch(normalize_path(path)) is not None


@dataclass(frozen=True)
class DeadRule:
    """A rule that never decides ownership; ``reason`` is ``no-match`` or ``shadowed``."""

    rule: Rule
    reason: str


@dataclass(frozen=True)
class InvalidOwner:
    line: int
    owner: str


@dataclass(frozen=True)
class AuditReport:
    owners_by_path: dict[str, tuple[str, ...]]
    unowned: tuple[str, ...]
    dead_rules: tuple[DeadRule, ...]
    invalid_owners: tuple[InvalidOwner, ...]
    owner_file_counts: dict[str, int]
    coverage_percent: float


def is_valid_owner(owner: str) -> bool:
    """Return ``True`` for ``@user``, ``@org/team`` or email owner handles."""
    return bool(_USER_RE.match(owner) or _TEAM_RE.match(owner) or _EMAIL_RE.match(owner))


def normalize_path(path: str) -> str:
    """Return ``path`` as a repository-relative POSIX path."""
    path = path.replace("\\", "/")
    while path.startswith("./"):
        path = path[2:]
    return path.lstrip("/")


def parse_codeowners(text: str) -> list[Rule]:
    """Parse CODEOWNERS ``text`` into rules in file order.

    Blank lines and ``#`` comments (full-line or trailing) are skipped; a
    pattern starting with ``\\#`` matches a literal ``#``.
    """
    rules: list[Rule] = []
    for number, raw in enumerate(text.splitlines(), start=1):
        tokens: list[str] = []
        for token in raw.split():
            if token.startswith("#"):
                break
            tokens.append(token)
        if not tokens:
            continue
        pattern = tokens[0]
        if pattern.startswith("\\#"):
            pattern = pattern[1:]
        rules.append(Rule(line=number, pattern=pattern, owners=tuple(tokens[1:])))
    return rules


def compile_pattern(pattern: str) -> re.Pattern[str]:
    """Translate a CODEOWNERS ``pattern`` into a full-match regular expression."""
    dir_only = pattern.endswith("/")
    body = pattern.rstrip("/")
    anchored = "/" in body
    body = body.lstrip("/")

    parts: list[str] = []
    segments = body.split("/")
    for index, segment in enumerate(segments):
        last = index == len(segments) - 1
        if segment == "**":
            parts.append(".*" if last else "(?:.*/)?")
            continue
        parts.append(_translate_segment(segment))
        if not last:
            parts.append("/")

    prefix = "" if anchored else "(?:.*/)?"
    if dir_only:
        suffix = "/.*"
    elif len(segments) > 1 and segments[-1] == "*":
        suffix = ""
    else:
        suffix = "(?:/.*)?"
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


def matching_rule(rules: Sequence[Rule], path: str) -> Rule | None:
    """Return the last rule matching ``path`` (last match wins), if any."""
    for rule in reversed(rules):
        if rule.matches(path):
            return rule
    return None


def resolve_owners(rules: Sequence[Rule], path: str) -> tuple[str, ...]:
    """Return the effective valid owners of ``path``; empty when unowned."""
    rule = matching_rule(rules, path)
    return rule.valid_owners if rule else ()


def audit_codeowners(rules: Sequence[Rule], files: Iterable[str]) -> AuditReport:
    """Audit ``rules`` against the repository ``files``.

    Results are sorted so the report is deterministic for any input order.
    Coverage is the owned share of files, in percent rounded to two decimals;
    an empty file list counts as fully covered.
    """
    paths = sorted({normalize_path(path) for path in files})
    owners_by_path: dict[str, tuple[str, ...]] = {}
    effective_lines: set[int] = set()
    matched_lines: set[int] = set()
    counts: dict[str, int] = {}

    for path in paths:
        decided = False
        owners: tuple[str, ...] = ()
        for rule in reversed(rules):
            if not rule.matches(path):
                continue
            matched_lines.add(rule.line)
            if not decided:
                decided = True
                effective_lines.add(rule.line)
                owners = rule.valid_owners
        owners_by_path[path] = owners
        for owner in owners:
            counts[owner] = counts.get(owner, 0) + 1

    dead_rules = tuple(
        DeadRule(rule, "shadowed" if rule.line in matched_lines else "no-match")
        for rule in rules
        if rule.line not in effective_lines
    )
    invalid = tuple(
        InvalidOwner(rule.line, owner) for rule in rules for owner in rule.invalid_owners
    )
    unowned = tuple(path for path in paths if not owners_by_path[path])
    coverage = 100.0 if not paths else round(100 * (len(paths) - len(unowned)) / len(paths), 2)
    return AuditReport(
        owners_by_path=owners_by_path,
        unowned=unowned,
        dead_rules=dead_rules,
        invalid_owners=invalid,
        owner_file_counts=dict(sorted(counts.items())),
        coverage_percent=coverage,
    )
