"""Parse GitHub ``CODEOWNERS`` files and audit ownership coverage.

``parse_codeowners`` turns the file text into ordered :class:`OwnerRule`
entries, ``resolve_owners`` applies GitHub's *last match wins* precedence to a
single path, and ``audit_coverage`` reports, for a list of repository files,
the effective owners, unowned paths, dead rules, invalid owner handles,
per-owner file counts, and the coverage percentage.

Pattern semantics follow the gitignore-style subset GitHub documents:

- ``#`` starts a comment (whole line or trailing); ``\\#`` is a literal ``#``;
- a leading ``/`` or a ``/`` inside the pattern anchors it at the repository
  root, otherwise it matches at any depth;
- a trailing ``/`` matches directories only, i.e. everything beneath them;
- a pattern naming a directory also owns everything beneath it, except that a
  final ``*`` segment (``docs/*``) only matches direct children;
- ``*`` and ``?`` never cross ``/``; ``**`` spans any number of directories.

Invalid owner handles are reported and ignored; a matching rule left with no
valid owners makes the path unowned.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from functools import lru_cache

_USER_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9]){0,38}$")
_TEAM_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9])*/[A-Za-z0-9][A-Za-z0-9_.-]*$")
_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+$")


def is_valid_owner(handle: str) -> bool:
    """Return ``True`` for ``@user``, ``@org/team``, or an email address."""
    return bool(_USER_RE.match(handle) or _TEAM_RE.match(handle) or _EMAIL_RE.match(handle))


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
        """Return ``True`` when the pattern matches repository-relative ``path``."""
        return _compile(self.pattern).match(_normalize(path)) is not None


@dataclass(frozen=True)
class DeadRule:
    """A rule that is never the effective rule for any audited file.

    ``reason`` is ``"no-match"`` when the pattern matches no file, or
    ``"shadowed"`` when every file it matches is claimed by later rules
    (listed by line number in ``shadowed_by``).
    """

    rule: OwnerRule
    reason: str
    shadowed_by: tuple[int, ...] = ()


@dataclass(frozen=True)
class InvalidOwner:
    """An owner handle that is not a user, team, or email."""

    line: int
    handle: str


@dataclass(frozen=True)
class CoverageReport:
    """Result of :func:`audit_coverage`; every collection is deterministically ordered."""

    owners_by_path: dict[str, tuple[str, ...]]
    unowned: tuple[str, ...]
    dead_rules: tuple[DeadRule, ...]
    invalid_owners: tuple[InvalidOwner, ...]
    owner_file_counts: dict[str, int]
    coverage_percent: float


def parse_codeowners(text: str) -> list[OwnerRule]:
    """Parse ``CODEOWNERS`` text into rules, in file order."""
    rules: list[OwnerRule] = []
    for number, raw in enumerate(text.splitlines(), start=1):
        tokens = _strip_comment(raw).split()
        if not tokens:
            continue
        pattern = tokens[0].replace("\\#", "#")
        rules.append(OwnerRule(line=number, pattern=pattern, owners=tuple(tokens[1:])))
    return rules


def resolve_rule(rules: Sequence[OwnerRule], path: str) -> OwnerRule | None:
    """Return the last rule matching ``path``, or ``None`` if none matches."""
    for rule in reversed(rules):
        if rule.matches(path):
            return rule
    return None


def resolve_owners(rules: Sequence[OwnerRule], path: str) -> tuple[str, ...]:
    """Return the valid owners of ``path``; empty when it is unowned."""
    rule = resolve_rule(rules, path)
    return rule.valid_owners if rule else ()


def audit_coverage(rules: Sequence[OwnerRule], files: Iterable[str]) -> CoverageReport:
    """Resolve ownership for ``files`` and summarize coverage problems."""
    paths = sorted({_normalize(path) for path in files})
    owners_by_path: dict[str, tuple[str, ...]] = {}
    winning_line: dict[str, int] = {}
    matched_lines: dict[int, list[str]] = {rule.line: [] for rule in rules}
    for path in paths:
        winner = None
        for rule in rules:
            if rule.matches(path):
                matched_lines[rule.line].append(path)
                winner = rule
        if winner is not None:
            winning_line[path] = winner.line
        owners_by_path[path] = winner.valid_owners if winner else ()

    dead_rules = []
    for rule in rules:
        matched = matched_lines[rule.line]
        if not matched:
            dead_rules.append(DeadRule(rule=rule, reason="no-match"))
        elif all(winning_line[path] != rule.line for path in matched):
            shadowed_by = tuple(sorted({winning_line[path] for path in matched}))
            dead_rules.append(DeadRule(rule=rule, reason="shadowed", shadowed_by=shadowed_by))

    invalid = tuple(
        InvalidOwner(line=rule.line, handle=handle)
        for rule in rules
        for handle in rule.invalid_owners
    )
    counts = Counter(owner for owners in owners_by_path.values() for owner in owners)
    unowned = tuple(path for path, owners in owners_by_path.items() if not owners)
    owned = len(paths) - len(unowned)
    coverage = round(100.0 * owned / len(paths), 2) if paths else 100.0
    return CoverageReport(
        owners_by_path=owners_by_path,
        unowned=unowned,
        dead_rules=tuple(dead_rules),
        invalid_owners=invalid,
        owner_file_counts=dict(sorted(counts.items())),
        coverage_percent=coverage,
    )


def _strip_comment(line: str) -> str:
    """Drop everything from the first unescaped ``#``."""
    match = re.search(r"(?<!\\)#", line)
    return line[: match.start()] if match else line


def _normalize(path: str) -> str:
    """Return ``path`` with forward slashes and no leading ``./`` or ``/``."""
    path = path.replace("\\", "/")
    if path.startswith("./"):
        path = path[2:]
    return path.lstrip("/")


@lru_cache(maxsize=None)
def _compile(pattern: str) -> re.Pattern[str]:
    return re.compile(_translate(pattern))


def _translate(pattern: str) -> str:
    """Translate a CODEOWNERS pattern into an anchored regular expression."""
    directory_only = pattern.endswith("/")
    body = pattern.rstrip("/")
    anchored = body.startswith("/") or "/" in body
    body = body.lstrip("/")

    regex = "" if anchored else "(?:.*/)?"
    i = 0
    while i < len(body):
        if body.startswith("**/", i):
            regex += "(?:.*/)?"
            i += 3
        elif body.startswith("**", i):
            regex += ".*"
            i += 2
        elif body[i] == "*":
            regex += "[^/]*"
            i += 1
        elif body[i] == "?":
            regex += "[^/]"
            i += 1
        else:
            regex += re.escape(body[i])
            i += 1

    if directory_only:
        regex += "/.*"
    elif not body.endswith("/*"):
        # A name may be a directory, which owns everything beneath it.
        regex += "(?:/.*)?"
    return f"^{regex}$"
