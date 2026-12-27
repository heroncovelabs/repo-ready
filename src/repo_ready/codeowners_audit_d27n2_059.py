"""GitHub ``CODEOWNERS`` parser, path matcher, and unowned-file coverage auditor.

- :func:`parse_codeowners` turns the file into ordered :class:`CodeownersRule`
  entries.  A ``#`` that starts a token (or follows an owner without a space)
  begins a comment; comment text is never read as an owner.  Duplicate owners
  on one rule are collapsed.
- :func:`resolve_owners` applies *last match wins*: the last rule whose
  pattern matches the path decides its owners.
- :func:`audit_codeowners` reports ``invalid-owner`` issues, ``shadowed``
  (dead) rules, unowned files, per-owner file counts, and coverage.

Pattern rules (gitignore-style subset used by GitHub):

- a pattern without a ``/`` other than a trailing one matches at any depth;
  otherwise it is anchored at the repository root (a leading ``/`` is
  optional, the rule is anchored either way);
- a trailing ``/`` matches directories only, i.e. everything beneath them;
- a pattern naming a directory also owns everything beneath it, except that a
  final ``*`` segment (``docs/*``) only matches direct children;
- ``*`` and ``?`` never cross ``/``; ``**/`` (leading or in the middle) matches
  zero or more directories, and a trailing ``/**`` matches everything inside.

As on GitHub, a rule with an invalid owner token is ignored when resolving
owners (and reported by the audit), and a rule with no owners makes the paths
it wins unowned.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import PurePosixPath, PureWindowsPath

MAX_USERNAME_LENGTH = 39
_USER_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9])*$")
_TEAM_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9])*/[A-Za-z0-9][A-Za-z0-9_.-]*$")
_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+$")


@dataclass(frozen=True)
class CodeownersRule:
    """One ``pattern owner...`` line; ``line`` is its 1-based line number."""

    line: int
    pattern: str
    owners: tuple[str, ...]

    @property
    def invalid_owners(self) -> tuple[str, ...]:
        """Owner tokens that are neither a user, a team, nor an email."""
        return tuple(owner for owner in self.owners if not is_valid_owner(owner))

    @property
    def is_valid(self) -> bool:
        """``True`` when every owner token is valid (rule takes part in matching)."""
        return not self.invalid_owners

    def matches(self, path: str) -> bool:
        """Return ``True`` when the rule's pattern matches repository ``path``."""
        return pattern_matches(self.pattern, path)


@dataclass(frozen=True)
class CodeownersIssue:
    """A problem found by :func:`audit_codeowners`.

    ``kind`` is ``"invalid-owner"`` or ``"shadowed"`` (a dead rule: it matches
    tracked files but every one of them is won by a later rule).
    """

    line: int
    kind: str
    message: str


@dataclass(frozen=True)
class CodeownersAudit:
    """Result of :func:`audit_codeowners`.

    ``assignments`` lists every de-duplicated tracked path (sorted) with its
    effective owners (``()`` when unowned).  ``owned`` and ``unowned`` partition
    those paths.  ``owner_counts`` gives, per owner sorted by name, how many
    files that owner covers; a file with several owners counts for each of them.
    """

    rules: tuple[CodeownersRule, ...]
    issues: tuple[CodeownersIssue, ...]
    assignments: tuple[tuple[str, tuple[str, ...]], ...]
    owned: tuple[str, ...]
    unowned: tuple[str, ...]
    owner_counts: tuple[tuple[str, int], ...]

    @property
    def total(self) -> int:
        return len(self.assignments)

    @property
    def coverage(self) -> float:
        """Fraction of tracked files that have an owner, as a percentage (0-100).

        Rounded to two decimals so the value is stable across runs; ``100.0``
        when there are no tracked files.
        """
        if not self.total:
            return 100.0
        return round(100 * len(self.owned) / self.total, 2)

    @property
    def ok(self) -> bool:
        """``True`` when there are no issues and every tracked file is owned."""
        return not self.issues and not self.unowned


def is_valid_owner(token: str) -> bool:
    """Return ``True`` for ``@user``, ``@org/team``, or an email address."""
    if _USER_RE.match(token):
        return len(token) - 1 <= MAX_USERNAME_LENGTH
    if _TEAM_RE.match(token):
        return token.index("/") - 1 <= MAX_USERNAME_LENGTH
    return bool(_EMAIL_RE.match(token))


def normalize_path(path: str) -> str:
    """Return ``path`` as a repository-relative POSIX path.

    Raises ``ValueError`` for absolute paths, paths escaping the repository,
    and paths that do not name a file.
    """
    posix = PurePosixPath(path.replace("\\", "/"))
    if posix.is_absolute() or PureWindowsPath(path).is_absolute():
        raise ValueError(f"path must be repository-relative: {path!r}")
    if ".." in posix.parts:
        raise ValueError(f"path must stay inside the repository: {path!r}")
    normalized = posix.as_posix()
    if normalized in ("", "."):
        raise ValueError(f"path must name a file: {path!r}")
    return normalized


def parse_codeowners(content: str) -> tuple[CodeownersRule, ...]:
    """Parse ``CODEOWNERS`` text into rules in file order.

    Blank lines and comment lines are skipped.  Owners are read up to the first
    ``#`` (a ``#`` starting a token, or stuck to the end of an owner, starts a
    comment).  A pattern beginning with ``\\#`` is a literal ``#`` name.
    Owner tokens are kept verbatim (apart from duplicates being collapsed) so
    invalid ones can be reported by the audit.
    """
    rules = []
    for number, raw in enumerate(content.splitlines(), start=1):
        tokens = raw.split()
        if not tokens or tokens[0].startswith("#"):
            continue
        pattern, *rest = tokens
        owners: list[str] = []
        for token in rest:
            owners.append(token.split("#", 1)[0])
            if "#" in token:
                break
        unique = tuple(dict.fromkeys(owner for owner in owners if owner))
        rules.append(CodeownersRule(number, pattern, unique))
    return tuple(rules)


def pattern_matches(pattern: str, path: str) -> bool:
    """Return ``True`` when CODEOWNERS ``pattern`` covers repository ``path``."""
    body = pattern[1:] if pattern.startswith("\\#") else pattern
    dir_only = body.endswith("/")
    anchored = body.startswith("/") or "/" in body.strip("/")
    body = body.strip("/")
    if not body:
        return False
    regex = _glob_to_regex(body, anchored)

    parts = path.split("/")
    ancestors = ["/".join(parts[:end]) for end in range(1, len(parts))]
    if dir_only:
        candidates = ancestors
    else:
        if body.rsplit("/", 1)[-1] == "*":
            ancestors = []  # ``docs/*`` covers direct children, not deeper paths
        candidates = [*ancestors, path]
    return any(regex.fullmatch(candidate) for candidate in candidates)


def _glob_to_regex(body: str, anchored: bool) -> re.Pattern[str]:
    out = [] if anchored else ["(?:.*/)?"]
    i = 0
    while i < len(body):
        if body.startswith("**/", i) and (i == 0 or body[i - 1] == "/"):
            out.append("(?:.*/)?")
            i += 3
        elif body.startswith("**", i) and i + 2 == len(body) and i > 0 and body[i - 1] == "/":
            out.append(".*")
            i += 2
        elif body[i] == "*":
            out.append("[^/]*")
            i += 1
        elif body[i] == "?":
            out.append("[^/]")
            i += 1
        else:
            out.append(re.escape(body[i]))
            i += 1
    return re.compile("".join(out))


def _winning_rule(rules: tuple[CodeownersRule, ...], path: str) -> CodeownersRule | None:
    for rule in reversed(rules):
        if rule.is_valid and rule.matches(path):
            return rule
    return None


def resolve_owners(rules: Iterable[CodeownersRule], path: str) -> tuple[str, ...]:
    """Return the effective owners of ``path`` (last matching valid rule wins).

    Returns ``()`` when no valid rule matches or the winning rule has no owners.
    """
    rule = _winning_rule(tuple(rules), normalize_path(path))
    return rule.owners if rule else ()


def audit_codeowners(content: str, tracked_paths: Iterable[str]) -> CodeownersAudit:
    """Audit ``CODEOWNERS`` text against the repository's tracked files."""
    rules = parse_codeowners(content)
    paths = sorted({normalize_path(path) for path in tracked_paths})

    issues = [
        CodeownersIssue(
            rule.line,
            "invalid-owner",
            f"{rule.pattern}: invalid owner(s) {', '.join(rule.invalid_owners)}",
        )
        for rule in rules
        if rule.invalid_owners
    ]

    winners: dict[str, CodeownersRule] = {}
    assignments = []
    for path in paths:
        rule = _winning_rule(rules, path)
        if rule is not None:
            winners[path] = rule
        assignments.append((path, rule.owners if rule else ()))

    owned = tuple(path for path, owners in assignments if owners)
    unowned = tuple(path for path, owners in assignments if not owners)
    counts = Counter(owner for _, owners in assignments for owner in owners)

    for rule in rules:
        if not rule.is_valid:
            continue
        matched = [path for path in paths if rule.matches(path)]
        if matched and all(winners.get(path) is not rule for path in matched):
            overriding = sorted({winners[path].line for path in matched})
            lines = ", ".join(map(str, overriding))
            issues.append(
                CodeownersIssue(
                    rule.line,
                    "shadowed",
                    f"{rule.pattern}: every matching path is overridden by line(s) {lines}",
                )
            )

    issues.sort(key=lambda issue: (issue.line, issue.kind))
    return CodeownersAudit(
        rules=rules,
        issues=tuple(issues),
        assignments=tuple(assignments),
        owned=owned,
        unowned=unowned,
        owner_counts=tuple(sorted(counts.items())),
    )
