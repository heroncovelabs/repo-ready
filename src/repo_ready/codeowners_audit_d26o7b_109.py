"""GitHub ``CODEOWNERS`` parser, path matcher, and unowned-file auditor.

- :func:`parse_codeowners` turns ``CODEOWNERS`` text into ordered
  :class:`CodeownersRule` entries.  ``#`` at the start of a line, or of any
  whitespace-separated token after the pattern, starts a comment; ``\\#``
  escapes a pattern beginning with ``#``.
- :func:`resolve_owners` applies *last match wins*: the owners of the last
  rule whose pattern matches the path.  A rule with no owners makes the path
  unowned, and a rule with an invalid owner token is ignored (as GitHub does).
- :func:`audit_codeowners` resolves every file in a file list and reports
  unowned files, dead rules (rules that match files but never win for any of
  them), invalid owner tokens, per-owner file counts and coverage.

Pattern semantics (gitignore-style subset used by GitHub):

- a pattern with a ``/`` before its end (or a leading ``/``) is anchored to the
  repository root; otherwise it matches at any depth;
- a trailing ``/`` makes the pattern match directories only, so it owns every
  file beneath them;
- a pattern naming a directory also owns everything beneath it, except that a
  final ``*`` segment (``docs/*``) only matches direct children;
- ``*`` and ``?`` never cross ``/``; ``**/`` and ``/**/`` match any number of
  directories and a trailing ``/**`` matches everything beneath.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import PurePosixPath, PureWindowsPath

__all__ = [
    "CodeownersAudit",
    "CodeownersIssue",
    "CodeownersRule",
    "audit_codeowners",
    "is_valid_owner",
    "matches_pattern",
    "normalize_path",
    "parse_codeowners",
    "resolve_owners",
]

_MAX_NAME_LENGTH = 39
_USER_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9])*$")
_TEAM_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9])*/[A-Za-z0-9][A-Za-z0-9_.-]*$")
_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+$")


@dataclass(frozen=True)
class CodeownersRule:
    """One ``pattern owner...`` line.

    ``line`` is the 1-based line number; ``owners`` are the owner tokens as
    written (comments removed, invalid ones kept so they can be reported).
    """

    line: int
    pattern: str
    owners: tuple[str, ...]

    @property
    def invalid_owners(self) -> tuple[str, ...]:
        """Owner tokens that are neither ``@user``, ``@org/team`` nor email."""
        return tuple(owner for owner in self.owners if not is_valid_owner(owner))

    @property
    def is_valid(self) -> bool:
        return not self.invalid_owners

    def matches(self, path: str) -> bool:
        """Return ``True`` when this rule's pattern matches repository ``path``."""
        return matches_pattern(self.pattern, path)


@dataclass(frozen=True)
class CodeownersIssue:
    """A problem found by :func:`audit_codeowners`.

    ``kind`` is ``"invalid-owner"`` (a rule has malformed owner tokens) or
    ``"dead-rule"`` (a valid rule matches files but wins for none of them).
    """

    line: int
    kind: str
    message: str


@dataclass(frozen=True)
class CodeownersAudit:
    """Result of :func:`audit_codeowners`.

    ``owners_by_path`` maps every de-duplicated file (sorted) to its effective
    owners; ``unowned`` lists files with no effective owner (sorted).
    ``owner_counts`` maps each owner (lower-cased, sorted by name) to the number
    of files it owns.  ``coverage_percent`` is the owned share of files,
    rounded to two decimals, and ``100.0`` when there are no files.
    """

    rules: tuple[CodeownersRule, ...]
    issues: tuple[CodeownersIssue, ...]
    owners_by_path: dict[str, tuple[str, ...]] = field(default_factory=dict)
    unowned: tuple[str, ...] = ()
    owner_counts: dict[str, int] = field(default_factory=dict)

    @property
    def total_files(self) -> int:
        return len(self.owners_by_path)

    @property
    def owned_files(self) -> int:
        return self.total_files - len(self.unowned)

    @property
    def coverage_percent(self) -> float:
        if not self.total_files:
            return 100.0
        return round(100.0 * self.owned_files / self.total_files, 2)

    @property
    def ok(self) -> bool:
        """``True`` when there are no issues and every file is owned."""
        return not self.issues and not self.unowned


def is_valid_owner(token: str) -> bool:
    """Return ``True`` for ``@user``, ``@org/team`` or an email address."""
    if _USER_RE.match(token):
        return len(token) - 1 <= _MAX_NAME_LENGTH
    if _TEAM_RE.match(token):
        return token.index("/") - 1 <= _MAX_NAME_LENGTH
    return bool(_EMAIL_RE.match(token))


def parse_codeowners(content: str) -> tuple[CodeownersRule, ...]:
    """Parse ``CODEOWNERS`` text into rules, in file order.

    Blank lines and comment-only lines produce no rule.  A rule's owners end at
    the first token starting with ``#``, so ``*.js @js-owner #note`` yields
    owners ``("@js-owner",)`` and ``*.css # note`` yields a rule with no owners.
    """
    rules = []
    for number, raw in enumerate(content.splitlines(), start=1):
        tokens = raw.split()
        if not tokens or tokens[0].startswith("#"):
            continue
        pattern, *rest = tokens
        owners: list[str] = []
        for token in rest:
            if token.startswith("#"):
                break
            owners.append(token)
        rules.append(CodeownersRule(number, pattern, tuple(owners)))
    return tuple(rules)


def normalize_path(path: str) -> str:
    """Return ``path`` as a repository-relative POSIX path.

    Raises ``ValueError`` for absolute paths or paths that escape the
    repository via ``..``.
    """
    posix = PurePosixPath(path.replace("\\", "/"))
    if posix.is_absolute() or PureWindowsPath(path).is_absolute():
        raise ValueError(f"path must be repository-relative: {path!r}")
    if ".." in posix.parts:
        raise ValueError(f"path must stay inside the repository: {path!r}")
    return posix.as_posix()


def matches_pattern(pattern: str, path: str) -> bool:
    """Return ``True`` when CODEOWNERS ``pattern`` matches repository ``path``."""
    body = pattern
    if body.startswith("\\#"):
        body = body[1:]
    dir_only = body.endswith("/")
    if dir_only:
        body = body[:-1]
    anchored = body.startswith("/") or "/" in body
    body = body.lstrip("/")
    if not body:
        return False

    regex = _compile(body, anchored)
    parts = path.split("/")
    ancestors = ["/".join(parts[:end]) for end in range(1, len(parts))]
    if dir_only:
        candidates = ancestors
    elif body.split("/")[-1] == "*":
        # ``docs/*`` owns direct children only, not whole subdirectories.
        candidates = [path]
    else:
        candidates = [path, *ancestors]
    return any(regex.fullmatch(candidate) for candidate in candidates)


def _compile(body: str, anchored: bool) -> re.Pattern[str]:
    out = [] if anchored else ["(?:.*/)?"]
    i = 0
    while i < len(body):
        if body.startswith("**/", i) and (i == 0 or body[i - 1] == "/"):
            out.append("(?:.*/)?")
            i += 3
        elif body.startswith("**", i) and i + 2 == len(body) and body[i - 1 : i] == "/":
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
    """Return the effective owners of ``path`` under *last match wins*.

    Returns ``()`` when no valid rule matches or the winning rule lists no
    owners.
    """
    rule = _winning_rule(tuple(rules), normalize_path(path))
    return rule.owners if rule else ()


def audit_codeowners(content: str, files: Iterable[str]) -> CodeownersAudit:
    """Audit ``CODEOWNERS`` text against a repository file list.

    Every rule with malformed owner tokens yields an ``invalid-owner`` issue
    (one per rule, listing the bad tokens).  A valid rule that matches at least
    one file but wins for none yields a ``dead-rule`` issue naming the lines
    that override it.  Unowned files are reported in ``unowned``.
    """
    rules = parse_codeowners(content)
    paths = sorted(set(map(normalize_path, files)))

    issues: list[CodeownersIssue] = [
        CodeownersIssue(
            rule.line,
            "invalid-owner",
            f"{rule.pattern}: invalid owner(s) {', '.join(rule.invalid_owners)}",
        )
        for rule in rules
        if not rule.is_valid
    ]

    owners_by_path: dict[str, tuple[str, ...]] = {}
    winners: dict[str, CodeownersRule | None] = {}
    for path in paths:
        winner = _winning_rule(rules, path)
        winners[path] = winner
        owners_by_path[path] = winner.owners if winner else ()

    unowned = tuple(path for path in paths if not owners_by_path[path])

    counts: dict[str, int] = {}
    for path in paths:
        for owner in sorted({o.lower() for o in owners_by_path[path]}):
            counts[owner] = counts.get(owner, 0) + 1
    owner_counts = dict(sorted(counts.items()))

    for rule in rules:
        if not rule.is_valid:
            continue
        matched = [path for path in paths if rule.matches(path)]
        if matched and all(winners[path] is not rule for path in matched):
            overriding = sorted({winners[path].line for path in matched if winners[path]})
            lines = ", ".join(map(str, overriding))
            issues.append(
                CodeownersIssue(
                    rule.line,
                    "dead-rule",
                    f"{rule.pattern}: every matching file is overridden by line(s) {lines}",
                )
            )

    issues.sort(key=lambda issue: (issue.line, issue.kind))
    return CodeownersAudit(
        rules=rules,
        issues=tuple(issues),
        owners_by_path=owners_by_path,
        unowned=unowned,
        owner_counts=owner_counts,
    )
