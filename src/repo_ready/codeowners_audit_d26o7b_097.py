"""GitHub CODEOWNERS parser, path matcher and unowned-file coverage auditor.

- :func:`parse_codeowners` turns ``CODEOWNERS`` text into ordered rules.  A
  ``#`` that starts a token ends the line, so ``*.js @js-owner #note`` has the
  single owner ``@js-owner``; ``*.js #note`` has no owner at all.
- :func:`resolve_owners` applies *last match wins* to a repository path.
- :func:`audit_codeowners` resolves every tracked file, reports unowned files,
  invalid owner handles and dead rules (rules that never win a tracked file),
  and computes deterministic per-owner file counts and coverage.

Pattern semantics follow GitHub's gitignore-style subset:

- a pattern without a ``/`` (other than a trailing one) matches at any depth;
  otherwise it is anchored at the repository root;
- a trailing ``/`` makes the pattern match directories only, owning everything
  beneath them;
- a pattern that names a directory owns everything beneath it, except that a
  final ``*`` segment (``docs/*``) only owns direct children;
- ``*`` and ``?`` never cross ``/``; ``**`` matches any number of directories.

As on GitHub, a rule with an invalid owner is ignored when resolving owners
(and reported), and a rule with no owners makes the paths it wins unowned.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from fnmatch import fnmatchcase

__all__ = [
    "CodeownersAudit",
    "CodeownersIssue",
    "CodeownersRule",
    "audit_codeowners",
    "is_valid_owner",
    "parse_codeowners",
    "resolve_owners",
]

_MAX_USERNAME_LENGTH = 39
_USER_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9])*$")
_TEAM_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9])*/[A-Za-z0-9][A-Za-z0-9_.-]*$")
_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+$")


def is_valid_owner(token: str) -> bool:
    """Return ``True`` for a ``@user``, an ``@org/team`` or an email address."""
    if _USER_RE.match(token):
        return len(token) - 1 <= _MAX_USERNAME_LENGTH
    if _TEAM_RE.match(token):
        return token.index("/") - 1 <= _MAX_USERNAME_LENGTH
    return bool(_EMAIL_RE.match(token))


@dataclass(frozen=True)
class CodeownersRule:
    """One ``pattern owner...`` line; ``line`` is its 1-based line number."""

    line: int
    pattern: str
    owners: tuple[str, ...]

    @property
    def invalid_owners(self) -> tuple[str, ...]:
        """Owner tokens that are neither a user, a team nor an email."""
        return tuple(owner for owner in self.owners if not is_valid_owner(owner))

    @property
    def is_valid(self) -> bool:
        return not self.invalid_owners

    def matches(self, path: str) -> bool:
        """Return ``True`` when this rule's pattern matches repository ``path``."""
        compiled = _compile_pattern(self.pattern)
        return compiled is not None and compiled.matches(_normalize_path(path))


@dataclass(frozen=True)
class CodeownersIssue:
    """A problem found by :func:`audit_codeowners`.

    ``kind`` is one of ``"invalid-owner"`` (the rule has malformed owner
    handles), ``"shadowed"`` (the rule matches tracked files but every one of
    them is overridden by a later rule) or ``"unmatched"`` (the rule matches no
    tracked file).  ``shadowed`` and ``unmatched`` are dead rules.
    """

    line: int
    kind: str
    message: str


@dataclass(frozen=True)
class CodeownersAudit:
    """Result of :func:`audit_codeowners`.

    - ``file_owners`` maps every de-duplicated tracked path (sorted) to its
      effective owners; an empty tuple means the path is unowned.
    - ``owned_files`` / ``unowned_files`` partition those paths (both sorted).
    - ``owner_counts`` is a sorted tuple of ``(owner, file_count)`` pairs; a
      file counts once for each owner of its winning rule.
    - ``coverage_percent`` is ``100 * owned / total`` rounded to two decimals,
      and ``100.0`` when there are no tracked paths.
    """

    rules: tuple[CodeownersRule, ...]
    issues: tuple[CodeownersIssue, ...]
    file_owners: dict[str, tuple[str, ...]]
    owned_files: tuple[str, ...]
    unowned_files: tuple[str, ...]
    owner_counts: tuple[tuple[str, int], ...]
    coverage_percent: float

    @property
    def total(self) -> int:
        return len(self.file_owners)

    @property
    def dead_rules(self) -> tuple[CodeownersIssue, ...]:
        """Issues for rules that never win a tracked file."""
        return tuple(issue for issue in self.issues if issue.kind in ("shadowed", "unmatched"))

    @property
    def ok(self) -> bool:
        """``True`` when there are no issues and every tracked path is owned."""
        return not self.issues and not self.unowned_files


def parse_codeowners(content: str) -> tuple[CodeownersRule, ...]:
    """Parse ``CODEOWNERS`` text into rules in file order.

    Blank lines and comment lines are skipped.  Inside a line, the first token
    that starts with ``#`` ends the rule, so inline comments never become
    owners.  ``\\#`` escapes a pattern beginning with ``#``.
    """
    rules = []
    for number, raw in enumerate(content.splitlines(), start=1):
        tokens = raw.split()
        if not tokens or tokens[0].startswith("#"):
            continue
        pattern, *rest = tokens
        owners = []
        for token in rest:
            if token.startswith("#"):
                break
            owners.append(token)
        rules.append(CodeownersRule(number, pattern, tuple(owners)))
    return tuple(rules)


def resolve_owners(rules: Iterable[CodeownersRule], path: str) -> tuple[str, ...]:
    """Return the owners of ``path`` from the last matching valid rule.

    Returns ``()`` when no valid rule matches or the winning rule has no owners.
    """
    rule = _winning_rule(tuple(rules), _normalize_path(path))
    return rule.owners if rule else ()


def audit_codeowners(content: str, tracked_paths: Iterable[str]) -> CodeownersAudit:
    """Audit ``CODEOWNERS`` text against the repository's tracked paths."""
    rules = parse_codeowners(content)
    paths = sorted({_normalize_path(path) for path in tracked_paths if _normalize_path(path)})

    issues: list[CodeownersIssue] = [
        CodeownersIssue(
            rule.line,
            "invalid-owner",
            f"{rule.pattern}: invalid owner(s) {', '.join(rule.invalid_owners)}",
        )
        for rule in rules
        if not rule.is_valid
    ]

    winners: dict[str, CodeownersRule | None] = {}
    file_owners: dict[str, tuple[str, ...]] = {}
    owned, unowned = [], []
    counts: dict[str, int] = {}
    for path in paths:
        rule = _winning_rule(rules, path)
        winners[path] = rule
        owners = rule.owners if rule else ()
        file_owners[path] = owners
        if owners:
            owned.append(path)
            for owner in owners:
                counts[owner] = counts.get(owner, 0) + 1
        else:
            unowned.append(path)

    for rule in rules:
        if not rule.is_valid:
            continue
        compiled = _compile_pattern(rule.pattern)
        matched = [path for path in paths if compiled and compiled.matches(path)]
        if not matched:
            issues.append(
                CodeownersIssue(rule.line, "unmatched", f"{rule.pattern}: matches no tracked file")
            )
        elif all(winners[path] is not rule for path in matched):
            overriding = sorted({winners[path].line for path in matched if winners[path]})
            lines = ", ".join(map(str, overriding))
            issues.append(
                CodeownersIssue(
                    rule.line,
                    "shadowed",
                    f"{rule.pattern}: every matching file is overridden by line(s) {lines}",
                )
            )

    issues.sort(key=lambda issue: (issue.line, issue.kind))
    total = len(paths)
    coverage = round(100 * len(owned) / total, 2) if total else 100.0
    return CodeownersAudit(
        rules=rules,
        issues=tuple(issues),
        file_owners=file_owners,
        owned_files=tuple(owned),
        unowned_files=tuple(unowned),
        owner_counts=tuple(sorted(counts.items())),
        coverage_percent=coverage,
    )


def _normalize_path(path: str) -> str:
    path = path.replace("\\", "/")
    while path.startswith("./"):
        path = path[2:]
    return path.strip("/")


def _winning_rule(rules: tuple[CodeownersRule, ...], path: str) -> CodeownersRule | None:
    for rule in reversed(rules):
        if rule.is_valid and rule.matches(path):
            return rule
    return None


@dataclass(frozen=True)
class _CompiledPattern:
    segments: tuple[str, ...]
    dir_only: bool
    last_is_star: bool

    def matches(self, path: str) -> bool:
        parts = [part for part in path.split("/") if part]
        count = len(parts)
        for end in range(1, count + 1):
            is_full = end == count
            if is_full and self.dir_only:
                continue
            # A proper prefix is a directory; "docs/*" only owns direct children.
            if not is_full and self.last_is_star and not self.dir_only:
                continue
            if _segments_match(self.segments, tuple(parts[:end])):
                return True
        return False


def _compile_pattern(pattern: str) -> _CompiledPattern | None:
    body = pattern[1:] if pattern.startswith("\\#") else pattern
    dir_only = body.endswith("/")
    body = body.rstrip("/")
    anchored = "/" in body
    segments = tuple(part for part in body.lstrip("/").split("/") if part)
    if not segments:
        return None
    if not anchored:
        segments = ("**", *segments)
    return _CompiledPattern(segments, dir_only, segments[-1] == "*")


def _segments_match(patterns: tuple[str, ...], parts: tuple[str, ...]) -> bool:
    """Match whole path components; ``**`` spans zero or more of them.

    A trailing ``**`` needs at least one component, so ``docs/**`` owns files
    beneath ``docs`` but not ``docs`` itself.
    """
    if not patterns:
        return not parts
    head, rest = patterns[0], patterns[1:]
    if head == "**":
        if not rest:
            return bool(parts)
        return any(_segments_match(rest, parts[i:]) for i in range(len(parts) + 1))
    if not parts:
        return False
    return fnmatchcase(parts[0], head) and _segments_match(rest, parts[1:])
