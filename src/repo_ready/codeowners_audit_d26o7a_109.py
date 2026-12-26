"""GitHub CODEOWNERS parser, path matcher and unowned-file coverage auditor.

Public API:

- :func:`parse_codeowners` turns CODEOWNERS text into ordered
  :class:`CodeownersRule` entries.
- :func:`match_pattern` tells whether a rule pattern covers a repository path.
- :func:`resolve_owners` applies *last match wins* to a single path.
- :func:`audit_codeowners` resolves owners for a list of repository files and
  reports unowned files, dead rules, invalid owner handles, per-owner file
  counts and the coverage percentage.

Syntax follows GitHub's gitignore-style subset:

- ``#`` at the start of a line starts a comment.  Inside a line, a token that
  starts with ``#`` starts a comment too: it and everything after it are
  neither owners nor patterns.  ``\\#`` escapes a pattern beginning with ``#``.
- A pattern with a ``/`` anywhere except a trailing one is *anchored* to the
  repository root (``/docs/`` and ``docs/api/*.md``).  Otherwise it is
  *unanchored* and matches at any depth (``*.js`` matches ``a/b/c.js``).
- A trailing ``/`` makes the pattern match directories only; the directory's
  whole subtree is owned.
- A pattern naming a directory also owns everything beneath it, except that a
  final ``*`` segment (``docs/*``) only matches direct children.
- ``*`` and ``?`` never cross ``/``; ``**/`` matches any number of leading
  directories, ``/**/`` any number in the middle, and a trailing ``/**`` the
  whole subtree.

Owner tokens must be ``@user``, ``@org/team`` or an email address.  As on
GitHub, a rule with an invalid owner is reported and ignored when resolving
owners.  A valid rule with no owners makes the paths it wins unowned.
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
    "match_pattern",
    "normalize_path",
    "parse_codeowners",
    "resolve_owners",
]

_MAX_USERNAME_LENGTH = 39
_USER_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9])*$")
_TEAM_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9])*/[A-Za-z0-9][A-Za-z0-9_.-]*$")
_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+$")


@dataclass(frozen=True)
class CodeownersRule:
    """One CODEOWNERS line.  ``line`` is the 1-based line number."""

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
        return match_pattern(self.pattern, path)


@dataclass(frozen=True)
class CodeownersIssue:
    """A problem found by :func:`audit_codeowners`.

    ``kind`` is one of:

    - ``"invalid-owner"``: the rule has malformed owner tokens and is ignored;
    - ``"shadowed"``: the rule matches tracked files but every one of them is
      won by a later rule (a dead rule);
    - ``"unmatched"``: the rule matches no tracked file (also dead).
    """

    line: int
    kind: str
    message: str


@dataclass(frozen=True)
class CodeownersAudit:
    """Result of :func:`audit_codeowners`.

    ``owned`` and ``unowned`` partition the sorted, de-duplicated file list.
    ``owner_counts`` maps each owner to the number of owned files it wins,
    sorted by owner.  ``coverage_percent`` is ``100 * len(owned) / total``
    rounded to two decimals, and ``100.0`` when there are no files.
    """

    rules: tuple[CodeownersRule, ...]
    issues: tuple[CodeownersIssue, ...]
    owned: tuple[str, ...]
    unowned: tuple[str, ...]
    owner_counts: dict[str, int] = field(default_factory=dict)

    @property
    def total(self) -> int:
        return len(self.owned) + len(self.unowned)

    @property
    def coverage_percent(self) -> float:
        if not self.total:
            return 100.0
        return round(100.0 * len(self.owned) / self.total, 2)

    @property
    def dead_rules(self) -> tuple[CodeownersRule, ...]:
        """Valid rules that never win any tracked file."""
        dead_lines = {i.line for i in self.issues if i.kind in ("shadowed", "unmatched")}
        return tuple(rule for rule in self.rules if rule.line in dead_lines)

    @property
    def ok(self) -> bool:
        """``True`` when there are no issues and every file is owned."""
        return not self.issues and not self.unowned


def normalize_path(path: str) -> str:
    """Return ``path`` as a repository-relative POSIX path.

    Backslashes become ``/`` and leading ``./`` is dropped.  Raises
    ``ValueError`` for absolute paths, paths escaping the repository, and
    empty paths.
    """
    raw = path.replace("\\", "/")
    if PurePosixPath(raw).is_absolute() or PureWindowsPath(path).is_absolute():
        raise ValueError(f"path must be repository-relative: {path!r}")
    parts = [part for part in raw.split("/") if part not in ("", ".")]
    if ".." in parts:
        raise ValueError(f"path must stay inside the repository: {path!r}")
    if not parts:
        raise ValueError(f"empty repository path: {path!r}")
    return "/".join(parts)


def is_valid_owner(token: str) -> bool:
    """``True`` for ``@user``, ``@org/team`` or an email address."""
    if _USER_RE.match(token):
        return len(token) - 1 <= _MAX_USERNAME_LENGTH
    if _TEAM_RE.match(token):
        return token.index("/") - 1 <= _MAX_USERNAME_LENGTH
    return bool(_EMAIL_RE.match(token))


def parse_codeowners(content: str) -> tuple[CodeownersRule, ...]:
    """Parse CODEOWNERS text into rules in file order.

    Blank lines and comment lines are skipped.  Owner tokens are kept verbatim
    so the audit can report invalid ones.  Lines with a pattern but no owners
    are kept as rules that unown the paths they win.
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
                break  # inline comment: nothing after it is an owner
            owners.append(token)
        rules.append(CodeownersRule(number, pattern, tuple(owners)))
    return tuple(rules)


def match_pattern(pattern: str, path: str) -> bool:
    """Return ``True`` when CODEOWNERS ``pattern`` covers repository ``path``."""
    body = pattern[1:] if pattern.startswith("\\#") else pattern
    dir_only = body.endswith("/")
    body = body.strip("/") if dir_only else body.lstrip("/")
    if not body:
        return False
    anchored = pattern.startswith("/") or "/" in body
    regex = _compile(body, anchored)

    path = normalize_path(path)
    segments = path.split("/")
    # Ancestor directories: a pattern naming them owns everything beneath.
    ancestors = ["/".join(segments[:end]) for end in range(1, len(segments))]
    if body.split("/")[-1] == "*" and not dir_only:
        ancestors = []  # ``docs/*`` covers direct children only
    candidates = ancestors if dir_only else [*ancestors, path]
    return any(regex.fullmatch(candidate) for candidate in candidates)


def _compile(body: str, anchored: bool) -> re.Pattern[str]:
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


def resolve_owners(rules: Iterable[CodeownersRule], path: str) -> tuple[str, ...]:
    """Owners of ``path`` from the last matching valid rule.

    Returns ``()`` when no valid rule matches or the winning rule has no owners.
    """
    rule = _winning_rule(tuple(rules), normalize_path(path))
    return rule.owners if rule else ()


def _winning_rule(rules: tuple[CodeownersRule, ...], path: str) -> CodeownersRule | None:
    for rule in reversed(rules):
        if rule.is_valid and rule.matches(path):
            return rule
    return None


def audit_codeowners(content: str, files: Iterable[str]) -> CodeownersAudit:
    """Audit CODEOWNERS text against a repository file list.

    Reports:

    - ``invalid-owner`` for each rule with malformed owner tokens;
    - ``shadowed`` for each valid rule that matches files but never wins one;
    - ``unmatched`` for each valid rule that matches no file.

    Owned files are counted once per owner of their winning rule.
    """
    rules = parse_codeowners(content)
    paths = sorted({normalize_path(f) for f in files})

    issues = [
        CodeownersIssue(
            rule.line,
            "invalid-owner",
            f"{rule.pattern}: invalid owner(s) {', '.join(rule.invalid_owners)}",
        )
        for rule in rules
        if not rule.is_valid
    ]

    owned: list[str] = []
    unowned: list[str] = []
    owner_counts: dict[str, int] = {}
    winners: dict[str, CodeownersRule | None] = {}
    for path in paths:
        winner = _winning_rule(rules, path)
        winners[path] = winner
        if winner and winner.owners:
            owned.append(path)
            for owner in sorted(set(winner.owners)):
                owner_counts[owner] = owner_counts.get(owner, 0) + 1
        else:
            unowned.append(path)

    for rule in rules:
        if not rule.is_valid:
            continue
        matched = [path for path in paths if rule.matches(path)]
        if not matched:
            issues.append(
                CodeownersIssue(rule.line, "unmatched", f"{rule.pattern}: matches no tracked file")
            )
        elif all(winners[path] is not rule for path in matched):
            overriding = sorted({winners[p].line for p in matched if winners[p] is not None})
            lines = ", ".join(map(str, overriding))
            issues.append(
                CodeownersIssue(
                    rule.line,
                    "shadowed",
                    f"{rule.pattern}: every matching file is overridden by line(s) {lines}",
                )
            )

    issues.sort(key=lambda issue: (issue.line, issue.kind))
    return CodeownersAudit(
        rules=rules,
        issues=tuple(issues),
        owned=tuple(owned),
        unowned=tuple(unowned),
        owner_counts=dict(sorted(owner_counts.items())),
    )
