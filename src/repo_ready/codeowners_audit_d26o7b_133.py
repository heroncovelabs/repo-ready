"""GitHub CODEOWNERS parser, path matcher, and unowned-file coverage auditor.

- :func:`parse_codeowners` turns ``CODEOWNERS`` text into ordered
  :class:`CodeownersRule` entries.  Blank lines and ``#`` comments are dropped.
  A ``#`` token after the pattern ends the owner list, so
  ``*.js @js-owner #note`` owns ``*.js`` by ``@js-owner`` only.  ``\\#`` escapes
  a pattern that starts with ``#``.
- :func:`resolve_owners` applies *last match wins*: the last rule whose pattern
  matches the path decides the owners.  A matching rule without owners leaves
  the path unowned.  Rules with an invalid owner handle are not applied.
- :func:`audit_codeowners` resolves every tracked path and reports unowned
  paths, per-owner file counts, coverage, invalid owner handles, shadowed rules
  (they match tracked files but never win), and unmatched rules (they match no
  tracked file).

Pattern semantics (gitignore-style subset used by GitHub):

- a pattern without a ``/`` (other than a trailing one) matches at any depth;
  otherwise it is anchored at the repository root;
- a trailing ``/`` matches directories only, and their contents are owned;
- a pattern naming a directory also owns everything beneath it, except that a
  final ``*`` segment (``docs/*``) only matches direct children;
- ``*`` and ``?`` never cross ``/``; ``**/`` and ``/**`` span any depth.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import PurePosixPath, PureWindowsPath

_MAX_NAME_LENGTH = 39
_USER_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9])*$")
_TEAM_RE = re.compile(r"^@([A-Za-z0-9](?:-?[A-Za-z0-9])*)/[A-Za-z0-9][A-Za-z0-9_.-]*$")
_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+$")


@dataclass(frozen=True)
class CodeownersRule:
    """One ``pattern owner...`` line; ``line`` is its 1-based line number."""

    line: int
    pattern: str
    owners: tuple[str, ...]

    @property
    def invalid_owners(self) -> tuple[str, ...]:
        """Owner tokens that are not a valid user, team, or email."""
        return tuple(owner for owner in self.owners if not is_valid_owner(owner))

    @property
    def applies(self) -> bool:
        """``True`` when the rule takes part in resolution (no invalid owners)."""
        return not self.invalid_owners

    def matches(self, path: str) -> bool:
        """``True`` when the rule's pattern matches repository-relative ``path``."""
        return pattern_matches(self.pattern, path)


@dataclass(frozen=True)
class CodeownersIssue:
    """A finding from :func:`audit_codeowners`.

    ``kind`` is ``"invalid-owner"``, ``"shadowed"`` (matches tracked files but
    every one is overridden by a later rule), or ``"unmatched"`` (matches no
    tracked file).
    """

    line: int
    kind: str
    message: str


@dataclass(frozen=True)
class CodeownersAuditReport:
    """Result of :func:`audit_codeowners`.

    ``owned_paths`` and ``unowned_paths`` partition the sorted, de-duplicated
    tracked paths.  ``owner_counts`` maps each valid owner to the number of
    owned files it wins, sorted by owner name.  ``coverage_percent`` is the
    owned share rounded to two decimals (``100.0`` when there are no files).
    """

    rules: tuple[CodeownersRule, ...]
    issues: tuple[CodeownersIssue, ...]
    owned_paths: tuple[str, ...]
    unowned_paths: tuple[str, ...]
    owner_counts: tuple[tuple[str, int], ...] = field(default=())

    @property
    def total_files(self) -> int:
        return len(self.owned_paths) + len(self.unowned_paths)

    @property
    def coverage_percent(self) -> float:
        if not self.total_files:
            return 100.0
        return round(100.0 * len(self.owned_paths) / self.total_files, 2)

    @property
    def ok(self) -> bool:
        """``True`` when there are no issues and every file is owned."""
        return not self.issues and not self.unowned_paths


def is_valid_owner(token: str) -> bool:
    """``True`` for ``@user``, ``@org/team``, or an email address."""
    if _USER_RE.match(token):
        return len(token) - 1 <= _MAX_NAME_LENGTH
    team = _TEAM_RE.match(token)
    if team:
        return len(team.group(1)) <= _MAX_NAME_LENGTH
    return bool(_EMAIL_RE.match(token))


def parse_codeowners(content: str) -> tuple[CodeownersRule, ...]:
    """Parse ``CODEOWNERS`` text into rules in file order."""
    rules = []
    for number, raw in enumerate(content.splitlines(), start=1):
        tokens = raw.split()
        if not tokens or tokens[0].startswith("#"):
            continue
        pattern, *rest = tokens
        owners = []
        for token in rest:
            if token.startswith("#"):  # inline comment: nothing after it is an owner
                break
            owners.append(token)
        rules.append(CodeownersRule(number, pattern, tuple(owners)))
    return tuple(rules)


def normalize_path(path: str) -> str:
    """Return ``path`` as a repository-relative POSIX path.

    Raises ``ValueError`` for absolute paths or paths that escape the root.
    """
    posix = PurePosixPath(path.replace("\\", "/"))
    if posix.is_absolute() or PureWindowsPath(path).is_absolute():
        raise ValueError(f"path must be repository-relative: {path!r}")
    if ".." in posix.parts or posix.as_posix() in ("", "."):
        raise ValueError(f"path must name a file inside the repository: {path!r}")
    return posix.as_posix()


def resolve_owners(rules: Iterable[CodeownersRule], path: str) -> tuple[str, ...]:
    """Return the owners of ``path`` under last-match-wins.

    Returns ``()`` when no applicable rule matches or the winning rule has no
    owners.
    """
    winner = _winning_rule(tuple(rules), normalize_path(path))
    return winner.owners if winner else ()


def audit_codeowners(content: str, tracked_paths: Iterable[str]) -> CodeownersAuditReport:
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

    owned, unowned = [], []
    owner_totals: dict[str, int] = {}
    winners: dict[str, CodeownersRule] = {}
    for path in paths:
        winner = _winning_rule(rules, path)
        if winner is not None:
            winners[path] = winner
        if winner is not None and winner.owners:
            owned.append(path)
            for owner in sorted(set(winner.owners)):
                owner_totals[owner] = owner_totals.get(owner, 0) + 1
        else:
            unowned.append(path)

    for rule in rules:
        if not rule.applies:
            continue
        matched = [path for path in paths if rule.matches(path)]
        if not matched:
            issues.append(
                CodeownersIssue(rule.line, "unmatched", f"{rule.pattern}: matches no tracked file")
            )
        elif all(winners.get(path) is not rule for path in matched):
            overriding = sorted({winners[path].line for path in matched})
            lines = ", ".join(map(str, overriding))
            issues.append(
                CodeownersIssue(
                    rule.line,
                    "shadowed",
                    f"{rule.pattern}: every matching file is overridden by line(s) {lines}",
                )
            )

    issues.sort(key=lambda issue: (issue.line, issue.kind, issue.message))
    return CodeownersAuditReport(
        rules=rules,
        issues=tuple(issues),
        owned_paths=tuple(owned),
        unowned_paths=tuple(unowned),
        owner_counts=tuple(sorted(owner_totals.items())),
    )


def pattern_matches(pattern: str, path: str) -> bool:
    """``True`` when ``pattern`` matches ``path`` or one of its parent directories."""
    body = pattern[1:] if pattern.startswith("\\#") else pattern
    dir_only = body.endswith("/")
    body = body.rstrip("/")
    anchored = "/" in body
    body = body.lstrip("/")
    if not body:
        return False
    regex = _compile(body, anchored)

    segments = path.split("/")
    ancestors = ["/".join(segments[:end]) for end in range(1, len(segments))]
    if dir_only:
        candidates = ancestors
    elif body.split("/")[-1] == "*":
        # ``docs/*`` owns direct children only, not the contents of subdirectories.
        candidates = [path]
    else:
        candidates = ancestors + [path]
    return any(regex.fullmatch(candidate) for candidate in candidates)


def _winning_rule(rules: tuple[CodeownersRule, ...], path: str) -> CodeownersRule | None:
    for rule in reversed(rules):
        if rule.applies and rule.matches(path):
            return rule
    return None


def _compile(body: str, anchored: bool) -> re.Pattern[str]:
    out = [] if anchored else ["(?:.*/)?"]
    i = 0
    while i < len(body):
        if body.startswith("**/", i) and (i == 0 or body[i - 1] == "/"):
            out.append("(?:.*/)?")
            i += 3
        elif body.startswith("/**", i) and i + 3 == len(body):
            out.append("/.*")
            i += 3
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
