"""GitHub ``CODEOWNERS`` parser, path matcher, and unowned-file coverage auditor.

- :func:`parse_codeowners` turns the file text into ordered
  :class:`CodeownersRule` entries.  A ``#`` token starts an inline comment that
  runs to the end of the line; ``\\#`` escapes a pattern beginning with ``#``.
- :func:`resolve_owners` returns the owners of one path using GitHub's
  *last match wins* precedence.
- :func:`audit_codeowners` resolves every tracked path and reports unowned
  paths, shadowed (dead) rules, and invalid owner handles, together with
  deterministic per-owner file counts and the coverage ratio.

Pattern semantics (gitignore-style subset used by GitHub):

- a pattern without a ``/`` (other than a trailing one) matches at any depth;
  otherwise it is anchored at the repository root;
- a pattern also owns everything beneath a matching directory, except that a
  final ``*`` segment (``docs/*``) only matches direct children;
- a trailing ``/`` makes the pattern match directories only;
- ``*`` and ``?`` never cross ``/``; ``**/`` and ``/**`` span any number of
  directories.

A rule with an invalid owner handle is skipped when resolving, as on GitHub.
A rule with no owners makes the paths it wins unowned.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import PurePosixPath, PureWindowsPath

__all__ = [
    "CodeownersRule",
    "CodeownersIssue",
    "CodeownersAudit",
    "is_valid_owner",
    "parse_codeowners",
    "resolve_owners",
    "audit_codeowners",
]

_MAX_USERNAME_LENGTH = 39
_USER_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9])*$")
_TEAM_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9])*/[A-Za-z0-9][A-Za-z0-9_.-]*$")
_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+$")


@dataclass(frozen=True)
class CodeownersRule:
    """One ``pattern owner...`` line.

    ``line`` is the 1-based line number.  ``owners`` holds the owner tokens in
    file order with duplicates removed; an inline comment contributes nothing.
    """

    line: int
    pattern: str
    owners: tuple[str, ...]

    @property
    def invalid_owners(self) -> tuple[str, ...]:
        """Owner tokens that are neither a user, a team, nor an email."""
        return tuple(owner for owner in self.owners if not is_valid_owner(owner))

    @property
    def is_usable(self) -> bool:
        """``True`` when the rule takes part in resolution (no invalid owner)."""
        return not self.invalid_owners

    def matches(self, path: str) -> bool:
        """Return ``True`` when this rule's pattern covers repository ``path``."""
        return _pattern_matches(self.pattern, _normalize(path))


@dataclass(frozen=True)
class CodeownersIssue:
    """A problem found by :func:`audit_codeowners`.

    ``kind`` is ``"invalid-owner"`` or ``"shadowed"`` (a dead rule: it matches
    tracked paths but is overridden by later rules for every one of them).
    """

    line: int
    kind: str
    message: str


@dataclass(frozen=True)
class CodeownersAudit:
    """Result of :func:`audit_codeowners`.

    ``owned`` and ``unowned`` partition the de-duplicated, sorted tracked
    paths.  ``owner_file_counts`` maps each owner to the number of owned files
    it covers (each file counts once per owner), sorted by owner.
    """

    rules: tuple[CodeownersRule, ...]
    issues: tuple[CodeownersIssue, ...]
    owned: tuple[str, ...]
    unowned: tuple[str, ...]
    owner_file_counts: tuple[tuple[str, int], ...] = field(default=())

    @property
    def total(self) -> int:
        return len(self.owned) + len(self.unowned)

    @property
    def coverage(self) -> Fraction:
        """Exact share of tracked paths that have an owner (``1`` if none)."""
        if not self.total:
            return Fraction(1)
        return Fraction(len(self.owned), self.total)

    @property
    def coverage_percent(self) -> float:
        """:attr:`coverage` as a percentage rounded to two decimals."""
        return round(float(self.coverage * 100), 2)

    @property
    def ok(self) -> bool:
        """``True`` when there are no issues and every path is owned."""
        return not self.issues and not self.unowned


def is_valid_owner(token: str) -> bool:
    """Return ``True`` for ``@user``, ``@org/team``, or an email address."""
    if _USER_RE.match(token):
        return len(token) - 1 <= _MAX_USERNAME_LENGTH
    if _TEAM_RE.match(token):
        return token.index("/") - 1 <= _MAX_USERNAME_LENGTH
    return bool(_EMAIL_RE.match(token))


def parse_codeowners(content: str) -> tuple[CodeownersRule, ...]:
    """Parse ``CODEOWNERS`` text into rules in file order.

    Blank lines and lines whose first token starts with ``#`` are skipped.  On
    other lines the first token containing no ``#`` prefix is the pattern; a
    token starting with ``#`` ends the owner list, so an inline comment's words
    are never read as owners.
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
            if token not in owners:
                owners.append(token)
        rules.append(CodeownersRule(number, pattern, tuple(owners)))
    return tuple(rules)


def resolve_owners(rules: Iterable[CodeownersRule], path: str) -> tuple[str, ...]:
    """Return the owners of ``path`` from the last matching usable rule.

    Returns ``()`` when no usable rule matches or the winning rule has no
    owners.
    """
    rule = _winning_rule(tuple(rules), _normalize(path))
    return rule.owners if rule else ()


def audit_codeowners(content: str, tracked_paths: Iterable[str]) -> CodeownersAudit:
    """Audit ``CODEOWNERS`` text against the repository's tracked paths.

    - ``invalid-owner``: a rule has malformed owner tokens (it is then skipped
      for resolution).
    - ``shadowed``: a usable rule matches tracked paths but wins for none of
      them because later rules override it everywhere.
    """
    rules = parse_codeowners(content)
    paths = sorted({_normalize(path) for path in tracked_paths})

    issues = [
        CodeownersIssue(
            rule.line,
            "invalid-owner",
            f"{rule.pattern}: invalid owner(s) {', '.join(rule.invalid_owners)}",
        )
        for rule in rules
        if rule.invalid_owners
    ]

    owned: list[str] = []
    unowned: list[str] = []
    winners: dict[str, CodeownersRule | None] = {}
    for path in paths:
        winner = _winning_rule(rules, path)
        winners[path] = winner
        if winner and winner.owners:
            owned.append(path)
        else:
            unowned.append(path)

    for rule in rules:
        if not rule.is_usable:
            continue
        matched = [path for path in paths if rule.matches(path)]
        if matched and all(winners[path] is not rule for path in matched):
            overriding = sorted({winners[path].line for path in matched if winners[path]})
            lines = ", ".join(map(str, overriding))
            issues.append(
                CodeownersIssue(
                    rule.line,
                    "shadowed",
                    f"{rule.pattern}: every matching path is overridden by line(s) {lines}",
                )
            )

    issues.sort(key=lambda issue: (issue.line, issue.kind))

    counts: Counter[str] = Counter()
    for path in owned:
        winner = winners[path]
        assert winner is not None
        counts.update(winner.owners)
    owner_file_counts = tuple(sorted(counts.items()))

    return CodeownersAudit(
        rules,
        tuple(issues),
        tuple(owned),
        tuple(unowned),
        owner_file_counts,
    )


def _normalize(path: str) -> str:
    """Return ``path`` as a repository-relative POSIX path or raise ``ValueError``."""
    posix = PurePosixPath(path.replace("\\", "/"))
    if posix.is_absolute() or PureWindowsPath(path).is_absolute():
        raise ValueError(f"path must be repository-relative: {path!r}")
    if ".." in posix.parts:
        raise ValueError(f"path must stay inside the repository: {path!r}")
    return posix.as_posix()


def _winning_rule(rules: tuple[CodeownersRule, ...], path: str) -> CodeownersRule | None:
    for rule in reversed(rules):
        if rule.is_usable and _pattern_matches(rule.pattern, path):
            return rule
    return None


def _pattern_matches(pattern: str, path: str) -> bool:
    body = pattern[1:] if pattern.startswith("\\#") else pattern
    dir_only = body.endswith("/")
    body = body.strip("/") if dir_only else body.lstrip("/")
    if not body:
        return False
    anchored = pattern.startswith("/") or "/" in body
    regex = _compile(body, anchored)

    parts = path.split("/")
    # Directory prefixes of the path, shallowest first, then the path itself.
    candidates = ["/".join(parts[:end]) for end in range(1, len(parts))]
    if body == "*" or body.endswith("/*"):
        # A final "*" segment only matches direct children, not deeper paths.
        candidates = []
    if not dir_only:
        # A directory-only pattern never matches a file with the same name.
        candidates.append(path)
    return any(regex.fullmatch(candidate) for candidate in candidates)


def _compile(body: str, anchored: bool) -> re.Pattern[str]:
    if body == "**":
        return re.compile(".*")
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
