"""GitHub ``CODEOWNERS`` parser, path matcher, and unowned-file auditor.

- :func:`parse_codeowners` turns the file into ordered :class:`CodeownersRule`
  entries.  A ``#`` after the pattern starts an inline comment that runs to the
  end of the line; comment text is neither an owner nor an invalid owner.
- :func:`resolve_owners` applies GitHub's *last match wins* rule to one path.
  Rules with an invalid owner token are skipped entirely, and a matching rule
  with no owners makes the path unowned.
- :func:`audit_codeowners` resolves a list of repository files and reports
  invalid owner tokens and dead rules (rules that match tracked files but never
  win for any of them), plus deterministic per-owner file counts and coverage.

Pattern syntax (gitignore-style subset used by GitHub):

- a pattern with no ``/`` other than a trailing one is *unanchored* and matches
  at any depth; otherwise it is *anchored* to the repository root;
- a trailing ``/`` makes the pattern directory-only: it owns everything beneath
  matching directories, never a file of the same name;
- a non-directory pattern also owns everything beneath a matching directory,
  except when its last segment is a bare ``*`` (``docs/*`` owns direct children
  of ``docs`` only);
- ``*`` matches within one segment, ``?`` matches one non-``/`` character,
  ``**/`` matches zero or more directories anywhere, and a trailing ``/**``
  matches everything beneath.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from fractions import Fraction

__all__ = [
    "CodeownersAudit",
    "CodeownersIssue",
    "CodeownersRule",
    "audit_codeowners",
    "is_valid_owner",
    "normalize_path",
    "parse_codeowners",
    "resolve_owners",
]

_MAX_USERNAME_LENGTH = 39
_USER_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9])*$")
_TEAM_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9])*/[A-Za-z0-9][A-Za-z0-9_.-]*$")
_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+$")
_LINE_RE = re.compile(r"^(\S+)(.*)$")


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
        """``True`` when every owner token is valid (a rule with no owners is valid)."""
        return not self.invalid_owners

    def matches(self, path: str) -> bool:
        """Return ``True`` when the rule's pattern covers repository ``path``."""
        return _pattern_matches(self.pattern, normalize_path(path))


@dataclass(frozen=True)
class CodeownersIssue:
    """A problem found by :func:`audit_codeowners`.

    ``kind`` is ``"invalid-owner"`` or ``"dead-rule"``.
    """

    line: int
    kind: str
    message: str


@dataclass(frozen=True)
class CodeownersAudit:
    """Result of :func:`audit_codeowners`.

    ``owned`` and ``unowned`` partition the de-duplicated, sorted tracked paths.
    ``owner_counts`` maps each owner to the number of owned paths it wins, with
    keys in sorted order.  ``coverage`` is ``len(owned) / total`` as an exact
    fraction, and ``1`` when there are no tracked paths.
    """

    rules: tuple[CodeownersRule, ...]
    issues: tuple[CodeownersIssue, ...]
    owned: tuple[str, ...]
    unowned: tuple[str, ...]
    owner_counts: dict[str, int]

    @property
    def total(self) -> int:
        return len(self.owned) + len(self.unowned)

    @property
    def coverage(self) -> Fraction:
        if not self.total:
            return Fraction(1)
        return Fraction(len(self.owned), self.total)

    @property
    def coverage_percent(self) -> float:
        """Coverage as a percentage rounded to two decimals."""
        return round(float(self.coverage * 100), 2)

    @property
    def ok(self) -> bool:
        """``True`` when there are no issues and every tracked path is owned."""
        return not self.issues and not self.unowned


def is_valid_owner(token: str) -> bool:
    """Return ``True`` for ``@user``, ``@org/team``, or an email address."""
    if _USER_RE.match(token):
        return len(token) - 1 <= _MAX_USERNAME_LENGTH
    if _TEAM_RE.match(token):
        return token.index("/") - 1 <= _MAX_USERNAME_LENGTH
    return bool(_EMAIL_RE.match(token))


def normalize_path(path: str) -> str:
    """Return a repository-relative POSIX path with leading ``./`` or ``/`` removed."""
    path = path.replace("\\", "/")
    while path.startswith("./"):
        path = path[2:]
    return path.lstrip("/")


def parse_codeowners(content: str) -> tuple[CodeownersRule, ...]:
    """Parse ``CODEOWNERS`` text into rules in file order.

    Blank lines and lines whose first token starts with ``#`` are skipped.  For
    other lines, the first whitespace-separated token is the pattern (``\\#``
    escapes a leading ``#``), and an unescaped ``#`` after it starts an inline
    comment that ends the line.  The remaining tokens are owners, kept verbatim
    so invalid ones can be reported.
    """
    rules = []
    for number, raw in enumerate(content.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        match = _LINE_RE.match(line)
        assert match is not None  # line is non-empty and stripped
        pattern, rest = match.group(1), match.group(2)
        rest = rest.split("#", 1)[0]  # everything after '#' is a comment
        rules.append(CodeownersRule(number, pattern, tuple(rest.split())))
    return tuple(rules)


def resolve_owners(rules: Iterable[CodeownersRule], path: str) -> tuple[str, ...]:
    """Return the owners of ``path`` from the last matching valid rule.

    Returns ``()`` when no valid rule matches or the winning rule has no owners.
    """
    rule = _winning_rule(tuple(rules), normalize_path(path))
    return rule.owners if rule else ()


def audit_codeowners(content: str, tracked_paths: Iterable[str]) -> CodeownersAudit:
    """Audit ``CODEOWNERS`` text against the repository's tracked files.

    - each rule with an invalid owner token yields an ``invalid-owner`` issue;
    - a valid rule that matches tracked files but wins for none of them (every
      matching file is overridden by later rules) yields a ``dead-rule`` issue.
    """
    rules = parse_codeowners(content)
    paths = sorted({normalize_path(p) for p in tracked_paths} - {""})

    issues = [
        CodeownersIssue(
            rule.line,
            "invalid-owner",
            f"{rule.pattern}: invalid owner(s) {', '.join(rule.invalid_owners)}",
        )
        for rule in rules
        if not rule.is_valid
    ]

    owned, unowned = [], []
    owner_counts: dict[str, int] = {}
    winners: dict[str, CodeownersRule | None] = {}
    for path in paths:
        winner = _winning_rule(rules, path)
        winners[path] = winner
        if winner and winner.owners:
            owned.append(path)
            for owner in winner.owners:
                owner_counts[owner] = owner_counts.get(owner, 0) + 1
        else:
            unowned.append(path)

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
                    f"{rule.pattern}: every matching path is overridden by line(s) {lines}",
                )
            )

    issues.sort(key=lambda issue: (issue.line, issue.kind))
    return CodeownersAudit(
        rules,
        tuple(issues),
        tuple(owned),
        tuple(unowned),
        {owner: owner_counts[owner] for owner in sorted(owner_counts)},
    )


def _winning_rule(rules: tuple[CodeownersRule, ...], path: str) -> CodeownersRule | None:
    for rule in reversed(rules):
        if rule.is_valid and _pattern_matches(rule.pattern, path):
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

    segments = path.split("/")
    # Ancestor directories (not the file itself) are candidates: a pattern that
    # names a directory owns everything beneath it.  A bare trailing "*" only
    # covers direct children, so it never matches an ancestor directory.
    if not dir_only and body.split("/")[-1] == "*":
        candidates = []
    else:
        candidates = ["/".join(segments[:end]) for end in range(1, len(segments))]
    if not dir_only:
        candidates.append(path)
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
