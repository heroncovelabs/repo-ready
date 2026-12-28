"""GitHub ``CODEOWNERS`` parser, path matcher, and unowned-file coverage auditor.

- :func:`parse_codeowners` turns ``CODEOWNERS`` text into :class:`CodeownersRule`
  entries in file order.  A ``#`` token starts a comment that runs to the end
  of the line (``*.js @js #note``); ``\\#`` escapes a pattern beginning with
  ``#``.  Duplicate owners on one line are counted once.
- :func:`pattern_matches` implements the gitignore-style matching GitHub uses:
  a pattern with no ``/`` (other than a trailing one) matches at any depth,
  otherwise it is anchored at the repository root; a trailing ``/`` restricts
  it to directories (and so everything beneath them); ``*`` and ``?`` never
  cross ``/``; ``**/``, ``/**/`` and a trailing ``/**`` span any number of
  directories; a pattern whose last segment is a wildcard such as ``docs/*``
  only matches direct children.
- :func:`resolve_owners` applies *last match wins*.  A rule with an invalid
  owner handle is skipped when resolving; a matching rule with no owners
  makes the path unowned.
- :func:`audit_codeowners` reports invalid owners, dead rules (a valid rule
  that matches tracked paths but never wins for any of them, shadowed by later
  rules, or that matches no tracked path at all), per-owner file counts, and
  the coverage of tracked paths.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from fractions import Fraction

__all__ = [
    "CodeownersAudit",
    "CodeownersIssue",
    "CodeownersRule",
    "audit_codeowners",
    "is_valid_owner",
    "normalize_path",
    "parse_codeowners",
    "pattern_matches",
    "resolve_owners",
]

_MAX_NAME_LENGTH = 39
_USER_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9])*$")
_TEAM_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9])*/[A-Za-z0-9][A-Za-z0-9_.-]*$")
_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+$")


@dataclass(frozen=True)
class CodeownersRule:
    """One ``pattern owner...`` line.  ``line`` is the 1-based line number."""

    line: int
    pattern: str
    owners: tuple[str, ...]

    @property
    def invalid_owners(self) -> tuple[str, ...]:
        """Owner tokens that are neither ``@user``, ``@org/team`` nor an email."""
        return tuple(owner for owner in self.owners if not is_valid_owner(owner))

    @property
    def is_valid(self) -> bool:
        return not self.invalid_owners

    def matches(self, path: str) -> bool:
        return pattern_matches(self.pattern, path)


@dataclass(frozen=True)
class CodeownersIssue:
    """A problem found by :func:`audit_codeowners`.

    ``kind`` is ``"invalid-owner"``, ``"shadowed"`` (matches tracked paths but
    every one of them is won by a later rule) or ``"no-match"`` (matches no
    tracked path).  The last two are dead rules.
    """

    line: int
    kind: str
    message: str


@dataclass(frozen=True)
class CodeownersAudit:
    """Result of :func:`audit_codeowners`.

    ``owned`` and ``unowned`` partition the de-duplicated, sorted tracked paths.
    ``owner_counts`` is a sorted tuple of ``(owner, file_count)``; each owned
    file is counted once per owner that its winning rule names.
    ``coverage`` is an exact fraction (``1`` when there are no tracked paths)
    and ``coverage_percent`` is the same value as a percentage rounded to two
    decimal places.
    """

    rules: tuple[CodeownersRule, ...]
    issues: tuple[CodeownersIssue, ...]
    owned: tuple[str, ...]
    unowned: tuple[str, ...]
    owner_counts: tuple[tuple[str, int], ...] = field(default=())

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
        return round(float(self.coverage * 100), 2)

    @property
    def ok(self) -> bool:
        """``True`` when there are no issues and every tracked path is owned."""
        return not self.issues and not self.unowned


def is_valid_owner(token: str) -> bool:
    """Return ``True`` for ``@user``, ``@org/team`` or an email address."""
    if _USER_RE.match(token):
        return len(token) - 1 <= _MAX_NAME_LENGTH
    if _TEAM_RE.match(token):
        return token.index("/") - 1 <= _MAX_NAME_LENGTH
    return bool(_EMAIL_RE.match(token))


def parse_codeowners(content: str) -> tuple[CodeownersRule, ...]:
    """Parse ``CODEOWNERS`` text into rules in file order.

    Blank lines and comment-only lines are skipped.  Owners are kept verbatim
    (apart from de-duplication) so invalid ones can be reported.
    """
    rules: list[CodeownersRule] = []
    for number, raw in enumerate(content.splitlines(), start=1):
        tokens = raw.split()
        if not tokens or tokens[0].startswith("#"):
            continue
        pattern, *rest = tokens
        if pattern.startswith("\\#"):
            pattern = pattern[1:]
        owners: list[str] = []
        for token in rest:
            if token.startswith("#"):
                break  # inline comment: nothing after it is an owner
            if token not in owners:
                owners.append(token)
        rules.append(CodeownersRule(number, pattern, tuple(owners)))
    return tuple(rules)


def normalize_path(path: str) -> str:
    """Return a repository-relative path with ``./`` and ``/`` edges removed."""
    segments = [part for part in path.replace("\\", "/").split("/") if part not in ("", ".")]
    return "/".join(segments)


def _translate(glob: str) -> str:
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
        elif glob[i] == "[" and "]" in glob[i + 2 :]:
            end = glob.index("]", i + 2)
            body = glob[i + 1 : end]
            if body.startswith("!"):
                body = "^" + body[1:]
            out.append("[" + body.replace("\\", "\\\\") + "]")
            i = end + 1
        else:
            out.append(re.escape(glob[i]))
            i += 1
    return "".join(out)


def _compile(pattern: str) -> tuple[re.Pattern[str], bool, bool]:
    """Return ``(regex, dir_only, ancestors_match)`` for a CODEOWNERS pattern."""
    body = pattern
    dir_only = body.endswith("/")
    if dir_only:
        body = body[:-1]
    if not body:
        body = "**"
    anchored = "/" in body
    if body.startswith("/"):
        body = body[1:]
    last = body.rsplit("/", 1)[-1]
    wildcard_last = ("*" in last or "?" in last) and last != "**"
    regex = _translate(body)
    if not anchored:
        regex = "(?:.*/)?" + regex
    # A directory match owns its contents, except that a final wildcard such
    # as ``docs/*`` only reaches direct children.
    ancestors_match = dir_only or not wildcard_last
    return re.compile(regex), dir_only, ancestors_match


def pattern_matches(pattern: str, path: str) -> bool:
    """Return ``True`` when the CODEOWNERS ``pattern`` covers repository ``path``."""
    segments = normalize_path(path).split("/")
    if not segments or segments == [""]:
        return False
    regex, dir_only, ancestors_match = _compile(pattern)
    if not dir_only and regex.fullmatch("/".join(segments)):
        return True
    if ancestors_match:
        for k in range(1, len(segments)):
            if regex.fullmatch("/".join(segments[:k])):
                return True
    return False


def _winning_rule(rules: Iterable[CodeownersRule], path: str) -> CodeownersRule | None:
    winner = None
    for rule in rules:
        if rule.is_valid and pattern_matches(rule.pattern, path):
            winner = rule
    return winner


def resolve_owners(rules: Iterable[CodeownersRule], path: str) -> tuple[str, ...]:
    """Return the owners of ``path`` from the last matching valid rule.

    Returns ``()`` when no valid rule matches or the winning rule names no
    owners.
    """
    rule = _winning_rule(tuple(rules), normalize_path(path))
    return rule.owners if rule else ()


def audit_codeowners(content: str, tracked_paths: Iterable[str]) -> CodeownersAudit:
    """Audit ``CODEOWNERS`` text against the repository's tracked paths."""
    rules = parse_codeowners(content)
    paths = sorted({normalize_path(p) for p in tracked_paths} - {""})

    issues: list[CodeownersIssue] = []
    for rule in rules:
        if rule.invalid_owners:
            issues.append(
                CodeownersIssue(
                    rule.line,
                    "invalid-owner",
                    f"invalid owner(s) {', '.join(rule.invalid_owners)} for pattern {rule.pattern}",
                )
            )

    winners = {path: _winning_rule(rules, path) for path in paths}
    used = {rule.line for rule in winners.values() if rule is not None}
    for rule in rules:
        if not rule.is_valid or rule.line in used:
            continue
        if any(pattern_matches(rule.pattern, path) for path in paths):
            issues.append(
                CodeownersIssue(
                    rule.line,
                    "shadowed",
                    f"rule for {rule.pattern} is shadowed by later rules for every matched path",
                )
            )
        else:
            issues.append(
                CodeownersIssue(
                    rule.line,
                    "no-match",
                    f"rule for {rule.pattern} matches no tracked path",
                )
            )
    issues.sort(key=lambda issue: (issue.line, issue.kind))

    owned: list[str] = []
    unowned: list[str] = []
    counts: dict[str, int] = {}
    for path in paths:
        rule = winners[path]
        if rule is None or not rule.owners:
            unowned.append(path)
            continue
        owned.append(path)
        for owner in rule.owners:
            counts[owner] = counts.get(owner, 0) + 1

    return CodeownersAudit(
        rules=rules,
        issues=tuple(issues),
        owned=tuple(owned),
        unowned=tuple(unowned),
        owner_counts=tuple(sorted(counts.items())),
    )
