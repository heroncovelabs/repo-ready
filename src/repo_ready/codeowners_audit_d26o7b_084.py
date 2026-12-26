"""Parse GitHub ``CODEOWNERS`` files, resolve owners, and audit coverage.

- :func:`parse_codeowners` turns the file text into ordered
  :class:`CodeownersRule` entries. Blank lines and comment lines are skipped,
  and a ``#`` that starts a whitespace-delimited token ends the rule (an inline
  comment). ``\\#`` escapes a pattern that starts with ``#``.
- :func:`pattern_matches` applies one pattern to a repository path using the
  gitignore-style subset GitHub supports:

  * a pattern with no ``/`` (other than a trailing one) matches at any depth;
    a pattern with a ``/`` at the start or in the middle is anchored at the
    repository root (a leading ``/`` is stripped);
  * a trailing ``/`` makes the pattern match directories only, so it owns
    everything beneath them;
  * a pattern naming a directory also owns everything beneath it, except that a
    final ``*`` segment (``docs/*``) only matches direct children;
  * ``*`` and ``?`` never cross ``/``; ``**/`` at the start or after a ``/``
    spans any number of directories; a trailing ``/**`` matches everything
    beneath a directory.

- :func:`resolve_owners` applies *last match wins*. Rules with invalid owner
  tokens are ignored when resolving, and a winning rule without owners leaves
  the path unowned.
- :func:`audit_codeowners` reports invalid owner handles, shadowed (dead) rules
  that win no tracked path, unowned paths, per-owner file counts, and coverage.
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
    "pattern_matches",
    "resolve_owners",
]

_MAX_USERNAME_LENGTH = 39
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
        """Owner tokens that are neither a ``@user``, ``@org/team`` nor email."""
        return tuple(owner for owner in self.owners if not is_valid_owner(owner))

    @property
    def is_valid(self) -> bool:
        return not self.invalid_owners

    def matches(self, path: str) -> bool:
        return pattern_matches(self.pattern, path)


@dataclass(frozen=True)
class CodeownersIssue:
    """A problem found by :func:`audit_codeowners`.

    ``kind`` is ``"invalid-owner"`` or ``"shadowed"``. A shadowed rule matches
    at least one tracked path but wins for none, so it is dead.
    """

    line: int
    kind: str
    message: str


@dataclass(frozen=True)
class CodeownersAudit:
    """Result of :func:`audit_codeowners`.

    ``owned`` and ``unowned`` partition the de-duplicated, sorted tracked paths.
    ``owner_counts`` maps each owner to the number of owned files it wins,
    sorted by owner name; a file with several owners counts for each of them.
    ``coverage`` is ``len(owned) / total`` as an exact fraction (``1`` when there
    are no tracked paths); ``coverage_percent`` is that value times 100, rounded
    to two decimals.
    """

    rules: tuple[CodeownersRule, ...]
    issues: tuple[CodeownersIssue, ...]
    owned: tuple[str, ...]
    unowned: tuple[str, ...]
    owner_counts: tuple[tuple[str, int], ...]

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
        """``True`` when there are no issues and every path is owned."""
        return not self.issues and not self.unowned


def is_valid_owner(token: str) -> bool:
    """Return ``True`` for ``@user``, ``@org/team``, or an email address."""
    if _USER_RE.match(token):
        return len(token) - 1 <= _MAX_USERNAME_LENGTH
    if _TEAM_RE.match(token):
        return token.index("/") - 1 <= _MAX_USERNAME_LENGTH
    return bool(_EMAIL_RE.match(token))


def normalize_path(path: str) -> str:
    """Return ``path`` as a repository-relative POSIX path without ``./`` or ``/``."""
    path = path.strip()
    while path.startswith("./") or path.startswith("/"):
        path = path[2:] if path.startswith("./") else path[1:]
    return path


def parse_codeowners(content: str) -> tuple[CodeownersRule, ...]:
    """Parse ``CODEOWNERS`` text into rules in file order.

    Owner tokens are kept verbatim so invalid ones can be reported. Anything from
    an unescaped ``#`` token onward is a comment and is discarded, including any
    text after it that looks like an owner.
    """
    rules = []
    for number, raw in enumerate(content.splitlines(), start=1):
        tokens = []
        for token in raw.split():
            if token.startswith("#"):
                break
            tokens.append(token)
        if not tokens:
            continue
        pattern, *owners = tokens
        rules.append(CodeownersRule(number, pattern, tuple(owners)))
    return tuple(rules)


def pattern_matches(pattern: str, path: str) -> bool:
    """Return ``True`` when the CODEOWNERS ``pattern`` covers repository ``path``."""
    path = normalize_path(path)
    if not path:
        return False
    body = pattern[1:] if pattern.startswith("\\#") else pattern
    dir_only = body.endswith("/")
    if dir_only:
        body = body.rstrip("/")
    anchored = body.startswith("/") or "/" in body
    body = body.lstrip("/")
    if not body:
        return False

    regex = _compile(body, anchored)
    parts = path.split("/")
    ancestors = ["/".join(parts[:end]) for end in range(1, len(parts))]
    if dir_only:
        candidates = ancestors
    else:
        # A final "*" names direct children only, so it never claims a
        # directory's contents through an ancestor.
        direct_only = body == "*" or body.endswith("/*")
        candidates = [path] if direct_only else ancestors + [path]
    return any(regex.fullmatch(candidate) for candidate in candidates)


def resolve_owners(rules: Iterable[CodeownersRule], path: str) -> tuple[str, ...]:
    """Return the owners of ``path`` from the last matching valid rule.

    Returns ``()`` when no valid rule matches or the winning rule has no owners.
    """
    rule = _winning_rule(tuple(rules), normalize_path(path))
    return rule.owners if rule else ()


def audit_codeowners(content: str, tracked_paths: Iterable[str]) -> CodeownersAudit:
    """Audit ``CODEOWNERS`` text against the repository's tracked paths."""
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

    owned: list[str] = []
    unowned: list[str] = []
    winners: dict[str, CodeownersRule | None] = {}
    counts: dict[str, int] = {}
    for path in paths:
        rule = _winning_rule(rules, path)
        winners[path] = rule
        if rule is None:
            unowned.append(path)
            continue
        if rule.owners:
            owned.append(path)
            for owner in rule.owners:
                counts[owner] = counts.get(owner, 0) + 1
        else:
            unowned.append(path)

    for rule in rules:
        if not rule.is_valid:
            continue
        matched = [path for path in paths if rule.matches(path)]
        if not matched or any(winners.get(path) is rule for path in matched):
            continue
        overriding = sorted({winners[path].line for path in matched if winners[path] is not None})
        if overriding:
            detail = f"every matching path is overridden by line(s) {', '.join(map(str, overriding))}"
        else:
            detail = "no matching path is owned by it"
        issues.append(CodeownersIssue(rule.line, "shadowed", f"{rule.pattern}: {detail}"))

    issues.sort(key=lambda issue: (issue.line, issue.kind))
    return CodeownersAudit(
        rules=rules,
        issues=tuple(issues),
        owned=tuple(owned),
        unowned=tuple(unowned),
        owner_counts=tuple(sorted(counts.items())),
    )


def _winning_rule(rules: tuple[CodeownersRule, ...], path: str) -> CodeownersRule | None:
    for rule in reversed(rules):
        if rule.is_valid and rule.matches(path):
            return rule
    return None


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
        elif body[i] == "\\" and i + 1 < len(body):
            out.append(re.escape(body[i + 1]))
            i += 2
        else:
            out.append(re.escape(body[i]))
            i += 1
    return re.compile("".join(out))
