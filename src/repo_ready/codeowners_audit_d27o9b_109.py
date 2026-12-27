"""GitHub CODEOWNERS parser, path matcher, and unowned-file coverage auditor.

- :func:`parse_rules` reads ``CODEOWNERS`` text into :class:`Rule` objects in
  file order.  Blank lines and comments are skipped.  A token starting with
  ``#`` begins an inline comment that ends the line, so it contributes neither
  owners nor invalid owners.  ``\\#`` escapes a pattern starting with ``#``.
- :func:`winning_rule` / :func:`owners_for` apply *last match wins*.  A rule
  with an invalid owner token is ignored when resolving, as on GitHub.
- :func:`audit` resolves owners for a file list and reports invalid owner
  handles, dead rules (``shadowed`` when overridden, ``dead`` when they match
  no tracked file), unowned files, per-owner file counts and coverage.

Pattern semantics (gitignore-style subset used by GitHub):

- without a ``/`` (other than a trailing one) a pattern matches at any depth;
  otherwise it is anchored at the repository root;
- a trailing ``/`` restricts the pattern to directories, which own everything
  beneath them;
- a pattern naming a directory owns everything beneath it, except that a final
  ``*`` segment only matches direct children (``docs/*``);
- ``*`` and ``?`` never cross ``/``; ``**/`` spans any number of directories
  and a trailing ``/**`` matches everything beneath a directory.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import PurePosixPath, PureWindowsPath

__all__ = [
    "AuditReport",
    "Issue",
    "Rule",
    "audit",
    "is_valid_owner",
    "normalize_path",
    "owners_for",
    "parse_rules",
    "winning_rule",
]

_MAX_NAME_LENGTH = 39
_USER_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9])*$")
_TEAM_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9])*/[A-Za-z0-9][A-Za-z0-9_.-]*$")
_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+$")


@dataclass(frozen=True)
class Rule:
    """One ``pattern owner...`` line; ``line`` is its 1-based line number."""

    line: int
    pattern: str
    owners: tuple[str, ...]

    @property
    def invalid_owners(self) -> tuple[str, ...]:
        return tuple(owner for owner in self.owners if not is_valid_owner(owner))

    @property
    def is_valid(self) -> bool:
        """``True`` when every owner token is a valid user, team, or email."""
        return not self.invalid_owners

    def matches(self, path: str) -> bool:
        return _compiled(self.pattern).matches(path)


@dataclass(frozen=True)
class Issue:
    """A problem found by :func:`audit`.

    ``kind`` is ``"invalid-owner"``, ``"shadowed"`` (matches tracked files but
    every one is overridden by a later rule) or ``"dead"`` (matches no tracked
    file).
    """

    line: int
    kind: str
    message: str


@dataclass(frozen=True)
class AuditReport:
    """Result of :func:`audit`.

    ``owned`` and ``unowned`` partition the de-duplicated, sorted tracked
    paths.  ``owner_counts`` maps each owner (sorted by name) to the number of
    files it owns through the winning rule.  ``coverage_percent`` is the
    exact owned share as a percentage, rounded to two decimals; it is ``100``
    when there are no tracked paths.
    """

    rules: tuple[Rule, ...]
    issues: tuple[Issue, ...]
    owned: tuple[str, ...]
    unowned: tuple[str, ...]
    owner_counts: tuple[tuple[str, int], ...] = field(default=())

    @property
    def total(self) -> int:
        return len(self.owned) + len(self.unowned)

    @property
    def coverage(self) -> Fraction:
        return Fraction(len(self.owned), self.total) if self.total else Fraction(1)

    @property
    def coverage_percent(self) -> float:
        return round(float(self.coverage * 100), 2)

    @property
    def ok(self) -> bool:
        return not self.issues and not self.unowned


def is_valid_owner(token: str) -> bool:
    """Return ``True`` for ``@user``, ``@org/team``, or an email address."""
    if _USER_RE.match(token):
        return len(token) - 1 <= _MAX_NAME_LENGTH
    if _TEAM_RE.match(token):
        return token.index("/") - 1 <= _MAX_NAME_LENGTH
    return bool(_EMAIL_RE.match(token))


def normalize_path(path: str) -> str:
    """Return ``path`` as a repository-relative POSIX path.

    Raises ``ValueError`` for absolute paths or paths escaping the repository.
    """
    posix = PurePosixPath(path.replace("\\", "/"))
    if posix.is_absolute() or PureWindowsPath(path).is_absolute():
        raise ValueError(f"path must be repository-relative: {path!r}")
    if ".." in posix.parts:
        raise ValueError(f"path must stay inside the repository: {path!r}")
    return posix.as_posix()


def parse_rules(content: str) -> tuple[Rule, ...]:
    """Parse ``CODEOWNERS`` text into rules in file order."""
    rules = []
    for number, raw in enumerate(content.splitlines(), start=1):
        tokens = raw.split()
        if not tokens or tokens[0].startswith("#"):
            continue
        pattern, *rest = tokens
        owners = []
        for token in rest:
            if token.startswith("#"):
                break  # inline comment: the remainder of the line is ignored
            owners.append(token)
        rules.append(Rule(number, pattern, tuple(owners)))
    return tuple(rules)


def winning_rule(rules: Iterable[Rule], path: str) -> Rule | None:
    """Return the last valid rule matching ``path`` (last match wins)."""
    path = normalize_path(path)
    for rule in reversed(tuple(rules)):
        if rule.is_valid and rule.matches(path):
            return rule
    return None


def owners_for(rules: Iterable[Rule], path: str) -> tuple[str, ...]:
    """Return the owners of ``path``; ``()`` when unowned."""
    rule = winning_rule(rules, path)
    return rule.owners if rule else ()


def audit(content: str, tracked_paths: Iterable[str]) -> AuditReport:
    """Audit ``CODEOWNERS`` text against the tracked file list."""
    rules = parse_rules(content)
    paths = sorted({normalize_path(p) for p in tracked_paths})

    issues = [
        Issue(
            rule.line,
            "invalid-owner",
            f"{rule.pattern}: invalid owner(s) {', '.join(rule.invalid_owners)}",
        )
        for rule in rules
        if not rule.is_valid
    ]

    owned, unowned = [], []
    winners: dict[str, Rule] = {}
    counts: dict[str, int] = {}
    for path in paths:
        rule = winning_rule(rules, path)
        if rule is None or not rule.owners:
            unowned.append(path)
            continue
        owned.append(path)
        winners[path] = rule
        for owner in rule.owners:
            counts[owner] = counts.get(owner, 0) + 1

    for rule in rules:
        if not rule.is_valid:
            continue
        matched = [path for path in paths if rule.matches(path)]
        if not matched:
            issues.append(
                Issue(rule.line, "dead", f"{rule.pattern}: matches no tracked file")
            )
        elif all(winners.get(path) is not rule for path in matched):
            overriding = sorted({winners[p].line for p in matched if p in winners})
            lines = ", ".join(map(str, overriding))
            issues.append(
                Issue(
                    rule.line,
                    "shadowed",
                    f"{rule.pattern}: every matching file is overridden by line(s) {lines}",
                )
            )

    issues.sort(key=lambda issue: (issue.line, issue.kind))
    return AuditReport(
        rules=rules,
        issues=tuple(issues),
        owned=tuple(owned),
        unowned=tuple(unowned),
        owner_counts=tuple(sorted(counts.items())),
    )


# ---------------------------------------------------------------------------
# pattern matching


class _Pattern:
    def __init__(self, pattern: str) -> None:
        body = pattern[2:] if pattern.startswith("\\#") else pattern
        self.dir_only = body.endswith("/")
        body = body.rstrip("/") if self.dir_only else body
        anchored = body.startswith("/") or "/" in body
        body = body.lstrip("/")
        self.empty = not body
        # A final "*" segment matches direct children only (docs/*), so it
        # does not own the directories' contents beneath it.
        self.direct_only = body == "*" or body.endswith("/*")
        self.regex = re.compile(("" if anchored else r"(?:.*/)?") + _glob_to_regex(body))

    def matches(self, path: str) -> bool:
        if self.empty:
            return False
        parts = path.split("/")
        candidates = []
        if not self.direct_only or self.dir_only:
            candidates = ["/".join(parts[:end]) for end in range(1, len(parts))]
        if not self.dir_only:
            candidates.append(path)
        return any(self.regex.fullmatch(c) for c in candidates)


def _glob_to_regex(body: str) -> str:
    out: list[str] = []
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
    return "".join(out)


_cache: dict[str, _Pattern] = {}


def _compiled(pattern: str) -> _Pattern:
    compiled = _cache.get(pattern)
    if compiled is None:
        compiled = _cache[pattern] = _Pattern(pattern)
    return compiled
