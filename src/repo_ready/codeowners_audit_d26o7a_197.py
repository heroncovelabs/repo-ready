"""GitHub ``CODEOWNERS`` parser, path matcher and unowned-file coverage auditor.

- :func:`parse_codeowners` turns the file text into ordered :class:`CodeownersRule`
  entries.  ``#`` starts a comment at the beginning of a line or at any token
  after the pattern (``*.js @js-owner #inline note``); ``\\#`` escapes a pattern
  that starts with ``#``.
- :func:`resolve_owners` applies GitHub's *last match wins* precedence.
- :func:`audit_codeowners` resolves every tracked path and reports unowned paths,
  shadowed (dead) rules and invalid owner handles, plus deterministic per-owner
  file counts and the coverage percentage.

Pattern rules (gitignore-style subset used by GitHub):

- a pattern without a ``/`` (other than a trailing one) matches at any depth;
  otherwise it is anchored at the repository root;
- a trailing ``/`` matches directories only, and then everything beneath them;
- a pattern that matches a directory also owns everything beneath it, except
  that a final ``*`` segment (``docs/*``) matches direct children only;
- ``*`` and ``?`` never cross ``/``; ``**/`` at the start or middle and a
  trailing ``/**`` span any number of directories.

As on GitHub, a line with an invalid owner is skipped when resolving owners and
is reported as an ``invalid-owner`` issue; a rule with no owners makes the paths
it wins unowned.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Optional

INVALID_OWNER = "invalid-owner"
SHADOWED = "shadowed"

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
        """Owner tokens that are neither a valid user, team nor email."""
        return tuple(owner for owner in self.owners if not is_valid_owner(owner))

    @property
    def is_valid(self) -> bool:
        """``True`` when every owner token is valid (rules with none are valid)."""
        return not self.invalid_owners

    def matches(self, path: str) -> bool:
        """``True`` when this rule's pattern matches the repository ``path``."""
        return pattern_matches(self.pattern, normalize_path(path))


@dataclass(frozen=True)
class CodeownersIssue:
    """A problem found by :func:`audit_codeowners`.

    ``kind`` is ``"invalid-owner"`` or ``"shadowed"``.  A shadowed rule is a dead
    rule: it matches tracked paths, but a later rule wins for all of them.
    """

    line: int
    kind: str
    message: str


@dataclass(frozen=True)
class CodeownersAudit:
    """Result of :func:`audit_codeowners`.

    ``owned`` and ``unowned`` partition the de-duplicated, sorted tracked paths.
    ``owner_counts`` maps each owner to the number of owned files it covers,
    sorted by owner name.  ``coverage`` is the exact fraction of owned paths
    (``1`` when there are none); ``coverage_percent`` is that fraction as a
    percentage rounded to two decimals.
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
    """``True`` for ``@user``, ``@org/team`` or an email address."""
    if _USER_RE.match(token):
        return len(token) - 1 <= _MAX_NAME_LENGTH
    team = _TEAM_RE.match(token)
    if team:
        return len(team.group(1)) <= _MAX_NAME_LENGTH
    return bool(_EMAIL_RE.match(token))


def parse_codeowners(content: str) -> tuple[CodeownersRule, ...]:
    """Parse ``CODEOWNERS`` text into rules in file order.

    Blank lines and comment lines are skipped.  Within a line, the first token
    starting with ``#`` (after the pattern) ends the rule, so it is no owner at
    all.  Owner tokens are kept verbatim so invalid ones can be reported.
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


def normalize_path(path: str) -> str:
    """Return ``path`` as a clean repository-relative POSIX path.

    Raises ``ValueError`` for absolute paths, paths escaping the repository with
    ``..``, and empty paths.
    """
    text = path.replace("\\", "/")
    if text.startswith("/") or re.match(r"^[A-Za-z]:", text):
        raise ValueError(f"path must be repository-relative: {path!r}")
    parts = [part for part in text.split("/") if part not in ("", ".")]
    if ".." in parts:
        raise ValueError(f"path must stay inside the repository: {path!r}")
    if not parts:
        raise ValueError(f"path must not be empty: {path!r}")
    return "/".join(parts)


def pattern_matches(pattern: str, path: str) -> bool:
    """``True`` when the CODEOWNERS ``pattern`` covers the normalized ``path``."""
    dir_only = pattern.endswith("/")
    body = pattern.strip("/") if dir_only else pattern.lstrip("/")
    if pattern.startswith("\\#"):
        body = pattern[1:]
    if not body:
        return False
    anchored = pattern.startswith("/") or "/" in body.rstrip("/")
    regex = _compile(body, anchored)

    segments = path.split("/")
    directories = ["/".join(segments[:end]) for end in range(1, len(segments))]
    if dir_only:
        return any(regex.fullmatch(directory) for directory in directories)
    if body == "*" or body.endswith("/*"):
        # A final ``*`` segment matches direct children only, never deeper paths.
        return bool(regex.fullmatch(path))
    return any(regex.fullmatch(candidate) for candidate in directories + [path])


def _compile(body: str, anchored: bool) -> re.Pattern[str]:
    if body == "**":
        return re.compile(".*")
    out: list[str] = [] if anchored else ["(?:.*/)?"]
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


def winning_rule(rules: Iterable[CodeownersRule], path: str) -> Optional[CodeownersRule]:
    """Return the last valid rule matching the normalized ``path``, if any."""
    for rule in reversed(tuple(rules)):
        if rule.is_valid and rule.matches(path):
            return rule
    return None


def resolve_owners(rules: Iterable[CodeownersRule], path: str) -> tuple[str, ...]:
    """Return the owners of ``path`` from the winning rule.

    Returns ``()`` when no valid rule matches or the winning rule has no owners.
    """
    rule = winning_rule(rules, normalize_path(path))
    return rule.owners if rule else ()


def audit_codeowners(content: str, tracked_paths: Iterable[str]) -> CodeownersAudit:
    """Audit ``CODEOWNERS`` text against the repository's tracked paths.

    Every rule with malformed owner tokens yields an ``invalid-owner`` issue.  A
    valid rule that matches tracked paths but never wins for any of them yields a
    ``shadowed`` issue naming the lines that override it.
    """
    rules = parse_codeowners(content)
    paths = sorted({normalize_path(path) for path in tracked_paths})

    issues = [
        CodeownersIssue(
            rule.line,
            INVALID_OWNER,
            f"{rule.pattern}: invalid owner(s) {', '.join(rule.invalid_owners)}",
        )
        for rule in rules
        if not rule.is_valid
    ]

    owned: list[str] = []
    unowned: list[str] = []
    owner_counts: dict[str, int] = {}
    winners: dict[str, CodeownersRule] = {}
    for path in paths:
        rule = winning_rule(rules, path)
        if rule is not None:
            winners[path] = rule
        if rule is not None and rule.owners:
            owned.append(path)
            for owner in sorted(set(rule.owners)):
                owner_counts[owner] = owner_counts.get(owner, 0) + 1
        else:
            unowned.append(path)
    owner_counts = dict(sorted(owner_counts.items()))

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
                    SHADOWED,
                    f"{rule.pattern}: every matching path is overridden by line(s) {lines}",
                )
            )

    issues.sort(key=lambda issue: (issue.line, issue.kind))
    return CodeownersAudit(
        rules=rules,
        issues=tuple(issues),
        owned=tuple(owned),
        unowned=tuple(unowned),
        owner_counts=owner_counts,
    )
