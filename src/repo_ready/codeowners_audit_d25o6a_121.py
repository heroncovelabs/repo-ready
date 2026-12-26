"""GitHub ``CODEOWNERS`` parser, path matcher, and unowned-file coverage auditor.

- :func:`parse_codeowners` turns the file into ordered :class:`Rule` objects.
  Blank lines and full-line comments are skipped; a ``#`` token starts an
  inline comment that runs to the end of the line (``\\#`` escapes a pattern
  beginning with ``#``).  Owner tokens are kept verbatim.
- :func:`resolve_owners` applies *last match wins*: the owners of the last rule
  whose pattern matches the path.  Rules with an invalid owner handle are
  ignored for resolution, as GitHub does.
- :func:`audit_codeowners` resolves every tracked path and reports unowned
  paths, dead rules (matching no tracked path, or fully shadowed by later
  rules), and invalid owner handles, with per-owner file counts and coverage.

Pattern semantics (gitignore-style subset used by GitHub):

- a pattern without a ``/`` (other than a trailing one) matches at any depth;
  otherwise it is anchored to the repository root;
- a trailing ``/`` restricts the pattern to directories, and a matching
  directory owns everything beneath it;
- a pattern naming a directory also owns everything beneath it, except that a
  final ``*`` segment (``docs/*``) or a bare ``*`` only matches direct entries;
- ``*`` and ``?`` never cross ``/``; ``**/`` matches zero or more directories,
  and a trailing ``/**`` matches everything inside a directory.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from fractions import Fraction
from types import MappingProxyType

__all__ = [
    "AuditResult",
    "Issue",
    "Rule",
    "audit_codeowners",
    "is_valid_owner",
    "normalize_path",
    "parse_codeowners",
    "resolve_owners",
]

_USER_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9])*$")
_TEAM_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9])*/[A-Za-z0-9][A-Za-z0-9_.-]*$")
_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+$")
_MAX_USERNAME_LENGTH = 39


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
        """A rule is usable for resolution only if all its owner handles are valid."""
        return not self.invalid_owners

    def matches(self, path: str) -> bool:
        return _matches(self.pattern, path)


@dataclass(frozen=True)
class Issue:
    """A problem found by :func:`audit_codeowners`.

    ``kind`` is ``"invalid-owner"``, ``"unmatched"`` (dead rule matching no
    tracked path) or ``"shadowed"`` (dead rule whose every match is overridden
    by later rules).
    """

    line: int
    kind: str
    message: str


@dataclass(frozen=True)
class AuditResult:
    """Result of :func:`audit_codeowners`.

    ``owned`` and ``unowned`` partition the sorted, de-duplicated tracked paths.
    ``owner_counts`` maps each owner to the number of owned files it owns, in
    sorted owner order.  ``coverage`` is an exact fraction (``1`` when there are
    no tracked paths); ``coverage_percent`` is that value as a percentage
    rounded to two decimals.
    """

    rules: tuple[Rule, ...]
    issues: tuple[Issue, ...]
    owned: tuple[str, ...]
    unowned: tuple[str, ...]
    owner_counts: Mapping[str, int] = field(default_factory=dict)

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
        return not self.issues and not self.unowned


def is_valid_owner(token: str) -> bool:
    """Return ``True`` for ``@user``, ``@org/team``, or an email address."""
    if _USER_RE.match(token):
        return len(token) - 1 <= _MAX_USERNAME_LENGTH
    if _TEAM_RE.match(token):
        return token.index("/") - 1 <= _MAX_USERNAME_LENGTH
    return bool(_EMAIL_RE.match(token))


def normalize_path(path: str) -> str:
    """Return ``path`` as a repository-relative POSIX path without leading ``./`` or ``/``."""
    parts = [part for part in path.replace("\\", "/").split("/") if part not in ("", ".")]
    if not parts or ".." in parts:
        raise ValueError(f"not a repository-relative path: {path!r}")
    return "/".join(parts)


def parse_codeowners(content: str) -> tuple[Rule, ...]:
    """Parse ``CODEOWNERS`` text into rules in file order."""
    rules: list[Rule] = []
    for number, raw in enumerate(content.splitlines(), start=1):
        tokens = raw.split()
        if not tokens or tokens[0].startswith("#"):
            continue
        pattern, *rest = tokens
        owners: list[str] = []
        for token in rest:
            if token.startswith("#"):  # inline comment: the rest of the line
                break
            owners.append(token)
        rules.append(Rule(number, pattern, tuple(owners)))
    return tuple(rules)


def resolve_owners(rules: Iterable[Rule], path: str) -> tuple[str, ...]:
    """Return the owners of ``path`` from the last matching valid rule.

    Returns ``()`` when no valid rule matches or the winning rule lists no owners.
    """
    rule = _winning_rule(tuple(rules), normalize_path(path))
    return rule.owners if rule else ()


def audit_codeowners(content: str, tracked_paths: Iterable[str]) -> AuditResult:
    """Audit ``CODEOWNERS`` text against the repository's tracked paths."""
    rules = parse_codeowners(content)
    paths = sorted({normalize_path(p) for p in tracked_paths})

    issues: list[Issue] = [
        Issue(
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
    winners: dict[str, Rule | None] = {}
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
            issues.append(Issue(rule.line, "unmatched", f"{rule.pattern}: matches no tracked path"))
        elif all(winners[path] is not rule for path in matched):
            lines = ", ".join(str(n) for n in sorted({winners[p].line for p in matched if winners[p]}))
            issues.append(
                Issue(
                    rule.line,
                    "shadowed",
                    f"{rule.pattern}: every matching path is overridden by line(s) {lines}",
                )
            )

    issues.sort(key=lambda issue: (issue.line, issue.kind))
    return AuditResult(
        rules=rules,
        issues=tuple(issues),
        owned=tuple(owned),
        unowned=tuple(unowned),
        owner_counts=MappingProxyType(dict(sorted(owner_counts.items()))),
    )


def _winning_rule(rules: tuple[Rule, ...], path: str) -> Rule | None:
    for rule in reversed(rules):
        if rule.is_valid and rule.matches(path):
            return rule
    return None


def _matches(pattern: str, path: str) -> bool:
    body = pattern
    if body.startswith("\\#"):
        body = body[1:]
    dir_only = body.endswith("/")
    body = body.strip("/") if dir_only else body.lstrip("/")
    if not body:
        return False
    anchored = pattern.startswith("/") or "/" in body
    regex = _compile(body, anchored)

    parts = path.split("/")
    candidates = ["/".join(parts[:end]) for end in range(1, len(parts))]  # directories
    if not dir_only:
        if body == "*" or body.endswith("/*"):
            candidates = []  # only direct entries; not whole directories
        candidates.append(path)
    return any(regex.fullmatch(candidate) for candidate in candidates)


def _compile(body: str, anchored: bool) -> re.Pattern[str]:
    out = [] if anchored else ["(?:.*/)?"]
    i = 0
    while i < len(body):
        at_segment_start = i == 0 or body[i - 1] == "/"
        if body.startswith("**/", i) and at_segment_start:
            out.append("(?:.*/)?")
            i += 3
        elif body.startswith("**", i) and i + 2 == len(body) and at_segment_start:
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
