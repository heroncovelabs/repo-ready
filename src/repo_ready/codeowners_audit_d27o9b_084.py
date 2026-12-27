"""GitHub ``CODEOWNERS`` parser, path matcher, and unowned-file auditor.

- :func:`parse_codeowners` turns the file into ordered :class:`Rule` objects.
  Blank lines and full-line comments are skipped, and a ``#`` token after the
  pattern starts an inline comment that ends the line (it is neither an owner
  nor an invalid owner).  ``\\#`` escapes a pattern beginning with ``#``.
- :func:`rule_matches` implements the gitignore-style subset GitHub uses:
  a pattern with no ``/`` (other than a trailing one) matches at any depth,
  otherwise it is anchored at the repository root; a trailing ``/`` matches
  directories only (everything beneath them); ``*`` and ``?`` never cross
  ``/``; ``**/`` and ``/**`` span any number of directories.
- :func:`resolve_owners` applies *last match wins*.  Rules with invalid owner
  handles are skipped when resolving, and a winning rule without owners makes
  the path unowned.
- :func:`audit_codeowners` reports invalid owners, dead (shadowed) rules, the
  owned/unowned split, per-owner file counts, and the coverage percentage.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field

__all__ = [
    "Rule",
    "Issue",
    "Audit",
    "is_valid_owner",
    "parse_codeowners",
    "rule_matches",
    "resolve_owners",
    "audit_codeowners",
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
        return tuple(o for o in self.owners if not is_valid_owner(o))

    @property
    def usable(self) -> bool:
        """A rule takes part in resolution only when all its owners are valid."""
        return not self.invalid_owners


@dataclass(frozen=True)
class Issue:
    """A problem found by :func:`audit_codeowners`.

    ``kind`` is ``"invalid-owner"`` or ``"dead-rule"`` (a rule that matches
    tracked paths but is overridden by later rules for every one of them).
    """

    line: int
    kind: str
    message: str


@dataclass(frozen=True)
class Audit:
    """Result of :func:`audit_codeowners`.

    ``owned`` and ``unowned`` partition the sorted, de-duplicated tracked paths.
    ``owner_counts`` maps each owner that wins at least one path to its file
    count, sorted by owner name.  ``coverage_percent`` is the owned share of
    tracked paths in percent, rounded to two decimals (``100.0`` when there are
    no tracked paths).
    """

    rules: tuple[Rule, ...]
    issues: tuple[Issue, ...]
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
    def ok(self) -> bool:
        return not self.issues and not self.unowned


def is_valid_owner(token: str) -> bool:
    """Return ``True`` for ``@user``, ``@org/team``, or an email address."""
    if _USER_RE.match(token):
        return len(token) - 1 <= _MAX_NAME_LENGTH
    if _TEAM_RE.match(token):
        return token.index("/") - 1 <= _MAX_NAME_LENGTH
    return bool(_EMAIL_RE.match(token))


def parse_codeowners(content: str) -> tuple[Rule, ...]:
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


def rule_matches(pattern: str, path: str) -> bool:
    """Return ``True`` when ``pattern`` owns repository-relative ``path``."""
    body = pattern[1:] if pattern.startswith("\\#") else pattern
    dir_only = body.endswith("/")
    body = body.strip("/") if dir_only else body.lstrip("/")
    if not body:
        return False
    anchored = pattern.startswith("/") or "/" in body
    regex = _compile(body, anchored)

    parts = path.split("/")
    # A directory-named pattern owns everything beneath that directory.
    candidates = ["/".join(parts[:end]) for end in range(1, len(parts))]
    if not dir_only:
        # ``docs/*`` only matches direct children, not the directory itself.
        if body == "*" or body.endswith("/*"):
            candidates = []
        candidates.append(path)
    return any(regex.fullmatch(c) for c in candidates)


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


def _normalize(path: str) -> str:
    posix = path.replace("\\", "/").lstrip("/")
    if posix.startswith("./"):
        posix = posix[2:]
    return posix


def _winner(rules: Iterable[Rule], path: str) -> Rule | None:
    for rule in reversed(tuple(rules)):
        if rule.usable and rule_matches(rule.pattern, path):
            return rule
    return None


def resolve_owners(rules: Iterable[Rule], path: str) -> tuple[str, ...]:
    """Return the owners of ``path`` from the last matching usable rule.

    Returns ``()`` when no usable rule matches or the winning rule has no owners.
    """
    rule = _winner(rules, _normalize(path))
    return rule.owners if rule else ()


def audit_codeowners(content: str, tracked_paths: Iterable[str]) -> Audit:
    """Audit ``CODEOWNERS`` text against the repository's tracked paths."""
    rules = parse_codeowners(content)
    paths = sorted({_normalize(p) for p in tracked_paths})

    issues = [
        Issue(
            rule.line,
            "invalid-owner",
            f"{rule.pattern}: invalid owner(s) {', '.join(rule.invalid_owners)}",
        )
        for rule in rules
        if rule.invalid_owners
    ]

    owned, unowned = [], []
    counts: Counter[str] = Counter()
    winners: dict[str, Rule] = {}
    for path in paths:
        rule = _winner(rules, path)
        if rule is not None:
            winners[path] = rule
        if rule is not None and rule.owners:
            owned.append(path)
            counts.update(rule.owners)
        else:
            unowned.append(path)

    for rule in rules:
        if not rule.usable:
            continue
        matched = [p for p in paths if rule_matches(rule.pattern, p)]
        if matched and all(winners.get(p) is not rule for p in matched):
            by = ", ".join(sorted({str(winners[p].line) for p in matched if p in winners}))
            message = f"{rule.pattern}: every matching path is overridden by line(s) {by}"
            issues.append(Issue(rule.line, "dead-rule", message))

    issues.sort(key=lambda issue: (issue.line, issue.kind))
    return Audit(
        rules=rules,
        issues=tuple(issues),
        owned=tuple(owned),
        unowned=tuple(unowned),
        owner_counts={owner: counts[owner] for owner in sorted(counts)},
    )
