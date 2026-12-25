"""GitHub ``CODEOWNERS`` parser, path matcher, and unowned-file coverage auditor.

Public API:

- :func:`parse_codeowners` turns ``CODEOWNERS`` text into ordered
  :class:`Rule` entries.  ``#`` at the start of a line, or at the start of a
  token after the pattern, begins a comment that runs to the end of the line.
  ``\\#`` escapes a pattern that starts with ``#``.
- :func:`match_pattern` tells whether a rule pattern covers a repository path.
- :func:`resolve_owners` returns the effective owners of one path.
- :func:`audit_coverage` resolves a whole file list and reports unowned paths,
  shadowed (dead) rules, invalid owner handles, per-owner file counts, and the
  coverage percentage.

Matching follows GitHub's rules:

- *last match wins*: the last rule in the file that matches a path decides its
  owners; a rule with no owners makes matching paths unowned;
- a pattern with no ``/`` (other than a trailing one) matches at any depth, a
  pattern with a ``/`` at the start or in the middle is anchored at the root;
- a pattern naming a directory also covers everything beneath it, and a
  trailing ``/`` makes it match directories only;
- a final ``*`` segment (``docs/*``) matches direct children only;
- ``*`` and ``?`` never cross ``/``; ``**/``, ``/**/`` and a trailing ``/**``
  span any number of directories.

A line whose owner tokens include an invalid handle is reported and skipped
when resolving owners, as GitHub does.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field

INVALID_OWNER = "invalid-owner"
SHADOWED_RULE = "shadowed-rule"

_MAX_LOGIN_LENGTH = 39
_USER_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9])*$")
_TEAM_RE = re.compile(r"^@([A-Za-z0-9](?:-?[A-Za-z0-9])*)/([A-Za-z0-9][A-Za-z0-9_.-]*)$")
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
    def active(self) -> bool:
        """A rule takes part in matching only when all its owners are valid."""
        return not self.invalid_owners


@dataclass(frozen=True)
class Issue:
    """A problem found by :func:`audit_coverage`.

    ``kind`` is :data:`INVALID_OWNER` or :data:`SHADOWED_RULE`.
    """

    line: int
    kind: str
    message: str


@dataclass(frozen=True)
class CoverageReport:
    """Result of :func:`audit_coverage`.

    ``owned`` and ``unowned`` partition the sorted, de-duplicated paths.
    ``owner_counts`` maps each owner to the number of owned files it owns
    (a file with several owners counts once for each), sorted by owner.
    ``coverage_percent`` is the owned share rounded to two decimals; it is
    ``100.0`` when there are no paths.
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
        """``True`` when there are no issues and every path has an owner."""
        return not self.issues and not self.unowned


def is_valid_owner(token: str) -> bool:
    """Return ``True`` for ``@user``, ``@org/team`` or an email address."""
    if _USER_RE.match(token):
        return len(token) - 1 <= _MAX_LOGIN_LENGTH
    team = _TEAM_RE.match(token)
    if team:
        return len(team.group(1)) <= _MAX_LOGIN_LENGTH
    return bool(_EMAIL_RE.match(token))


def normalize_path(path: str) -> str:
    """Return ``path`` as a repository-relative POSIX path without ``./`` or ``/``."""
    path = path.replace("\\", "/")
    while path.startswith("./"):
        path = path[2:]
    return path.lstrip("/")


def parse_codeowners(content: str) -> tuple[Rule, ...]:
    """Parse ``CODEOWNERS`` text into rules, in file order.

    Blank lines and comment lines are skipped.  Owner tokens are kept verbatim
    so that invalid ones can be reported.
    """
    rules = []
    for number, raw in enumerate(content.splitlines(), start=1):
        tokens = raw.split()
        if not tokens or tokens[0].startswith("#"):
            continue
        pattern, *rest = tokens
        owners = []
        for token in rest:
            if token.startswith("#"):  # inline comment: the rest of the line
                break
            owners.append(token)
        rules.append(Rule(number, pattern, tuple(owners)))
    return tuple(rules)


def match_pattern(pattern: str, path: str) -> bool:
    """Return ``True`` when the CODEOWNERS ``pattern`` covers ``path``."""
    path = normalize_path(path)
    body = pattern[1:] if pattern.startswith("\\#") else pattern
    dir_only = body.endswith("/")
    body = body.strip("/") if dir_only else body.lstrip("/")
    if not body:
        return False
    anchored = pattern.startswith("/") or "/" in body
    regex = _compile(body, anchored)

    parts = path.split("/")
    ancestors = ["/".join(parts[:end]) for end in range(1, len(parts))]
    if dir_only:
        candidates = ancestors
    elif body == "*" or body.endswith("/*"):
        # A final "*" names direct children only: do not let a directory
        # match and thereby capture everything beneath it.
        candidates = [path]
    else:
        candidates = ancestors + [path]
    return any(regex.fullmatch(candidate) for candidate in candidates)


def resolve_owners(rules: Iterable[Rule], path: str) -> tuple[str, ...]:
    """Return the owners of ``path`` from the last matching active rule.

    Returns ``()`` when no active rule matches or the winning rule has no
    owners.
    """
    winner = _winning_rule(tuple(rules), normalize_path(path))
    return winner.owners if winner else ()


def audit_coverage(content: str, paths: Iterable[str]) -> CoverageReport:
    """Audit ``CODEOWNERS`` text against a list of repository files.

    Reports:

    - ``invalid-owner`` for every rule with a malformed owner token;
    - ``shadowed-rule`` for an active rule that matches at least one file but
      wins for none, because later rules always take precedence over it;
    - the owned and unowned files, plus per-owner counts and the coverage
      percentage.
    """
    rules = parse_codeowners(content)
    files = sorted({normalize_path(p) for p in paths if normalize_path(p)})

    issues = [
        Issue(
            rule.line,
            INVALID_OWNER,
            f"{rule.pattern}: invalid owner(s) {', '.join(rule.invalid_owners)}",
        )
        for rule in rules
        if not rule.active
    ]

    owned, unowned = [], []
    winners: dict[str, Rule] = {}
    owner_counts: dict[str, int] = {}
    for path in files:
        winner = _winning_rule(rules, path)
        if winner is not None:
            winners[path] = winner
        if winner is not None and winner.owners:
            owned.append(path)
            for owner in set(winner.owners):
                owner_counts[owner] = owner_counts.get(owner, 0) + 1
        else:
            unowned.append(path)

    for rule in rules:
        if not rule.active:
            continue
        matched = [path for path in files if match_pattern(rule.pattern, path)]
        if matched and all(winners.get(path) is not rule for path in matched):
            lines = ", ".join(str(n) for n in sorted({winners[p].line for p in matched if p in winners}))
            issues.append(
                Issue(
                    rule.line,
                    SHADOWED_RULE,
                    f"{rule.pattern}: every matching path is overridden by line(s) {lines}",
                )
            )

    issues.sort(key=lambda issue: (issue.line, issue.kind))
    return CoverageReport(
        rules=rules,
        issues=tuple(issues),
        owned=tuple(owned),
        unowned=tuple(unowned),
        owner_counts={owner: owner_counts[owner] for owner in sorted(owner_counts)},
    )


def _winning_rule(rules: tuple[Rule, ...], path: str) -> Rule | None:
    for rule in reversed(rules):
        if rule.active and match_pattern(rule.pattern, path):
            return rule
    return None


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
