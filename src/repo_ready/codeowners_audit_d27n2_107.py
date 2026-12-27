"""GitHub ``CODEOWNERS`` parser, path matcher, and unowned-file coverage auditor.

- :func:`parse_codeowners` turns the file into ordered :class:`Rule` entries.
  Blank lines are skipped; a token starting with ``#`` starts a comment that
  runs to the end of the line (``\\#`` escapes a pattern starting with ``#``).
- :func:`effective_owners` applies *last match wins*: the last rule whose
  pattern matches a path decides its owners.
- :func:`audit_coverage` resolves every tracked path and reports unowned
  paths, shadowed (dead) rules, invalid owner handles, deterministic per-owner
  file counts, and the coverage percentage.

Pattern rules (gitignore-style subset used by GitHub):

- a pattern without a ``/`` (other than a trailing one) matches at any depth;
  otherwise it is anchored at the repository root;
- a trailing ``/`` matches directories only, i.e. everything beneath them;
- a pattern naming a directory also owns everything beneath it, except that a
  final ``*`` segment (``docs/*``) only matches direct children;
- ``*`` and ``?`` never cross ``/``; ``**/`` and a trailing ``/**`` span any
  number of directories.

Owner handling: a rule with an invalid owner token is reported and skipped
when resolving.  A rule with no owners makes the paths it wins unowned.
Duplicate owners on one rule are collapsed, so each file counts once per owner.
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
    "audit_coverage",
    "effective_owners",
    "is_valid_owner",
    "normalize_path",
    "parse_codeowners",
    "pattern_matches",
]

_MAX_USERNAME_LENGTH = 39
_USER_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9])*$")
_TEAM_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9])*/[A-Za-z0-9][A-Za-z0-9_.-]*$")
_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+$")


@dataclass(frozen=True)
class Rule:
    """One ``pattern owner...`` line; ``line`` is its 1-based line number.

    ``owners`` holds the owner tokens verbatim, de-duplicated in file order.
    """

    line: int
    pattern: str
    owners: tuple[str, ...]

    @property
    def invalid_owners(self) -> tuple[str, ...]:
        return tuple(owner for owner in self.owners if not is_valid_owner(owner))

    @property
    def valid(self) -> bool:
        """A rule is usable for resolution only if all its owners are valid."""
        return not self.invalid_owners

    def matches(self, path: str) -> bool:
        return pattern_matches(self.pattern, path)


@dataclass(frozen=True)
class Issue:
    """A problem found by :func:`audit_coverage`.

    ``kind`` is ``"invalid-owner"`` or ``"shadowed"``.
    """

    line: int
    kind: str
    message: str


@dataclass(frozen=True)
class AuditReport:
    """Result of :func:`audit_coverage`.

    ``owned`` and ``unowned`` partition the sorted, de-duplicated tracked paths.
    ``owner_counts`` maps each owner to the number of owned files it wins, sorted
    by owner.  ``coverage_percent`` is an exact :class:`~fractions.Fraction` in
    the range 0..100 (``100`` when there are no tracked paths).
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
    def coverage_percent(self) -> Fraction:
        if not self.total:
            return Fraction(100)
        return Fraction(100 * len(self.owned), self.total)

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
    """Return ``path`` as a repository-relative POSIX path.

    Raises ``ValueError`` for absolute paths or paths escaping the repository.
    """
    posix = PurePosixPath(path.replace("\\", "/"))
    if posix.is_absolute() or PureWindowsPath(path).is_absolute():
        raise ValueError(f"path must be repository-relative: {path!r}")
    if ".." in posix.parts:
        raise ValueError(f"path must stay inside the repository: {path!r}")
    return posix.as_posix()


def parse_codeowners(content: str) -> tuple[Rule, ...]:
    """Parse ``CODEOWNERS`` text into rules in file order.

    Owner tokens are kept verbatim (invalid ones are reported by the audit).
    A token starting with ``#`` ends the line, so ``*.js @owner #comment``
    yields owner ``@owner`` only.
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
        rules.append(Rule(number, pattern, tuple(owners)))
    return tuple(rules)


def effective_owners(rules: Iterable[Rule], path: str) -> tuple[str, ...]:
    """Return the owners of ``path`` from the last matching valid rule.

    Returns ``()`` when no valid rule matches or the winning rule has no owners.
    """
    winner = _winning_rule(tuple(rules), normalize_path(path))
    return winner.owners if winner else ()


def audit_coverage(content: str, tracked_paths: Iterable[str]) -> AuditReport:
    """Audit ``CODEOWNERS`` text against the tracked repository paths."""
    rules = parse_codeowners(content)
    paths = sorted({normalize_path(p) for p in tracked_paths})

    issues = [
        Issue(
            rule.line,
            "invalid-owner",
            f"{rule.pattern}: invalid owner(s) {', '.join(rule.invalid_owners)}",
        )
        for rule in rules
        if not rule.valid
    ]

    owned: list[str] = []
    unowned: list[str] = []
    owner_counts: dict[str, int] = {}
    winners: dict[str, Rule] = {}
    for path in paths:
        winner = _winning_rule(rules, path)
        if winner is not None:
            winners[path] = winner
        if winner is not None and winner.owners:
            owned.append(path)
            for owner in winner.owners:
                owner_counts[owner] = owner_counts.get(owner, 0) + 1
        else:
            unowned.append(path)

    for rule in rules:
        if not rule.valid:
            continue
        matched = [path for path in paths if rule.matches(path)]
        if matched and all(winners.get(path) is not rule for path in matched):
            lines = ", ".join(str(n) for n in sorted({winners[p].line for p in matched}))
            issues.append(
                Issue(
                    rule.line,
                    "shadowed",
                    f"{rule.pattern}: every matching path is overridden by line(s) {lines}",
                )
            )

    issues.sort(key=lambda issue: (issue.line, issue.kind))
    return AuditReport(
        rules=rules,
        issues=tuple(issues),
        owned=tuple(owned),
        unowned=tuple(unowned),
        owner_counts=dict(sorted(owner_counts.items())),
    )


def pattern_matches(pattern: str, path: str) -> bool:
    """Return ``True`` when CODEOWNERS ``pattern`` covers repository ``path``."""
    body = pattern[1:] if pattern.startswith("\\#") else pattern
    dir_only = body.endswith("/")
    body = body.strip("/") if dir_only else body.lstrip("/")
    if not body:
        return False
    anchored = pattern.startswith("/") or "/" in body
    regex = _compile(body, anchored)

    parts = path.split("/")
    # Every ancestor directory of the path, e.g. "a", "a/b" for "a/b/c.py".
    candidates = ["/".join(parts[:end]) for end in range(1, len(parts))]
    if dir_only:
        return any(regex.fullmatch(c) for c in candidates)
    if body == "*" or body.endswith("/*"):
        # A final "*" only matches direct children, not whole subtrees.
        candidates = []
    candidates.append(path)
    return any(regex.fullmatch(c) for c in candidates)


def _winning_rule(rules: tuple[Rule, ...], path: str) -> Rule | None:
    for rule in reversed(rules):
        if rule.valid and rule.matches(path):
            return rule
    return None


def _compile(body: str, anchored: bool) -> re.Pattern[str]:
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
