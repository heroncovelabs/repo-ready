"""GitHub ``CODEOWNERS`` parser, path matcher and unowned-file coverage auditor.

- :func:`parse_rules` reads ``CODEOWNERS`` text into :class:`Rule` objects in
  file order.  Blank lines and ``#`` comments are dropped.  A ``#`` token after
  the pattern starts an inline comment (``*.js @js #note``); everything after it
  is neither an owner nor an invalid owner.  ``\\#`` escapes a leading ``#``.
- :func:`match_pattern` applies the gitignore-style subset GitHub supports: a
  pattern without a ``/`` (apart from a trailing one) matches at any depth,
  otherwise it is anchored at the repository root; a trailing ``/`` matches
  directories only (everything beneath them); ``*`` and ``?`` never cross ``/``;
  ``**/`` and ``/**`` span directories.
- :func:`effective_owners` applies *last match wins*.  A rule with an invalid
  owner is ignored when resolving, as GitHub does.  A winning rule with no
  owners leaves the path unowned.
- :func:`audit` reports invalid owner handles, dead rules (``shadowed``: the
  rule matches tracked files but never wins; ``unmatched``: it matches none),
  unowned files, per-owner file counts and coverage percentage.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field

__all__ = [
    "Rule",
    "Issue",
    "Audit",
    "is_valid_owner",
    "normalize_path",
    "parse_rules",
    "match_pattern",
    "effective_owners",
    "audit",
]

_USER_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9])*$")
_TEAM_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9])*/[A-Za-z0-9][A-Za-z0-9_.-]*$")
_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+$")
_MAX_USERNAME_LENGTH = 39


@dataclass(frozen=True)
class Rule:
    """One ``pattern owner...`` line.  ``line`` is the 1-based line number."""

    line: int
    pattern: str
    owners: tuple[str, ...]

    @property
    def invalid_owners(self) -> tuple[str, ...]:
        return tuple(o for o in self.owners if not is_valid_owner(o))

    @property
    def valid(self) -> bool:
        return not self.invalid_owners


@dataclass(frozen=True)
class Issue:
    """A problem found by :func:`audit`; ``kind`` is ``invalid-owner``,
    ``shadowed`` or ``unmatched``."""

    line: int
    kind: str
    message: str


@dataclass(frozen=True)
class Audit:
    """Result of :func:`audit`.

    ``owned`` and ``unowned`` partition the de-duplicated, sorted tracked paths.
    ``owner_counts`` maps each owner to the number of files it effectively owns
    (a file with several owners counts for each), sorted by owner name.
    ``coverage_percent`` is ``owned / total * 100`` rounded to two decimals, and
    ``100.0`` when there are no tracked paths.
    """

    rules: tuple[Rule, ...]
    issues: tuple[Issue, ...]
    owners_by_path: dict[str, tuple[str, ...]] = field(default_factory=dict)
    owned: tuple[str, ...] = ()
    unowned: tuple[str, ...] = ()
    owner_counts: tuple[tuple[str, int], ...] = ()

    @property
    def total(self) -> int:
        return len(self.owned) + len(self.unowned)

    @property
    def coverage_percent(self) -> float:
        if not self.total:
            return 100.0
        return round(100.0 * len(self.owned) / self.total, 2)


def is_valid_owner(token: str) -> bool:
    """Return ``True`` for ``@user``, ``@org/team`` or an email address."""
    if _USER_RE.match(token):
        return len(token) - 1 <= _MAX_USERNAME_LENGTH
    if _TEAM_RE.match(token):
        return token.index("/") - 1 <= _MAX_USERNAME_LENGTH
    return bool(_EMAIL_RE.match(token))


def normalize_path(path: str) -> str:
    """Return a repository-relative POSIX path without leading ``./`` or ``/``."""
    path = path.replace("\\", "/")
    while path.startswith("./"):
        path = path[2:]
    return path.lstrip("/")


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
                break  # inline comment: the remainder is neither owner nor error
            owners.append(token)
        rules.append(Rule(number, pattern, tuple(owners)))
    return tuple(rules)


def match_pattern(pattern: str, path: str) -> bool:
    """Return ``True`` when ``pattern`` owns repository ``path``."""
    body = pattern[1:] if pattern.startswith("\\#") else pattern
    dir_only = body.endswith("/")
    body = body.strip("/") if dir_only else body.lstrip("/")
    if not body:
        return False
    anchored = pattern.startswith("/") or "/" in body
    regex = _compile(body, anchored)

    parts = normalize_path(path).split("/")
    # Ancestor directories: a rule naming a directory owns everything beneath.
    candidates = ["/".join(parts[:end]) for end in range(1, len(parts))]
    if not dir_only:
        if body == "*" or body.endswith("/*"):
            candidates = []  # "docs/*" only matches direct children, not deeper dirs
        candidates.append("/".join(parts))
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


def _winner(rules: tuple[Rule, ...], path: str) -> Rule | None:
    for rule in reversed(rules):
        if rule.valid and match_pattern(rule.pattern, path):
            return rule
    return None


def effective_owners(rules: Iterable[Rule], path: str) -> tuple[str, ...]:
    """Return the owners of ``path`` from the last matching valid rule.

    Returns ``()`` when no valid rule matches or the winning rule has no owners.
    """
    rule = _winner(tuple(rules), normalize_path(path))
    return rule.owners if rule else ()


def audit(content: str, tracked_paths: Iterable[str]) -> Audit:
    """Audit ``CODEOWNERS`` text against the repository's tracked files."""
    rules = parse_rules(content)
    paths = sorted({normalize_path(p) for p in tracked_paths} - {""})

    issues = [
        Issue(
            rule.line,
            "invalid-owner",
            f"{rule.pattern}: invalid owner(s) {', '.join(rule.invalid_owners)}",
        )
        for rule in rules
        if not rule.valid
    ]

    owners_by_path: dict[str, tuple[str, ...]] = {}
    winners: dict[str, Rule | None] = {}
    for path in paths:
        winner = _winner(rules, path)
        winners[path] = winner
        owners_by_path[path] = winner.owners if winner else ()

    owned = tuple(p for p in paths if owners_by_path[p])
    unowned = tuple(p for p in paths if not owners_by_path[p])

    counts: dict[str, int] = {}
    for path in owned:
        for owner in owners_by_path[path]:
            counts[owner] = counts.get(owner, 0) + 1

    for rule in rules:
        if not rule.valid:
            continue
        matched = [p for p in paths if match_pattern(rule.pattern, p)]
        if not matched:
            issues.append(
                Issue(rule.line, "unmatched", f"{rule.pattern}: matches no tracked file")
            )
        elif all(winners[p] is not rule for p in matched):
            lines = ", ".join(sorted({str(winners[p].line) for p in matched}))
            issues.append(
                Issue(
                    rule.line,
                    "shadowed",
                    f"{rule.pattern}: every matching file is overridden by line(s) {lines}",
                )
            )

    issues.sort(key=lambda i: (i.line, i.kind))
    return Audit(
        rules=rules,
        issues=tuple(issues),
        owners_by_path=owners_by_path,
        owned=owned,
        unowned=unowned,
        owner_counts=tuple(sorted(counts.items())),
    )
