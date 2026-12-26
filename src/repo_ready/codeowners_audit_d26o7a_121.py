"""GitHub ``CODEOWNERS`` parser, path matcher and unowned-file coverage auditor.

- :func:`parse_codeowners` turns ``CODEOWNERS`` text into ordered rules.  A
  ``#`` token ends the line (inline comments), ``\\#`` escapes a literal
  leading ``#`` in a pattern, and owner tokens are kept verbatim.
- :func:`match_pattern` implements GitHub's gitignore-style matching: a
  pattern without a ``/`` (other than a trailing one) matches at any depth,
  otherwise it is anchored at the repository root; a trailing ``/`` makes the
  pattern directory-only; a pattern naming a directory owns everything beneath
  it, except that a final ``*`` segment only matches direct children.
- :func:`resolve_owners` applies *last match wins*.  Lines with invalid owner
  tokens are skipped entirely, and a matching rule without owners makes the
  path unowned.
- :func:`audit_codeowners` reports invalid owners, dead rules (valid rules that
  never win for any tracked path), unowned paths, per-owner file counts and the
  coverage percentage.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

__all__ = [
    "CodeownersAudit",
    "CodeownersRule",
    "DeadRule",
    "InvalidOwner",
    "audit_codeowners",
    "is_valid_owner",
    "match_pattern",
    "normalize_path",
    "parse_codeowners",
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
        """Owner tokens that are neither a user, a team, nor an email."""
        return tuple(owner for owner in self.owners if not is_valid_owner(owner))

    @property
    def is_valid(self) -> bool:
        """A rule with no invalid owner tokens takes part in resolution."""
        return not self.invalid_owners


@dataclass(frozen=True)
class InvalidOwner:
    line: int
    pattern: str
    owner: str


@dataclass(frozen=True)
class DeadRule:
    """A valid rule that never wins for any tracked path.

    ``reason`` is ``"shadowed"`` when it matches tracked paths that are all
    overridden by later rules, and ``"no-match"`` when it matches none.
    """

    line: int
    pattern: str
    reason: str
    overridden_by: tuple[int, ...]


@dataclass(frozen=True)
class CodeownersAudit:
    """Result of :func:`audit_codeowners`.

    ``owned`` and ``unowned`` partition the de-duplicated, sorted tracked
    paths.  ``owner_counts`` maps each owner to the number of owned files it
    is responsible for (sorted by owner).  ``coverage_percent`` is the owned
    share rounded to two decimals, and ``100.0`` when there are no paths.
    """

    rules: tuple[CodeownersRule, ...]
    invalid_owners: tuple[InvalidOwner, ...]
    dead_rules: tuple[DeadRule, ...]
    owned: tuple[str, ...]
    unowned: tuple[str, ...]
    owner_counts: dict[str, int]
    coverage_percent: float

    @property
    def ok(self) -> bool:
        """``True`` when there are no invalid owners, dead rules or unowned paths."""
        return not (self.invalid_owners or self.dead_rules or self.unowned)


def is_valid_owner(token: str) -> bool:
    """Return ``True`` for ``@user``, ``@org/team`` or an email address."""
    if _USER_RE.match(token):
        return len(token) - 1 <= _MAX_USERNAME_LENGTH
    if _TEAM_RE.match(token):
        return token.index("/") - 1 <= _MAX_USERNAME_LENGTH
    return bool(_EMAIL_RE.match(token))


def parse_codeowners(content: str) -> tuple[CodeownersRule, ...]:
    """Parse ``CODEOWNERS`` text into rules in file order.

    Blank lines and comment lines are skipped.  Any whitespace-separated token
    starting with ``#`` ends the line, so inline comments contribute neither
    owners nor invalid owners.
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
    """Return a repository-relative path with no leading ``./`` or ``/``."""
    path = path.replace("\\", "/")
    while path.startswith("./"):
        path = path[2:]
    path = path.lstrip("/")
    if not path or path.endswith("/"):
        raise ValueError(f"not a file path: {path!r}")
    return path


def match_pattern(pattern: str, path: str) -> bool:
    """Return ``True`` when a CODEOWNERS ``pattern`` covers repository ``path``."""
    path = normalize_path(path)
    body = pattern[1:] if pattern.startswith("\\#") else pattern
    dir_only = body.endswith("/")
    body = body.rstrip("/")
    anchored = "/" in body
    body = body.lstrip("/")
    if not body:
        return False
    regex = _compile(body, anchored)

    parts = path.split("/")
    ancestors = ["/".join(parts[:end]) for end in range(1, len(parts))]
    if dir_only:
        candidates = ancestors
    elif body.split("/")[-1] == "*":
        # ``docs/*`` covers direct children only, not what lies beneath them.
        candidates = [path]
    else:
        candidates = [*ancestors, path]
    return any(regex.fullmatch(candidate) for candidate in candidates)


def resolve_owners(rules: Iterable[CodeownersRule], path: str) -> tuple[str, ...]:
    """Return the owners of ``path`` from the last matching valid rule.

    Returns ``()`` when no valid rule matches or the winning rule has no
    owners.
    """
    rule = _winning_rule(tuple(rules), normalize_path(path))
    return rule.owners if rule else ()


def audit_codeowners(content: str, tracked_paths: Iterable[str]) -> CodeownersAudit:
    """Audit ``CODEOWNERS`` text against the repository's tracked files."""
    rules = parse_codeowners(content)
    paths = sorted({normalize_path(path) for path in tracked_paths})

    invalid = tuple(
        InvalidOwner(rule.line, rule.pattern, owner)
        for rule in rules
        for owner in rule.invalid_owners
    )

    winners = {path: _winning_rule(rules, path) for path in paths}
    owned, unowned = [], []
    counts: Counter[str] = Counter()
    for path in paths:
        rule = winners[path]
        if rule is not None and rule.owners:
            owned.append(path)
            counts.update(rule.owners)
        else:
            unowned.append(path)

    dead = []
    for rule in rules:
        if not rule.is_valid:
            continue
        matched = [path for path in paths if match_pattern(rule.pattern, path)]
        if any(winners[path] is rule for path in matched):
            continue
        if matched:
            overriding = sorted({winners[path].line for path in matched if winners[path]})
            dead.append(DeadRule(rule.line, rule.pattern, "shadowed", tuple(overriding)))
        else:
            dead.append(DeadRule(rule.line, rule.pattern, "no-match", ()))

    coverage = round(100 * len(owned) / len(paths), 2) if paths else 100.0
    return CodeownersAudit(
        rules=rules,
        invalid_owners=invalid,
        dead_rules=tuple(dead),
        owned=tuple(owned),
        unowned=tuple(unowned),
        owner_counts=dict(sorted(counts.items())),
        coverage_percent=coverage,
    )


def _winning_rule(rules: Sequence[CodeownersRule], path: str) -> CodeownersRule | None:
    for rule in reversed(rules):
        if rule.is_valid and match_pattern(rule.pattern, path):
            return rule
    return None


def _compile(body: str, anchored: bool) -> re.Pattern[str]:
    out = [] if anchored else ["(?:.*/)?"]
    i = 0
    while i < len(body):
        if body.startswith("**/", i) and (i == 0 or body[i - 1] == "/"):
            out.append("(?:.*/)?")
            i += 3
        elif body.startswith("/**", i) and i + 3 == len(body):
            out.append("/.*")
            i += 3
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
