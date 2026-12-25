"""Parse GitHub CODEOWNERS files, match paths, and audit owner coverage.

``parse_codeowners`` turns CODEOWNERS text into ordered :class:`Rule` objects.
Blank lines and ``#`` comments are skipped; a pattern is followed by zero or
more owner tokens, and a ``#`` token starts a trailing comment.

Pattern semantics (gitignore-style subset used by GitHub):

* a pattern with no ``/`` other than a trailing one matches at any depth;
  otherwise it is anchored at the repository root (a leading ``/`` is dropped);
* a trailing ``/`` makes the pattern match directories only, so it owns every
  file beneath them;
* a pattern that names a directory also owns everything beneath it;
* ``*`` and ``?`` never cross ``/``; ``**/`` matches zero or more directories,
  ``/**`` (trailing) matches everything below a directory.

Precedence is *last match wins*: :func:`resolve_owners` returns the owners of
the last rule that matches a path.  A rule with no owners makes the path
unowned.  A rule with an invalid owner token is skipped entirely, as GitHub does.

:func:`audit_codeowners` resolves owners for a list of repository files and
reports unowned files, shadowed (dead) rules that never win for any file, and
invalid owner handles.  Per-owner file counts and the coverage percentage are
computed deterministically.  Only the Python standard library is used.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from functools import lru_cache

__all__ = [
    "Rule",
    "AuditReport",
    "is_valid_owner",
    "parse_codeowners",
    "resolve_owners",
    "audit_codeowners",
]

_USER_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9])*$")
_TEAM_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9])*/[A-Za-z0-9][A-Za-z0-9_.-]*$")
_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+$")
_MAX_LOGIN_LENGTH = 39


@dataclass(frozen=True)
class Rule:
    """One CODEOWNERS line: ``line`` is 1-based, ``owners`` may be empty."""

    line: int
    pattern: str
    owners: tuple[str, ...]

    @property
    def invalid_owners(self) -> tuple[str, ...]:
        """Owner tokens that are not a valid user, team, or email."""
        return tuple(o for o in self.owners if not is_valid_owner(o))

    @property
    def active(self) -> bool:
        """``True`` when the rule has no invalid owner (invalid rules are skipped)."""
        return not self.invalid_owners

    def matches(self, path: str) -> bool:
        """Return ``True`` when this rule's pattern matches repository ``path``."""
        return _pattern_matches(self.pattern, _normalize_path(path))


@dataclass(frozen=True)
class AuditReport:
    """Result of :func:`audit_codeowners`.

    * ``owners_by_file``: sorted ``(path, owners)`` pairs; ``owners`` is ``()``
      for unowned files.
    * ``unowned``: sorted paths with no effective owner.
    * ``owner_counts``: ``{owner: file_count}`` sorted by owner name.
    * ``shadowed_rules``: ``(line, pattern)`` of valid rules that never win.
    * ``invalid_owners``: ``(line, token)`` for every invalid owner token.
    * ``coverage_percent``: owned files as a percentage (0-100, rounded to 2
      decimals); ``100.0`` when there are no files.
    """

    owners_by_file: tuple[tuple[str, tuple[str, ...]], ...]
    unowned: tuple[str, ...]
    owner_counts: dict[str, int]
    shadowed_rules: tuple[tuple[int, str], ...]
    invalid_owners: tuple[tuple[int, str], ...]
    coverage_percent: float

    @property
    def ok(self) -> bool:
        """``True`` when every file is owned and no rule is dead or invalid."""
        return not (self.unowned or self.shadowed_rules or self.invalid_owners)


def is_valid_owner(token: str) -> bool:
    """Return ``True`` for ``@user``, ``@org/team``, or an email address."""
    if not isinstance(token, str):
        return False
    if _USER_RE.match(token):
        return len(token) - 1 <= _MAX_LOGIN_LENGTH
    if _TEAM_RE.match(token):
        return token.index("/") - 1 <= _MAX_LOGIN_LENGTH
    return bool(_EMAIL_RE.match(token))


def _normalize_path(path: str) -> str:
    if not isinstance(path, str):
        raise TypeError("path must be a string")
    normalized = path.replace("\\", "/")
    while normalized.startswith("./"):
        normalized = normalized[2:]
    normalized = normalized.lstrip("/")
    if not normalized or normalized.endswith("/"):
        raise ValueError(f"not a file path: {path!r}")
    if any(part in ("", "..") for part in normalized.split("/")):
        raise ValueError(f"path must be repository-relative: {path!r}")
    return normalized


def _compile_pattern(body: str, anchored: bool) -> re.Pattern[str]:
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
        else:
            out.append(re.escape(body[i]))
            i += 1
    return re.compile("".join(out))


@lru_cache(maxsize=None)
def _compile_rule(pattern: str) -> tuple[re.Pattern[str], bool, bool]:
    """Return ``(regex, dir_only, last_segment_is_star)`` for a pattern."""
    body = pattern[1:] if pattern.startswith("\\#") else pattern
    dir_only = body.endswith("/")
    body = body.rstrip("/")
    body = body.lstrip("/")
    if not body:
        raise ValueError(f"empty pattern {pattern!r}")
    anchored = pattern.startswith("/") or "/" in body
    star_last = body == "*" or body.endswith("/*")
    return _compile_pattern(body, anchored), dir_only, star_last


def _pattern_matches(pattern: str, path: str) -> bool:
    regex, dir_only, star_last = _compile_rule(pattern)
    parts = path.split("/")
    # Directory prefixes: a rule naming a directory owns everything beneath it,
    # except that a final "*" segment only matches direct children.
    candidates = [] if star_last else ["/".join(parts[:end]) for end in range(1, len(parts))]
    if dir_only:
        return any(regex.fullmatch(c) for c in candidates)
    candidates.append(path)
    return any(regex.fullmatch(c) for c in candidates)


def _build_rule(line: int, pattern: str, owners: tuple[str, ...]) -> Rule:
    _compile_rule(pattern)  # validates the pattern; raises ValueError when empty
    return Rule(line, pattern, owners)


def parse_codeowners(content: str) -> tuple[Rule, ...]:
    """Parse CODEOWNERS ``content`` into rules in file order.

    Raises ``TypeError`` for non-string content and ``ValueError`` when a
    pattern is empty (for example a line containing only ``/``).
    """
    if not isinstance(content, str):
        raise TypeError("content must be a string")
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
        rules.append(_build_rule(number, pattern, tuple(owners)))
    return tuple(rules)


def _winning_rule(rules: tuple[Rule, ...], path: str) -> Rule | None:
    for rule in reversed(rules):
        if rule.active and rule.matches(path):
            return rule
    return None


def resolve_owners(rules: Iterable[Rule], path: str) -> tuple[str, ...]:
    """Return the owners of repository file ``path`` under last-match-wins.

    Invalid rules are skipped.  Returns ``()`` when no valid rule matches or
    the winning rule has no owners.  ``path`` must name a file: it is
    normalised (leading ``./`` and ``/`` removed, backslashes converted) and
    ``ValueError`` is raised for empty or directory-like paths or ``..`` parts.
    """
    winner = _winning_rule(tuple(rules), _normalize_path(path))
    return winner.owners if winner else ()


def audit_codeowners(content: str, paths: Iterable[str]) -> AuditReport:
    """Audit CODEOWNERS ``content`` against the repository file list ``paths``.

    Duplicate paths are counted once.  A valid rule is reported as shadowed
    when it matches at least one file but wins for none of them.  Every
    invalid owner token is reported with its line number.  Owner counts map
    each owner to the number of files it owns (a file counts once per owner).
    """
    rules = parse_codeowners(content)
    files = sorted({_normalize_path(p) for p in paths})

    owners_by_file = []
    unowned = []
    owner_counts: dict[str, int] = {}
    winners_seen: set[int] = set()
    for path in files:
        winner = _winning_rule(rules, path)
        if winner is not None:
            winners_seen.add(winner.line)
        owners = winner.owners if winner else ()
        owners_by_file.append((path, owners))
        if not owners:
            unowned.append(path)
        for owner in owners:
            owner_counts[owner] = owner_counts.get(owner, 0) + 1

    shadowed = tuple(
        (rule.line, rule.pattern)
        for rule in rules
        if rule.active
        and rule.line not in winners_seen
        and any(rule.matches(path) for path in files)
    )
    invalid = tuple(
        (rule.line, token) for rule in rules for token in rule.invalid_owners
    )
    total = len(files)
    coverage = round(100.0 * (total - len(unowned)) / total, 2) if total else 100.0
    return AuditReport(
        owners_by_file=tuple(owners_by_file),
        unowned=tuple(unowned),
        owner_counts={owner: owner_counts[owner] for owner in sorted(owner_counts)},
        shadowed_rules=shadowed,
        invalid_owners=invalid,
        coverage_percent=coverage,
    )
