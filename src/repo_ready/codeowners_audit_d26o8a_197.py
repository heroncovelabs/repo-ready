"""GitHub CODEOWNERS parser, path matcher and unowned-file coverage auditor.

Standard library only.  Patterns follow the gitignore-style subset GitHub
supports:

* a pattern without a ``/`` (other than a trailing one) matches at any depth;
  otherwise it is anchored at the repository root (a leading ``/`` is ignored
  for matching purposes but still makes the pattern anchored);
* a trailing ``/`` restricts the pattern to directories, i.e. everything below
  a matching directory is owned;
* ``*`` and ``?`` never cross ``/``; ``**/`` spans any number of directories and
  a trailing ``/**`` matches everything below a directory.

Precedence is *last match wins*: the last rule in file order that matches a
path decides its owners.  A rule with no owners makes matching paths unowned.
A rule that contains an invalid owner token is skipped entirely when resolving
(as GitHub does) and is reported as an ``invalid-owner`` issue.  A valid rule
that matches tracked paths but never wins for any of them is reported as
``shadowed`` (dead rule).

Owner handles are validated: ``@user``, ``@org/team`` or an email address.

Public API: :func:`parse_codeowners`, :func:`owners_for_path`,
:func:`audit_codeowners`, :class:`CodeownersRule`, :class:`OwnershipReport`.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field

__all__ = [
    "CodeownersRule",
    "OwnershipReport",
    "audit_codeowners",
    "is_valid_owner",
    "match_pattern",
    "owners_for_path",
    "parse_codeowners",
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
        """Owner tokens that are neither a valid user, team nor email."""
        return tuple(o for o in self.owners if not is_valid_owner(o))

    @property
    def is_valid(self) -> bool:
        """``True`` when every owner token is valid."""
        return not self.invalid_owners

    def matches(self, path: str) -> bool:
        """Return ``True`` when this rule's pattern matches ``path``."""
        return match_pattern(self.pattern, path)


@dataclass(frozen=True)
class OwnershipReport:
    """Result of :func:`audit_codeowners`.

    * ``owners_by_path``: sorted mapping of each tracked path to its owners.
    * ``owned_counts``: sorted ``(owner, file_count)`` pairs, most files first
      then by owner name.
    * ``unowned``: sorted tracked paths without any owner.
    * ``invalid_owners``: ``(line, token)`` pairs for malformed owner tokens.
    * ``shadowed_lines``: sorted line numbers of valid rules that never win.
    * ``coverage``: percentage (0-100, float) of tracked paths with an owner;
      ``100.0`` when there are no tracked paths.
    """

    owners_by_path: dict[str, tuple[str, ...]] = field(default_factory=dict)
    owned_counts: tuple[tuple[str, int], ...] = ()
    unowned: tuple[str, ...] = ()
    invalid_owners: tuple[tuple[int, str], ...] = ()
    shadowed_lines: tuple[int, ...] = ()
    coverage: float = 100.0

    @property
    def ok(self) -> bool:
        """``True`` when there are no invalid owners, no shadowed rules and no unowned paths."""
        return not (self.invalid_owners or self.shadowed_lines or self.unowned)


def is_valid_owner(token: str) -> bool:
    """Return ``True`` for ``@user``, ``@org/team`` or an email address."""
    if not isinstance(token, str):
        return False
    if _USER_RE.match(token):
        return len(token) - 1 <= _MAX_USERNAME_LENGTH
    if _TEAM_RE.match(token):
        return token.index("/") - 1 <= _MAX_USERNAME_LENGTH
    return bool(_EMAIL_RE.match(token))


def parse_codeowners(content: str) -> tuple[CodeownersRule, ...]:
    """Parse CODEOWNERS text into rules in file order.

    Blank lines and comment lines (first token starts with ``#``) are skipped.
    An inline ``#`` token ends the line.  ``\\#`` escapes a leading ``#``.
    Owner tokens are kept verbatim so invalid ones can be reported.

    Raises ``TypeError`` when ``content`` is not a string.
    """
    if not isinstance(content, str):
        raise TypeError("CODEOWNERS content must be a string")
    rules: list[CodeownersRule] = []
    for number, raw in enumerate(content.splitlines(), start=1):
        tokens = raw.split()
        if not tokens or tokens[0].startswith("#"):
            continue
        pattern, *rest = tokens
        owners: list[str] = []
        for token in rest:
            if token.startswith("#"):
                break
            owners.append(token)
        rules.append(CodeownersRule(number, pattern, tuple(owners)))
    return tuple(rules)


def owners_for_path(rules: Iterable[CodeownersRule], path: str) -> tuple[str, ...]:
    """Return the owners of repository-relative ``path``.

    The last rule (in file order) that matches and is valid decides; invalid
    rules are skipped.  Returns ``()`` when nothing matches or the winner has
    no owners.

    Raises ``ValueError`` for an empty path.
    """
    normalized = _normalize_path(path)
    winner = _winning_rule(tuple(rules), normalized)
    return winner.owners if winner else ()


def match_pattern(pattern: str, path: str) -> bool:
    """Return ``True`` when CODEOWNERS ``pattern`` matches repository ``path``.

    A pattern without a ``/`` (apart from a trailing one) matches at any depth;
    otherwise it is anchored at the root.  A directory pattern also matches
    every file below it.  ``*`` (final segment, e.g. ``docs/*``) matches only
    direct children when used as a directory's final segment.
    """
    normalized = _normalize_path(path)
    body = pattern[1:] if pattern.startswith("\\#") else pattern
    dir_only = body.endswith("/")
    body = body.strip("/") if dir_only else body.lstrip("/")
    if not body:
        return False
    anchored = pattern.startswith("/") or "/" in body
    regex = _compile(body, anchored)

    parts = normalized.split("/")
    # Every ancestor directory of the path is a candidate for a directory match.
    candidates = ["/".join(parts[:end]) for end in range(1, len(parts))]
    if not dir_only:
        # A final "*" segment only matches direct children, not whole subtrees.
        if body == "*" or body.endswith("/*"):
            candidates = []
        candidates.append(normalized)
    return any(regex.fullmatch(candidate) for candidate in candidates)


def audit_codeowners(content: str, tracked_paths: Iterable[str]) -> OwnershipReport:
    """Audit CODEOWNERS text against the repository's tracked paths.

    Paths are normalised, de-duplicated and sorted before use.  See
    :class:`OwnershipReport` for the returned fields.
    """
    rules = parse_codeowners(content)
    paths = sorted({_normalize_path(p) for p in tracked_paths})

    invalid = tuple(
        (rule.line, token)
        for rule in rules
        for token in rule.invalid_owners
    )

    owners_by_path: dict[str, tuple[str, ...]] = {}
    winners: dict[str, CodeownersRule] = {}
    for path in paths:
        winner = _winning_rule(rules, path)
        if winner is not None:
            winners[path] = winner
        owners_by_path[path] = winner.owners if winner else ()

    unowned = tuple(p for p in paths if not owners_by_path[p])

    counts: dict[str, int] = {}
    for path in paths:
        for owner in owners_by_path[path]:
            counts[owner] = counts.get(owner, 0) + 1
    owned_counts = tuple(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])))

    shadowed = []
    for rule in rules:
        if not rule.is_valid:
            continue
        matched = [p for p in paths if rule.matches(p)]
        if matched and all(winners.get(p) is not rule for p in matched):
            shadowed.append(rule.line)

    coverage = 100.0 if not paths else 100.0 * (len(paths) - len(unowned)) / len(paths)
    return OwnershipReport(
        owners_by_path=owners_by_path,
        owned_counts=owned_counts,
        unowned=unowned,
        invalid_owners=invalid,
        shadowed_lines=tuple(shadowed),
        coverage=coverage,
    )


def _normalize_path(path: str) -> str:
    if not isinstance(path, str):
        raise TypeError("path must be a string")
    normalized = path.replace("\\", "/").lstrip("/")
    if not normalized:
        raise ValueError("path must not be empty")
    return normalized


def _winning_rule(rules: tuple[CodeownersRule, ...], path: str) -> CodeownersRule | None:
    for rule in reversed(rules):
        if rule.is_valid and rule.matches(path):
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
