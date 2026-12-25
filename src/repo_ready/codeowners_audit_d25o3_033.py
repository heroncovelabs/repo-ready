"""Parse GitHub CODEOWNERS files, match paths, and audit owner coverage.

Public surface:

* :func:`parse_rules` turns CODEOWNERS text into :class:`Rule` objects in file
  order.  Blank lines and lines starting with ``#`` are skipped; a token that
  starts with ``#`` ends a line; ``\\#`` escapes a pattern starting with ``#``.
* :func:`pattern_matches` tells whether a CODEOWNERS pattern matches a path.
* :func:`resolve_owners` returns the owners of one path using *last match
  wins*; rules with an invalid owner token are skipped, and a winning rule with
  no owners leaves the path unowned.
* :func:`find_unowned` lists the paths that no owner covers.
* :func:`find_shadowed_rules` lists valid rules that match at least one path
  but never win for any of them.
* :func:`owner_file_counts` counts, per owner, the paths it owns.
* :func:`audit_codeowners` combines all of the above into one deterministic dict.

Pattern rules (gitignore-style subset):

* A pattern without a ``/`` (other than a trailing one) matches at any depth;
  otherwise it is anchored at the repository root and a leading ``/`` is
  ignored.
* A trailing ``/`` makes the pattern match directories only, i.e. everything
  beneath a matching directory.
* A pattern naming a directory also owns everything beneath it, except that a
  final ``*`` segment (``docs/*``) only matches direct children.
* ``*`` and ``?`` never cross ``/``; ``**/``, ``/**/`` and a trailing ``/**``
  span any number of directories.

Owner handles must be ``@user``, ``@org/team`` or an email address.  Paths
are repository-relative POSIX paths; absolute paths and ``.``/``..`` segments
are rejected.  Only the Python standard library is used.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from functools import lru_cache

__all__ = [
    "Rule",
    "is_valid_owner",
    "parse_rules",
    "pattern_matches",
    "resolve_owners",
    "find_unowned",
    "find_shadowed_rules",
    "owner_file_counts",
    "audit_codeowners",
]

MAX_USERNAME_LENGTH = 39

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
        """Owner tokens that are not a valid user, team, or email handle."""
        return tuple(owner for owner in self.owners if not is_valid_owner(owner))

    @property
    def is_valid(self) -> bool:
        """``True`` when every owner token is valid (rules with none are valid)."""
        return not self.invalid_owners


def is_valid_owner(token: str) -> bool:
    """Return ``True`` for ``@user``, ``@org/team`` or an email address."""
    if not isinstance(token, str):
        return False
    if _USER_RE.match(token):
        return len(token) - 1 <= MAX_USERNAME_LENGTH
    if _TEAM_RE.match(token):
        return token.index("/") - 1 <= MAX_USERNAME_LENGTH
    return bool(_EMAIL_RE.match(token))


def _check_path(path: object) -> str:
    """Validate a repository-relative POSIX path and return it unchanged."""
    if not isinstance(path, str):
        raise TypeError("path must be a string")
    if not path:
        raise ValueError("path must not be empty")
    if path.startswith("/"):
        raise ValueError(f"path must be relative to the repository root: {path!r}")
    segments = path.split("/")
    if any(seg in ("", ".", "..") for seg in segments):
        raise ValueError(f"path must not contain empty, '.' or '..' segments: {path!r}")
    return path


def parse_rules(content: str) -> tuple[Rule, ...]:
    """Parse CODEOWNERS text into rules in file order.

    Raises ``TypeError`` when ``content`` is not a string.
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
        rules.append(Rule(number, pattern, tuple(owners)))
    return tuple(rules)


@lru_cache(maxsize=1024)
def _compile(body: str, anchored: bool) -> re.Pattern[str]:
    out = [] if anchored else ["(?:.*/)?"]
    i = 0
    while i < len(body):
        if body.startswith("**/", i) and (i == 0 or body[i - 1] == "/"):
            out.append("(?:.*/)?")
            i += 3
        elif body.startswith("**", i) and i + 2 == len(body) and (i == 0 or body[i - 1] == "/"):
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


def pattern_matches(pattern: str, path: str) -> bool:
    """Return ``True`` when CODEOWNERS ``pattern`` matches repository ``path``."""
    if not isinstance(pattern, str):
        raise TypeError("pattern must be a string")
    path = _check_path(path)
    body = pattern[1:] if pattern.startswith("\\#") else pattern
    dir_only = body.endswith("/")
    core = body.rstrip("/")
    anchored = "/" in core
    core = core.lstrip("/")
    if not core:
        return False
    regex = _compile(core, anchored)

    parts = path.split("/")
    ancestors = ["/".join(parts[:end]) for end in range(1, len(parts))]
    if dir_only:
        candidates = ancestors
    elif core == "*" or core.endswith("/*"):
        candidates = [path]
    else:
        candidates = ancestors + [path]
    return any(regex.fullmatch(candidate) for candidate in candidates)


def _winning_rule(rules: tuple[Rule, ...], path: str) -> Rule | None:
    for rule in reversed(rules):
        if rule.is_valid and pattern_matches(rule.pattern, path):
            return rule
    return None


def resolve_owners(rules: Iterable[Rule], path: str) -> tuple[str, ...]:
    """Return the owners of ``path`` from the last matching valid rule.

    Returns ``()`` when no valid rule matches or the winning rule has no owners.
    """
    rule = _winning_rule(tuple(rules), _check_path(path))
    return rule.owners if rule else ()


def _normalize_paths(tracked_paths: Iterable[str]) -> tuple[str, ...]:
    if isinstance(tracked_paths, str):
        raise TypeError("tracked_paths must be an iterable of strings, not a string")
    return tuple(sorted({_check_path(p) for p in tracked_paths}))


def resolve_file_owners(
    rules: Iterable[Rule], tracked_paths: Iterable[str]
) -> dict[str, tuple[str, ...]]:
    """Return ``{path: owners}`` for every distinct tracked path, keys sorted.

    Unowned paths map to ``()``.
    """
    rules_t = tuple(rules)
    return {p: resolve_owners(rules_t, p) for p in _normalize_paths(tracked_paths)}


def find_unowned(rules: Iterable[Rule], tracked_paths: Iterable[str]) -> tuple[str, ...]:
    """Return sorted, de-duplicated tracked paths that resolve to no owner."""
    rules_t = tuple(rules)
    return tuple(p for p in _normalize_paths(tracked_paths) if not resolve_owners(rules_t, p))


def find_shadowed_rules(rules: Iterable[Rule], tracked_paths: Iterable[str]) -> tuple[Rule, ...]:
    """Return valid rules that match tracked paths but never win for any of them.

    Rules with invalid owners are skipped (they never win anyway).  Results keep
    file order.
    """
    rules_t = tuple(rules)
    paths = _normalize_paths(tracked_paths)
    winners = {p: _winning_rule(rules_t, p) for p in paths}
    shadowed = []
    for rule in rules_t:
        if not rule.is_valid:
            continue
        matched = [p for p in paths if pattern_matches(rule.pattern, p)]
        if matched and all(winners[p] is not rule for p in matched):
            shadowed.append(rule)
    return tuple(shadowed)


def owner_file_counts(rules: Iterable[Rule], tracked_paths: Iterable[str]) -> dict[str, int]:
    """Return ``{owner: number of tracked paths it owns}``, keys sorted.

    A path with several owners counts once for each of them.
    """
    rules_t = tuple(rules)
    counts: dict[str, int] = {}
    for path in _normalize_paths(tracked_paths):
        for owner in resolve_owners(rules_t, path):
            counts[owner] = counts.get(owner, 0) + 1
    return {owner: counts[owner] for owner in sorted(counts)}


def audit_codeowners(content: str, tracked_paths: Iterable[str]) -> dict:
    """Audit CODEOWNERS ``content`` against ``tracked_paths``.

    Returns a dict with keys:

    * ``rules``: number of rules parsed.
    * ``invalid_owners``: ``{"line", "pattern", "owners"}`` dicts for each
      invalid owner token, in file order.
    * ``shadowed_rules``: ``{"line", "pattern"}`` dicts for dead valid rules.
    * ``total_paths``: number of distinct tracked paths.
    * ``owned_paths`` / ``unowned_paths``: sorted lists partitioning them.
    * ``owner_file_counts``: per-owner file counts, keys sorted.
    * ``coverage_percent``: ``owned / total * 100`` rounded to two decimals;
      ``100.0`` when there are no tracked paths.
    * ``ok``: ``True`` only when there are no invalid owners, no shadowed rules
      and no unowned paths.

    Raises ``TypeError``/``ValueError`` for malformed input.
    """
    rules = parse_rules(content)
    paths = _normalize_paths(tracked_paths)
    unowned = find_unowned(rules, paths)
    unowned_set = set(unowned)
    owned = [p for p in paths if p not in unowned_set]
    invalid = [
        {"line": r.line, "pattern": r.pattern, "owners": list(r.invalid_owners)}
        for r in rules
        if not r.is_valid
    ]
    shadowed = [
        {"line": r.line, "pattern": r.pattern}
        for r in find_shadowed_rules(rules, paths)
    ]
    total = len(paths)
    coverage = round(len(owned) * 100 / total, 2) if total else 100.0
    return {
        "rules": len(rules),
        "invalid_owners": invalid,
        "shadowed_rules": shadowed,
        "total_paths": total,
        "owned_paths": owned,
        "unowned_paths": list(unowned),
        "owner_file_counts": owner_file_counts(rules, paths),
        "coverage_percent": coverage,
        "ok": not invalid and not shadowed and not unowned,
    }
