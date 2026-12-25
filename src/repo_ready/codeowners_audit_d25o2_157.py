"""Parse GitHub CODEOWNERS files, match paths, and audit owner coverage.

* :func:`parse_codeowners` turns the file text into :class:`Rule` objects in
  file order.  Blank lines and lines whose first token starts with ``#`` are
  skipped; an inline ``#`` token ends the owner list.  ``\\#`` escapes a
  pattern starting with ``#``.
* :func:`match_pattern` implements the gitignore-style subset GitHub uses:
  a pattern without a ``/`` (other than a trailing one) matches at any depth,
  otherwise it is anchored at the repository root; a trailing ``/`` matches
  directories only (everything beneath them); a directory pattern owns
  everything beneath it, except that a final ``/*`` only matches direct
  children; ``*`` and ``?`` never cross ``/``; ``**/`` and a trailing ``/**``
  span any number of directories.
* :func:`resolve_owners` applies *last match wins*.  A rule with an invalid
  owner token is ignored entirely, and a winning rule without owners leaves
  the path unowned.
* :func:`audit_codeowners` reports invalid owner handles, dead rules (rules
  that match no tracked file, or that are overridden for every file they
  match), per-owner file counts and the coverage percentage.

Only the Python standard library is used; results are deterministic.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "MAX_OWNER_NAME_LENGTH",
    "Rule",
    "audit_codeowners",
    "is_valid_owner",
    "match_pattern",
    "normalize_path",
    "parse_codeowners",
    "resolve_file_owners",
    "resolve_owners",
]

# GitHub user and organisation names are at most 39 characters.
MAX_OWNER_NAME_LENGTH = 39

_USER_RE = re.compile(r"@([A-Za-z0-9](?:-?[A-Za-z0-9])*)")
_TEAM_RE = re.compile(r"@([A-Za-z0-9](?:-?[A-Za-z0-9])*)/[A-Za-z0-9_.-]+")
_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+")


@dataclass(frozen=True)
class Rule:
    """One CODEOWNERS line; ``line`` is its 1-based line number."""

    line: int
    pattern: str
    owners: tuple[str, ...]

    @property
    def valid(self) -> bool:
        """``True`` when every owner token is a valid handle."""
        return all(is_valid_owner(owner) for owner in self.owners)


def is_valid_owner(token: object) -> bool:
    """Return ``True`` for ``@user``, ``@org/team`` or an email address.

    User and organisation names are at most :data:`MAX_OWNER_NAME_LENGTH`
    characters, alphanumeric with single inner hyphens.  Anything else,
    including non-string values, is invalid.
    """
    if not isinstance(token, str):
        return False
    match = _USER_RE.fullmatch(token)
    if match:
        return len(match.group(1)) <= MAX_OWNER_NAME_LENGTH
    match = _TEAM_RE.fullmatch(token)
    if match:
        return len(match.group(1)) <= MAX_OWNER_NAME_LENGTH
    return bool(_EMAIL_RE.fullmatch(token))


def parse_codeowners(text: str) -> tuple[Rule, ...]:
    """Parse CODEOWNERS ``text`` into rules in file order.

    Owner tokens are kept verbatim so invalid ones can be reported.  Raises
    ``TypeError`` when ``text`` is not a string.
    """
    if not isinstance(text, str):
        raise TypeError("CODEOWNERS content must be a string")
    rules: list[Rule] = []
    for number, raw in enumerate(text.splitlines(), start=1):
        tokens = raw.split()
        if not tokens or tokens[0].startswith("#"):
            continue
        pattern, *rest = tokens
        owners: list[str] = []
        for token in rest:
            if token.startswith("#"):
                break
            owners.append(token)
        rules.append(Rule(number, pattern, tuple(owners)))
    return tuple(rules)


def normalize_path(path: str) -> str:
    """Return a repository-relative POSIX path with any leading ``./`` removed.

    Raises ``TypeError`` for non-strings and ``ValueError`` for empty paths,
    absolute paths, or paths with empty segments (``a//b``, trailing ``/``).
    """
    if not isinstance(path, str):
        raise TypeError("path must be a string")
    if path.startswith("./"):
        path = path[2:]
    if not path:
        raise ValueError("path must not be empty")
    if path.startswith("/"):
        raise ValueError(f"path must be repository-relative: {path!r}")
    if any(part == "" for part in path.split("/")):
        raise ValueError(f"path has an empty segment: {path!r}")
    return path


def match_pattern(pattern: str, path: str) -> bool:
    """Return ``True`` when CODEOWNERS ``pattern`` covers repository ``path``.

    ``path`` must already be normalised (see :func:`normalize_path`).
    """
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
    # Every ancestor directory of the path.
    candidates = ["/".join(parts[:end]) for end in range(1, len(parts))]
    if not dir_only:
        if body == "*" or body.endswith("/*"):
            # A final "*" only matches direct children, never ancestors.
            candidates = []
        candidates.append(path)
    return any(regex.fullmatch(candidate) for candidate in candidates)


def _compile(body: str, anchored: bool) -> re.Pattern[str]:
    out: list[str] = [] if anchored else ["(?:.*/)?"]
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


def _winning_rule(rules: Iterable[Rule], path: str) -> Rule | None:
    """Return the last valid rule matching ``path``, or ``None``."""
    winner: Rule | None = None
    for rule in rules:
        if rule.valid and match_pattern(rule.pattern, path):
            winner = rule
    return winner


def resolve_owners(rules: Iterable[Rule], path: str) -> tuple[str, ...]:
    """Return the owners of ``path`` under last-match-wins precedence.

    Invalid rules are ignored.  Returns ``()`` when no valid rule matches or
    the winning rule lists no owners.  Raises ``ValueError`` for malformed
    paths (see :func:`normalize_path`).
    """
    rule = _winning_rule(tuple(rules), normalize_path(path))
    return rule.owners if rule else ()


def resolve_file_owners(
    rules: Iterable[Rule], paths: Iterable[str]
) -> dict[str, tuple[str, ...]]:
    """Return ``{path: owners}`` for every distinct path in ``paths``.

    Paths are normalised (see :func:`normalize_path`) and the result is keyed
    in sorted order.  Unowned paths map to ``()``.  Raises ``TypeError`` when
    ``paths`` is a string or holds non-strings, and ``ValueError`` for
    malformed paths.
    """
    rule_list = tuple(rules)
    resolved: dict[str, tuple[str, ...]] = {}
    for path in sorted({normalize_path(p) for p in _as_paths(paths)}):
        winner = _winning_rule(rule_list, path)
        resolved[path] = winner.owners if winner else ()
    return resolved


def audit_codeowners(text: str, tracked_paths: Iterable[str]) -> dict:
    """Audit CODEOWNERS ``text`` against the repository's tracked files.

    Returns a dict with keys:

    * ``files``: number of distinct tracked paths.
    * ``owned`` / ``unowned``: counts of paths with / without an effective owner.
    * ``coverage_percent``: ``owned / files * 100`` rounded to 2 decimals
      (``100.0`` when there are no files).
    * ``owner_counts``: ``{owner: count}`` sorted by owner; a path counts once
      for each owner of its winning rule.
    * ``unowned_paths``: sorted list of unowned paths.
    * ``invalid_owners``: ``{"line", "pattern", "owner"}`` dicts in file order
      for every malformed owner token.
    * ``dead_rules``: ``{"line", "pattern", "reason"}`` dicts for valid rules
      that match no tracked path (``"no-match"``) or that match paths but never
      win (``"shadowed"``), in file order.
    * ``ok``: ``True`` only when there are no invalid owners and no unowned paths.

    Raises ``TypeError`` for a non-string ``text`` or non-string paths, and
    ``ValueError`` for malformed paths.
    """
    rules = parse_codeowners(text)
    paths = sorted({normalize_path(p) for p in _as_paths(tracked_paths)})

    owner_counts: dict[str, int] = {}
    unowned_paths: list[str] = []
    winners: dict[str, Rule | None] = {}
    for path in paths:
        winner = _winning_rule(rules, path)
        winners[path] = winner
        if winner is None or not winner.owners:
            unowned_paths.append(path)
            continue
        for owner in dict.fromkeys(winner.owners):
            owner_counts[owner] = owner_counts.get(owner, 0) + 1

    invalid_owners = [
        {"line": rule.line, "pattern": rule.pattern, "owner": owner}
        for rule in rules
        for owner in rule.owners
        if not is_valid_owner(owner)
    ]

    dead_rules: list[dict] = []
    for rule in rules:
        if not rule.valid:
            continue
        matched = [p for p in paths if match_pattern(rule.pattern, p)]
        if not matched:
            dead_rules.append({"line": rule.line, "pattern": rule.pattern, "reason": "no-match"})
        elif all(winners[p] is not rule for p in matched):
            dead_rules.append({"line": rule.line, "pattern": rule.pattern, "reason": "shadowed"})

    files = len(paths)
    owned = files - len(unowned_paths)
    coverage = round(100.0 * owned / files, 2) if files else 100.0
    return {
        "files": files,
        "owned": owned,
        "unowned": len(unowned_paths),
        "coverage_percent": coverage,
        "owner_counts": {owner: owner_counts[owner] for owner in sorted(owner_counts)},
        "unowned_paths": unowned_paths,
        "invalid_owners": invalid_owners,
        "dead_rules": dead_rules,
        "ok": not invalid_owners and not unowned_paths,
    }


def _as_paths(tracked_paths: Iterable[str]) -> list[str]:
    if isinstance(tracked_paths, str):
        raise TypeError("tracked_paths must be an iterable of strings, not a string")
    paths = list(tracked_paths)
    for item in paths:
        if not isinstance(item, str):
            raise TypeError("tracked_paths must contain only strings")
    return paths
