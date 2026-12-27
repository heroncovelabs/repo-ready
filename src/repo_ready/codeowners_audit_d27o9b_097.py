"""Audit ``CODEOWNERS`` coverage of a repository file list.

This module builds on :mod:`repo_ready.codeowners` (parser and path matcher)
and adds a summary for a list of repository files:

* ``owned`` / ``unowned`` file counts and the coverage percentage;
* deterministic per-owner file counts (a file counts once for each owner of
  its winning rule);
* ``dead_rules``: line numbers of valid rules whose every matching path is
  overridden by a later rule (last match wins);
* ``invalid_owners``: malformed owner handles, with their rule line numbers.

Precedence, anchoring and glob rules are those of :mod:`repo_ready.codeowners`.
Paths are compared as given after de-duplication; output is sorted so that
repeated runs over the same input produce identical results.
"""

from __future__ import annotations

from collections.abc import Iterable

from .codeowners import audit_codeowners, parse_codeowners, resolve_owners

__all__ = ["audit_coverage", "parse_rules", "resolve_effective_owners"]


def parse_rules(content: str) -> list[dict]:
    """Parse CODEOWNERS ``content`` into rule dicts in file order.

    Each dict has ``line`` (1-based), ``pattern`` and ``owners`` (a list of the
    owner tokens as written).  Comments and blank lines produce no rule.

    Raises ``TypeError`` when ``content`` is not a string.
    """
    if not isinstance(content, str):
        raise TypeError("content must be a string")
    return [
        {"line": rule.line, "pattern": rule.pattern, "owners": list(rule.owners)}
        for rule in parse_codeowners(content)
    ]


def resolve_effective_owners(content: str, tracked_paths: Iterable[str]) -> dict[str, list[str]]:
    """Return ``{path: owners}`` for each distinct tracked path, sorted by path.

    The owners are those of the last matching valid rule; a path matched by no
    rule, or by a rule with no owners, maps to an empty list.

    Raises ``TypeError`` for a non-string ``content`` or non-string paths and
    ``ValueError`` for an empty path.
    """
    if not isinstance(content, str):
        raise TypeError("content must be a string")
    paths = sorted(set(_validate_paths(tracked_paths)))
    rules = parse_codeowners(content)
    return {path: list(resolve_owners(rules, path)) for path in paths}


def _validate_paths(tracked_paths: Iterable[str]) -> list[str]:
    if isinstance(tracked_paths, (str, bytes)):
        raise TypeError("tracked_paths must be an iterable of strings, not a single string")
    paths = []
    for path in tracked_paths:
        if not isinstance(path, str):
            raise TypeError(f"tracked path must be a string, got {type(path).__name__}")
        if not path.strip():
            raise ValueError("tracked path must not be empty")
        paths.append(path)
    return paths


def audit_coverage(content: str, tracked_paths: Iterable[str]) -> dict:
    """Return the CODEOWNERS coverage summary for ``tracked_paths``.

    ``content`` is the text of a CODEOWNERS file and ``tracked_paths`` the
    repository-relative file paths.  The result is a dict with keys:

    * ``total_files``: number of distinct tracked paths.
    * ``owned_files`` / ``unowned_files``: counts of paths with / without owners.
    * ``unowned_paths``: sorted list of unowned paths.
    * ``per_owner_counts``: ``{owner: file_count}`` sorted by owner.
    * ``coverage_percent``: owned share in percent, rounded to two decimals
      (``100.0`` when there are no tracked paths).
    * ``dead_rules``: sorted line numbers of shadowed rules.
    * ``invalid_owners``: ``[{"line": n, "owner": token}]`` sorted by line
      then owner.
    * ``issues``: messages of every issue, in line order.

    Raises ``TypeError`` for a non-string ``content`` or non-string paths and
    ``ValueError`` for an empty path.
    """
    if not isinstance(content, str):
        raise TypeError("content must be a string")
    paths = sorted(set(_validate_paths(tracked_paths)))

    rules = parse_codeowners(content)
    audit = audit_codeowners(content, paths)

    per_owner: dict[str, int] = {}
    for path in audit.owned:
        for owner in resolve_owners(rules, path):
            per_owner[owner] = per_owner.get(owner, 0) + 1

    total = len(paths)
    owned = len(audit.owned)
    coverage = round(100.0 * owned / total, 2) if total else 100.0

    invalid = sorted(
        (
            {"line": rule.line, "owner": owner}
            for rule in rules
            for owner in rule.invalid_owners
        ),
        key=lambda item: (item["line"], item["owner"]),
    )
    dead = sorted({issue.line for issue in audit.issues if issue.kind == "shadowed"})

    return {
        "total_files": total,
        "owned_files": owned,
        "unowned_files": len(audit.unowned),
        "unowned_paths": list(audit.unowned),
        "per_owner_counts": {owner: per_owner[owner] for owner in sorted(per_owner)},
        "coverage_percent": coverage,
        "dead_rules": dead,
        "invalid_owners": invalid,
        "issues": [issue.message for issue in audit.issues],
    }
