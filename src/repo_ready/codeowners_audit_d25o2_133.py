"""Audit GitHub ``CODEOWNERS`` coverage of a repository file list.

This module builds on :mod:`repo_ready.codeowners` (parser, matcher and
last-match-wins resolution) and adds:

* :func:`effective_owners` - owners of one path, using the last matching rule.
* :func:`audit_ownership` - a deterministic report for a list of tracked
  paths: owned and unowned paths, per-owner file counts, a coverage percentage,
  and issues (invalid owner handles, shadowed dead rules).

Rules and their precedence follow :mod:`repo_ready.codeowners`.  Only the
Python standard library is used; results are deterministic (sorted).
"""

from __future__ import annotations

from collections.abc import Iterable

from .codeowners import (
    CodeownersRule,
    audit_codeowners,
    parse_codeowners,
    resolve_owners,
)

__all__ = [
    "audit_ownership",
    "coverage_percent",
    "effective_owners",
    "parse_rules",
    "resolve_file_owners",
]


def _validate_paths(tracked_paths: object) -> list[str]:
    """Return the tracked paths as a list of strings, validating each one."""
    if isinstance(tracked_paths, str) or not isinstance(tracked_paths, Iterable):
        raise TypeError("tracked_paths must be an iterable of path strings")
    paths: list[str] = []
    for item in tracked_paths:
        if not isinstance(item, str):
            raise TypeError("tracked paths must be strings")
        if not item.strip():
            raise ValueError("tracked paths must be non-empty")
        paths.append(item)
    return paths


def coverage_percent(coverage: object) -> float:
    """Convert an owned/total fraction into a percentage rounded to 2 places."""
    return round(float(coverage) * 100, 2)  # type: ignore[arg-type]


def effective_owners(content: str, path: str) -> tuple[str, ...]:
    """Return the owners of ``path`` under the ``CODEOWNERS`` text ``content``.

    The last matching rule wins; rules with invalid owners are skipped.  The
    result is ``()`` when no rule applies or the winning rule has no owners.
    """
    if not isinstance(content, str):
        raise TypeError("content must be a string")
    if not isinstance(path, str):
        raise TypeError("path must be a string")
    if not path.strip():
        raise ValueError("path must be non-empty")
    return resolve_owners(parse_codeowners(content), path)


def parse_rules(content: str) -> tuple[CodeownersRule, ...]:
    """Parse ``CODEOWNERS`` text into rules in file order.

    Comments and blank lines are skipped; inline ``#`` comments end a line.
    Raises ``TypeError`` when ``content`` is not a string.
    """
    if not isinstance(content, str):
        raise TypeError("content must be a string")
    return parse_codeowners(content)


def resolve_file_owners(content: str, file_paths: Iterable[str]) -> dict[str, tuple[str, ...]]:
    """Return ``{path: owners}`` for every path in ``file_paths``, sorted by path.

    Each owner tuple follows last-match-wins, as :func:`effective_owners` does.
    Unowned paths map to ``()``.  Raises ``TypeError`` for a non-string
    ``content`` or non-string paths and ``ValueError`` for an empty path.
    """
    if not isinstance(content, str):
        raise TypeError("content must be a string")
    paths = sorted(set(_validate_paths(file_paths)))
    rules = parse_codeowners(content)
    return {path: resolve_owners(rules, path) for path in paths}


def audit_ownership(content: str, tracked_paths: Iterable[str]) -> dict:
    """Audit ``CODEOWNERS`` text against ``tracked_paths``.

    Returns a dict with keys:

    * ``total``: number of distinct tracked paths.
    * ``owned`` / ``unowned``: sorted lists of paths with / without an owner.
    * ``owner_counts``: ``{owner: file_count}`` sorted by owner; a path owned by
      several handles counts once for each of them.
    * ``coverage_percent``: owned share of ``total`` in percent, rounded to two
      places (``100.0`` when there are no tracked paths).
    * ``issues``: sorted ``{"line", "kind", "message"}`` dicts, where ``kind`` is
      ``"invalid-owner"`` or ``"shadowed"``.
    * ``ok``: true only when there are no issues and no unowned paths.

    Raises ``TypeError`` for a non-string ``content`` or non-string paths and
    ``ValueError`` for an empty path.
    """
    if not isinstance(content, str):
        raise TypeError("content must be a string")
    paths = _validate_paths(tracked_paths)

    audit = audit_codeowners(content, paths)
    counts: dict[str, int] = {}
    for path in audit.owned:
        for owner in resolve_owners(audit.rules, path):
            counts[owner] = counts.get(owner, 0) + 1

    return {
        "total": audit.total,
        "owned": sorted(audit.owned),
        "unowned": sorted(audit.unowned),
        "owner_counts": {owner: counts[owner] for owner in sorted(counts)},
        "coverage_percent": coverage_percent(audit.coverage),
        "issues": [
            {"line": issue.line, "kind": issue.kind, "message": issue.message}
            for issue in audit.issues
        ],
        "ok": audit.ok,
    }
