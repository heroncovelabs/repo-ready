"""CODEOWNERS parser, path matcher and unowned-file coverage auditor.

This module builds on :mod:`repo_ready.codeowners` for the GitHub-compatible
parts (comments, anchored and unanchored patterns, globs, last-match-wins
precedence, owner validation and dead-rule detection) and adds a single
:func:`audit_coverage` entry point that reports, for a list of repository
files:

* ``total``: number of distinct tracked paths.
* ``owned`` / ``unowned``: counts of paths whose winning rule has owners, and
  of paths with no winning rule or a winning rule without owners.
* ``unowned_files``: the sorted unowned paths.
* ``owner_counts``: ``{owner: files}`` sorted by owner; a file counts once for
  each distinct owner of its winning rule.
* ``coverage_percent``: ``owned / total * 100`` rounded to two decimals; ``100.0``
  when there are no tracked paths.
* ``issues``: ``{"line", "kind", "message"}`` dicts for invalid owner tokens
  (``"invalid-owner"``) and shadowed rules (``"shadowed"``), ordered by line.

Inputs are validated: ``content`` must be a string and every tracked path must
be a non-empty string (after stripping whitespace); otherwise ``TypeError`` or
``ValueError`` is raised.  Results are deterministic.
"""

from __future__ import annotations

from collections.abc import Iterable

from .codeowners import audit_codeowners, is_valid_owner, parse_codeowners, resolve_owners

__all__ = [
    "audit_coverage",
    "is_valid_owner",
    "parse_codeowners",
    "resolve_effective_owners",
    "resolve_owners",
]


def resolve_effective_owners(content: str, tracked_paths: Iterable[str]) -> dict[str, tuple[str, ...]]:
    """Map each distinct tracked path to its effective owners, sorted by path.

    A path with no winning rule, or whose winning rule has no owners, maps to
    an empty tuple.  Raises the same errors as :func:`audit_coverage`.
    """
    if not isinstance(content, str):
        raise TypeError("content must be a string")
    paths = list(tracked_paths)
    for path in paths:
        if not isinstance(path, str):
            raise TypeError("tracked paths must be strings")
        if not path.strip():
            raise ValueError("tracked paths must be non-empty")
    rules = parse_codeowners(content)
    return {path: resolve_owners(rules, path) for path in sorted(set(paths))}


def audit_coverage(content: str, tracked_paths: Iterable[str]) -> dict:
    """Audit ``CODEOWNERS`` ``content`` against ``tracked_paths``.

    Raises ``TypeError`` when ``content`` is not a string or a tracked path is
    not a string, and ``ValueError`` when a tracked path is empty or blank.
    """
    if not isinstance(content, str):
        raise TypeError("content must be a string")
    paths = list(tracked_paths)
    for path in paths:
        if not isinstance(path, str):
            raise TypeError("tracked paths must be strings")
        if not path.strip():
            raise ValueError("tracked paths must be non-empty")

    audit = audit_codeowners(content, paths)
    rules = audit.rules

    counts: dict[str, int] = {}
    for path in audit.owned:
        for owner in sorted(set(resolve_owners(rules, path))):
            counts[owner] = counts.get(owner, 0) + 1

    total = audit.total
    coverage = round(100 * len(audit.owned) / total, 2) if total else 100.0

    return {
        "total": total,
        "owned": len(audit.owned),
        "unowned": len(audit.unowned),
        "unowned_files": list(audit.unowned),
        "owner_counts": {owner: counts[owner] for owner in sorted(counts)},
        "coverage_percent": coverage,
        "issues": [
            {"line": issue.line, "kind": issue.kind, "message": issue.message}
            for issue in audit.issues
        ],
    }
