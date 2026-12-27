"""Audit CODEOWNERS coverage of a repository file list.

This module builds on :mod:`repo_ready.codeowners` (parser, matcher and
last-match-wins resolution) and adds a single entry point,
:func:`audit_owners`, which reports for a list of repository paths:

* ``owned`` / ``unowned``: sorted, de-duplicated paths with / without an
  effective owner.  A path is unowned when no valid rule matches it or when
  its winning rule lists no owners.
* ``owner_counts``: mapping of owner handle to the number of owned paths it
  effectively owns, keys sorted.  A path owned by several handles counts once
  for each of them.
* ``coverage_percent``: owned paths as a percentage of all paths, rounded to
  two decimals; ``100.0`` when there are no paths.
* ``invalid_owners``: ``{"line", "message"}`` entries for rules holding
  malformed owner tokens, in line order.  Such rules are ignored for matching.
* ``dead_rules``: sorted line numbers of valid rules that match paths but never
  win for any of them because later rules override them.

Only the Python standard library is used; results are deterministic.
"""

from __future__ import annotations

from collections.abc import Iterable

from .codeowners import audit_codeowners, parse_codeowners, resolve_owners

__all__ = ["audit_owners"]


def _validate_paths(tracked_paths: Iterable[str]) -> list[str]:
    paths: list[str] = []
    for path in tracked_paths:
        if not isinstance(path, str):
            raise TypeError("tracked paths must be strings")
        if not path.strip():
            raise ValueError("tracked paths must be non-empty")
        paths.append(path)
    return paths


def audit_owners(content: str, tracked_paths: Iterable[str]) -> dict:
    """Audit ``CODEOWNERS`` text against ``tracked_paths``.

    Raises ``TypeError`` when ``content`` is not a string or a path is not a
    string, and ``ValueError`` when a path is empty or whitespace only.
    """
    if not isinstance(content, str):
        raise TypeError("CODEOWNERS content must be a string")
    paths = _validate_paths(tracked_paths)

    audit = audit_codeowners(content, paths)
    rules = parse_codeowners(content)

    owner_counts: dict[str, int] = {}
    for path in audit.owned:
        for owner in resolve_owners(rules, path):
            owner_counts[owner] = owner_counts.get(owner, 0) + 1

    coverage_percent = round(float(audit.coverage * 100), 2)

    invalid_owners = [
        {"line": issue.line, "message": issue.message}
        for issue in audit.issues
        if issue.kind == "invalid-owner"
    ]
    dead_rules = sorted(
        {issue.line for issue in audit.issues if issue.kind == "shadowed"}
    )

    return {
        "total": audit.total,
        "owned": list(audit.owned),
        "unowned": list(audit.unowned),
        "owner_counts": {owner: owner_counts[owner] for owner in sorted(owner_counts)},
        "coverage_percent": coverage_percent,
        "invalid_owners": invalid_owners,
        "dead_rules": dead_rules,
    }
