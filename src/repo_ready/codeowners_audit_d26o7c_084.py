"""Audit ``CODEOWNERS`` coverage of a repository file list.

:func:`audit_repo_codeowners` takes the text of a ``CODEOWNERS`` file and the
list of repository file paths.  It reuses the parser and last-match-wins
resolver from :mod:`repo_ready.codeowners` and reports:

* ``owned`` / ``unowned``: the sorted, de-duplicated paths that do or do not
  have an effective owner (a path whose winning rule has no owners is unowned,
  and so is a path matched by nothing).
* ``owner_counts``: for each owner, how many owned paths it effectively owns,
  sorted by owner name.
* ``coverage_percent``: ``100 * owned / total`` rounded to two decimals; ``100.0``
  when there are no paths.
* ``issues``: ``invalid-owner`` and ``shadowed`` findings, sorted by line.

Only the Python standard library is used; results are deterministic.
"""

from __future__ import annotations

from collections.abc import Iterable

from .codeowners import (
    audit_codeowners,
    is_valid_owner,
    parse_codeowners,
    resolve_owners,
)

__all__ = [
    "audit_repo_codeowners",
    "is_valid_owner",
    "parse_codeowners",
    "resolve_file_owners",
    "resolve_owners",
]


def _validate_content_and_paths(content: object, tracked_paths: Iterable[object]) -> list[str]:
    if not isinstance(content, str):
        raise TypeError("content must be a string")
    paths = list(tracked_paths)
    for path in paths:
        if not isinstance(path, str):
            raise TypeError("tracked paths must be strings")
        if not path.strip():
            raise ValueError("tracked paths must not be empty")
    return paths


def resolve_file_owners(content: str, tracked_paths: Iterable[str]) -> dict[str, tuple[str, ...]]:
    """Map each sorted, de-duplicated path to its effective owners.

    Owners come from the last matching valid rule; a path with no owners maps
    to an empty tuple.  Raises the same errors as :func:`audit_repo_codeowners`.
    """
    paths = _validate_content_and_paths(content, tracked_paths)
    rules = parse_codeowners(content)
    return {path: resolve_owners(rules, path) for path in sorted(set(paths))}


def audit_repo_codeowners(content: str, tracked_paths: Iterable[str]) -> dict:
    """Audit ``CODEOWNERS`` ``content`` against ``tracked_paths``.

    Returns a dict with keys ``rule_count``, ``total``, ``owned``, ``unowned``,
    ``owner_counts``, ``coverage_percent``, ``issues`` (dicts with ``line``,
    ``kind`` and ``message``) and ``ok`` (true only when there are no issues
    and no unowned paths).

    Raises ``TypeError`` when ``content`` is not a string or a path is not a
    string, and ``ValueError`` when a path is empty or blank.
    """
    paths = _validate_content_and_paths(content, tracked_paths)

    audit = audit_codeowners(content, paths)

    owner_counts: dict[str, int] = {}
    for path in audit.owned:
        for owner in resolve_owners(audit.rules, path):
            owner_counts[owner] = owner_counts.get(owner, 0) + 1

    total = audit.total
    coverage_percent = round(100 * len(audit.owned) / total, 2) if total else 100.0

    return {
        "rule_count": len(audit.rules),
        "total": total,
        "owned": list(audit.owned),
        "unowned": list(audit.unowned),
        "owner_counts": {owner: owner_counts[owner] for owner in sorted(owner_counts)},
        "coverage_percent": coverage_percent,
        "issues": [
            {"line": issue.line, "kind": issue.kind, "message": issue.message}
            for issue in audit.issues
        ],
        "ok": audit.ok,
    }
