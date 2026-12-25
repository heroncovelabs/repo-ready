"""Audit repository files against GitHub ``CODEOWNERS`` rules.

This module builds on :mod:`repo_ready.codeowners` (parser, path matcher and
owner validation) and adds a repository-level report.  :func:`audit_ownership`
takes the ``CODEOWNERS`` text and the repository's file list and reports:

* ``effective_owners``: a mapping of every de-duplicated path to its sorted
  list of owners (an empty list when the path is unowned).
* ``owner_counts``: a mapping of each owner to the number of files it owns
  (a file counts once per distinct owner of its winning rule), sorted by owner.
* ``coverage_percent``: owned files as a percentage of all files, rounded to two
  decimals; ``100.0`` when there are no files.
* ``unowned``: sorted paths that no valid rule with owners covers.
* ``shadowed_lines`` / ``invalid_owner_lines``: 1-based line numbers of rules that
  are dead (always overridden) or that name a malformed owner.

Precedence follows GitHub: the last matching valid rule wins.  Paths are
de-duplicated after normalisation, exactly as in :mod:`repo_ready.codeowners`.
Only the Python standard library is used; results are deterministic.
"""

from __future__ import annotations

from collections.abc import Iterable

from .codeowners import audit_codeowners, parse_codeowners, resolve_owners

__all__ = ["audit_ownership"]


def audit_ownership(content: str, tracked_paths: Iterable[str]) -> dict:
    """Audit ``CODEOWNERS`` ``content`` against ``tracked_paths``.

    Returns a dict with keys ``total``, ``owned``, ``unowned``,
    ``owner_counts``, ``coverage_percent``, ``shadowed_lines``,
    ``invalid_owner_lines`` and ``ok`` (true only when there are no issues and
    every file is owned).

    Raises ``TypeError`` when ``content`` is not a string or a path is not a
    string, and ``ValueError`` when a path lies outside the repository.
    """
    if not isinstance(content, str):
        raise TypeError("content must be a string")
    paths = list(tracked_paths)
    for path in paths:
        if not isinstance(path, str):
            raise TypeError("tracked paths must be strings")

    audit = audit_codeowners(content, paths)
    rules = parse_codeowners(content)

    effective_owners: dict[str, list[str]] = {}
    owner_counts: dict[str, int] = {}
    for path in sorted(set(audit.owned) | set(audit.unowned)):
        owners = tuple(sorted(set(resolve_owners(rules, path))))
        effective_owners[path] = list(owners)
        for owner in owners:
            owner_counts[owner] = owner_counts.get(owner, 0) + 1

    total = audit.total
    owned_count = len(audit.owned)
    coverage = round(owned_count * 100 / total, 2) if total else 100.0

    shadowed = sorted({i.line for i in audit.issues if i.kind == "shadowed"})
    invalid = sorted({i.line for i in audit.issues if i.kind == "invalid-owner"})

    return {
        "total": total,
        "owned": list(audit.owned),
        "unowned": list(audit.unowned),
        "effective_owners": effective_owners,
        "owner_counts": dict(sorted(owner_counts.items())),
        "coverage_percent": float(coverage),
        "shadowed_lines": shadowed,
        "invalid_owner_lines": invalid,
        "ok": audit.ok,
    }
