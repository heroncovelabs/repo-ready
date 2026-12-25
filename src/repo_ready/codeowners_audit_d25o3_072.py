"""GitHub CODEOWNERS parser, path matcher, and unowned-file coverage auditor.

This module is the public entry point for CODEOWNERS analysis.  It builds on
the rule engine in :mod:`repo_ready.codeowners` (which implements GitHub's
gitignore-style patterns and *last match wins* precedence) and adds:

* :func:`parse_rules` - parse ``CODEOWNERS`` text into ordered rules; comments
  and blank lines are skipped and line numbers are 1-based.
* :func:`match_path` - test whether one pattern matches one repository path,
  honouring anchoring (a leading ``/`` or an interior ``/`` anchors the pattern
  at the root; otherwise it matches at any depth).
* :func:`resolve_path` - the effective owners of one path (``()`` when unowned).
* :func:`audit_ownership` - resolve owners for a list of tracked paths and
  report, deterministically:

  - ``owners``: ``{path: [owners...]}`` for every de-duplicated path;
  - ``owned`` / ``unowned``: sorted path lists that partition the paths;
  - ``per_owner``: ``{owner: file count}`` sorted by owner, counting each owned
    file once per owner that is named by its winning rule;
  - ``coverage_percent``: owned share of the paths, as a float rounded to two
    decimals (``100.0`` when there are no paths);
  - ``issues``: dicts with ``line``, ``kind`` (``"invalid-owner"`` or
    ``"shadowed"`` for dead rules) and ``message``;
  - ``ok``: ``True`` only when there are no issues and nothing is unowned.

Malformed inputs raise ``TypeError`` (wrong type) or ``ValueError`` (empty
string).  Only the Python standard library is used; results are deterministic.
"""

from __future__ import annotations

from collections.abc import Iterable

from .codeowners import CodeownersRule, audit_codeowners, parse_codeowners, resolve_owners

__all__ = ["audit_ownership", "match_path", "parse_rules", "resolve_path"]


def _require_text(value: object, name: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string")
    if not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value


def parse_rules(content: str) -> tuple[CodeownersRule, ...]:
    """Parse ``CODEOWNERS`` text into rules in file order.

    Raises ``TypeError`` when ``content`` is not a string.
    """
    if not isinstance(content, str):
        raise TypeError("content must be a string")
    return parse_codeowners(content)


def match_path(pattern: str, path: str) -> bool:
    """Return ``True`` when the CODEOWNERS ``pattern`` matches repository ``path``.

    Raises ``ValueError`` for an empty pattern or path, ``TypeError`` for
    non-string arguments.
    """
    _require_text(pattern, "pattern")
    _require_text(path, "path")
    return CodeownersRule(0, pattern, ()).matches(path)


def resolve_path(rules: Iterable[CodeownersRule], path: str) -> tuple[str, ...]:
    """Return the effective owners of ``path``; ``()`` when it is unowned."""
    _require_text(path, "path")
    return resolve_owners(tuple(rules), path)


def audit_ownership(content: str, tracked_paths: Iterable[str]) -> dict:
    """Audit ``CODEOWNERS`` text against ``tracked_paths``.

    Raises ``TypeError`` when ``content`` is not a string or a path is not a
    string, and ``ValueError`` when a path is empty or whitespace only.
    """
    if not isinstance(content, str):
        raise TypeError("content must be a string")
    paths = []
    for path in tracked_paths:
        paths.append(_require_text(path, "tracked path"))

    audit = audit_codeowners(content, paths)

    owners_by_path: dict[str, list[str]] = {}
    counts: dict[str, int] = {}
    for path in audit.owned:
        owners = list(resolve_owners(audit.rules, path))
        owners_by_path[path] = owners
        for owner in owners:
            counts[owner] = counts.get(owner, 0) + 1
    for path in audit.unowned:
        owners_by_path[path] = []

    owners_by_path = {path: owners_by_path[path] for path in sorted(owners_by_path)}
    coverage_percent = round(float(audit.coverage * 100), 2)

    return {
        "owners": owners_by_path,
        "owned": list(audit.owned),
        "unowned": list(audit.unowned),
        "total": audit.total,
        "per_owner": {owner: counts[owner] for owner in sorted(counts)},
        "coverage_percent": coverage_percent,
        "issues": [
            {"line": issue.line, "kind": issue.kind, "message": issue.message}
            for issue in audit.issues
        ],
        "ok": audit.ok,
    }
