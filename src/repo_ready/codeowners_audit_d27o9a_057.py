"""CODEOWNERS parser, path matcher and unowned-file coverage auditor.

This module is the public entry point for CODEOWNERS auditing.  Parsing,
GitHub-style pattern matching (last match wins) and owner-handle validation
come from :mod:`repo_ready.codeowners`; this module adds:

* :func:`resolve_paths` -- effective owners for every path in a file list.
* :func:`owner_file_counts` -- per-owner file counts, sorted by owner.
* :func:`audit_repository` -- one deterministic report with unowned files,
  dead (shadowed) rules, invalid owner handles, per-owner counts and the
  coverage percentage.

Rules of the report:

* Paths are normalised with :func:`repo_path`; duplicates are collapsed and
  everything is reported in sorted order.
* A path is *owned* when its winning rule (last matching rule with valid
  owners) lists at least one owner.  Paths whose winning rule has no owners,
  or that match no rule, are *unowned*.
* ``coverage_percent`` is ``100 * owned / total`` rounded to two decimals;
  it is ``100.0`` when there are no tracked paths.
* Each owned path adds one to the count of every owner of its winning rule.

Only the Python standard library is used; results are deterministic.
"""

from __future__ import annotations

from collections.abc import Iterable
from fractions import Fraction

from .codeowners import CodeownersRule, audit_codeowners, parse_codeowners, resolve_owners
from .models import repo_path

__all__ = [
    "audit_repository",
    "owner_file_counts",
    "parse_rules",
    "resolve_paths",
]


def _normalise_paths(paths: Iterable[str]) -> list[str]:
    """Return sorted, de-duplicated repository paths; reject bad entries."""
    normalised: set[str] = set()
    for path in paths:
        if not isinstance(path, str):
            raise ValueError(f"tracked path must be a string: {path!r}")
        if not path.strip():
            raise ValueError("tracked path must not be empty")
        normalised.add(repo_path(path))
    return sorted(normalised)


def _parse_content(content: str) -> tuple[CodeownersRule, ...]:
    if not isinstance(content, str):
        raise ValueError("CODEOWNERS content must be a string")
    return parse_codeowners(content)


def parse_rules(content: str) -> tuple[CodeownersRule, ...]:
    """Parse CODEOWNERS ``content`` into rules in file order.

    Comments and blank lines are skipped; each rule keeps its 1-based line
    number, its pattern and its owner tokens verbatim.  Raises ``ValueError``
    for non-string ``content``.
    """
    return _parse_content(content)


def resolve_paths(content: str, paths: Iterable[str]) -> dict[str, tuple[str, ...]]:
    """Return ``{path: owners}`` for every de-duplicated path, sorted by path.

    ``owners`` is ``()`` for unowned paths.  Raises ``ValueError`` for
    non-string, empty or non-repository-relative paths and for non-string
    ``content``.
    """
    rules = _parse_content(content)
    return {path: resolve_owners(rules, path) for path in _normalise_paths(paths)}


def owner_file_counts(content: str, paths: Iterable[str]) -> dict[str, int]:
    """Return how many owned files each owner is responsible for, sorted by owner.

    A file owned by several owners (a rule naming more than one) counts once
    for each of them.  Unowned files contribute to no owner.
    """
    counts: dict[str, int] = {}
    for owners in resolve_paths(content, paths).values():
        for owner in owners:
            counts[owner] = counts.get(owner, 0) + 1
    return {owner: counts[owner] for owner in sorted(counts)}


def audit_repository(content: str, tracked_paths: Iterable[str]) -> dict:
    """Audit CODEOWNERS ``content`` against ``tracked_paths``.

    Returns a dict with keys:

    * ``rules``: number of parsed rules (valid or not).
    * ``issues``: list of ``{"line", "kind", "message"}`` dicts sorted by
      line then kind; ``kind`` is ``"invalid-owner"`` or ``"shadowed"``.
    * ``total``: number of distinct tracked paths.
    * ``owned`` / ``unowned``: sorted lists of paths.
    * ``coverage_percent``: owned share of ``total`` in percent, rounded to
      two decimals (``100.0`` when ``total`` is zero).
    * ``owner_counts``: ``{owner: file_count}`` sorted by owner.
    * ``owners_by_path``: ``{path: owners}`` for every tracked path.
    * ``ok``: true only when there are no issues and no unowned paths.

    Raises ``ValueError`` for malformed content or tracked paths.
    """
    rules = _parse_content(content)
    paths = _normalise_paths(tracked_paths)
    audit = audit_codeowners(content, paths)

    coverage = Fraction(1) if not paths else Fraction(len(audit.owned), len(paths))
    owners_by_path = {path: resolve_owners(rules, path) for path in paths}
    counts: dict[str, int] = {}
    for owners in owners_by_path.values():
        for owner in owners:
            counts[owner] = counts.get(owner, 0) + 1

    return {
        "rules": len(rules),
        "issues": [
            {"line": issue.line, "kind": issue.kind, "message": issue.message}
            for issue in audit.issues
        ],
        "total": len(paths),
        "owned": list(audit.owned),
        "unowned": list(audit.unowned),
        "coverage_percent": round(float(coverage * 100), 2),
        "owner_counts": {owner: counts[owner] for owner in sorted(counts)},
        "owners_by_path": owners_by_path,
        "ok": audit.ok,
    }
