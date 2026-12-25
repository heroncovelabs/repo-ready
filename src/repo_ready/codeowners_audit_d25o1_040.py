"""Report per-file ownership and owner coverage for a ``CODEOWNERS`` file.

Parsing, pattern matching, and *last match wins* resolution come from
:mod:`repo_ready.codeowners` (comments, ``\\#`` escapes, anchored ``/x`` versus
unanchored ``x`` patterns, ``dir/`` prefixes, and ``*``/``?``/``**`` globs).
:func:`audit_ownership` builds on them to give, for a list of repository
files, each file's effective owners, the unowned files, the dead rules that
later rules always shadow, the invalid owner handles, deterministic per-owner
file counts, and the coverage percentage.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass

from .codeowners import CodeownersRule, audit_codeowners, parse_codeowners, resolve_owners

__all__ = [
    "CodeownersRule",
    "InvalidOwner",
    "OwnershipReport",
    "audit_ownership",
    "parse_codeowners",
    "resolve_owners",
]


@dataclass(frozen=True)
class InvalidOwner:
    """An owner token on ``line`` that is not a user, team, or email."""

    line: int
    pattern: str
    owner: str


@dataclass(frozen=True)
class OwnershipReport:
    """Result of :func:`audit_ownership`; every sequence is deterministic.

    ``effective_owners`` maps each de-duplicated file, sorted, to its owners
    (``()`` when unowned).  ``owner_counts`` pairs each owner with the number
    of files it owns, by descending count then owner name.  ``dead_rules`` are
    valid rules that match files but never win for any of them.
    """

    effective_owners: tuple[tuple[str, tuple[str, ...]], ...]
    unowned: tuple[str, ...]
    dead_rules: tuple[CodeownersRule, ...]
    invalid_owners: tuple[InvalidOwner, ...]
    owner_counts: tuple[tuple[str, int], ...]
    coverage_percent: float

    @property
    def ok(self) -> bool:
        """Return ``True`` when every file is owned and no rule is dead or invalid."""
        return not (self.unowned or self.dead_rules or self.invalid_owners)


def audit_ownership(content: str, paths: Iterable[str]) -> OwnershipReport:
    """Audit ``CODEOWNERS`` text against repository ``paths``.

    ``coverage_percent`` is the share of files with an owner, rounded to two
    decimals, and ``100.0`` when ``paths`` is empty.
    """
    audit = audit_codeowners(content, paths)
    files = sorted(audit.owned + audit.unowned)
    effective = tuple((path, resolve_owners(audit.rules, path)) for path in files)

    counts = Counter(owner for _, owners in effective for owner in owners)
    owner_counts = tuple(sorted(counts.items(), key=lambda item: (-item[1], item[0])))

    shadowed_lines = {issue.line for issue in audit.issues if issue.kind == "shadowed"}
    dead_rules = tuple(rule for rule in audit.rules if rule.line in shadowed_lines)
    invalid_owners = tuple(
        InvalidOwner(rule.line, rule.pattern, owner)
        for rule in audit.rules
        for owner in rule.invalid_owners
    )

    return OwnershipReport(
        effective_owners=effective,
        unowned=audit.unowned,
        dead_rules=dead_rules,
        invalid_owners=invalid_owners,
        owner_counts=owner_counts,
        coverage_percent=round(float(audit.coverage * 100), 2),
    )
