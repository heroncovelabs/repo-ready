"""GitHub CODEOWNERS parser, path matcher, and unowned-file coverage auditor.

:func:`audit_coverage` takes ``CODEOWNERS`` text and a list of repository
files and reports:

- the effective owners of every file (last matching valid rule wins);
- deterministic per-owner file counts (a file with several owners counts once
  for each of them);
- the coverage percentage of owned files, rounded to two decimals;
- unowned files, shadowed (dead) rules, and invalid owner handles.

Parsing, matching, and the shadowing analysis are shared with
:mod:`repo_ready.codeowners`; this module adds the per-owner and percentage
reporting on top of them.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

from .codeowners import (
    CodeownersIssue,
    CodeownersRule,
    audit_codeowners,
    parse_codeowners,
    resolve_owners,
)
from .models import repo_path

__all__ = [
    "CodeownersCoverage",
    "CodeownersIssue",
    "CodeownersRule",
    "audit_coverage",
    "effective_owners",
    "parse_codeowners",
]


@dataclass(frozen=True)
class CodeownersCoverage:
    """Coverage report produced by :func:`audit_coverage`.

    ``owner_counts`` is sorted by owner handle.  ``owners_by_path`` maps every
    de-duplicated file to its effective owners (empty when unowned).
    ``coverage_percent`` is ``owned / total * 100`` rounded to two decimals,
    and ``100.0`` when there are no files.
    """

    owners_by_path: dict[str, tuple[str, ...]]
    owner_counts: tuple[tuple[str, int], ...]
    owned: tuple[str, ...]
    unowned: tuple[str, ...]
    coverage_percent: float
    shadowed_rules: tuple[CodeownersIssue, ...]
    invalid_owners: tuple[CodeownersIssue, ...]

    @property
    def total(self) -> int:
        return len(self.owned) + len(self.unowned)

    @property
    def ok(self) -> bool:
        """``True`` when every file is owned and there are no issues."""
        return not self.unowned and not self.shadowed_rules and not self.invalid_owners


def effective_owners(content: str, path: str) -> tuple[str, ...]:
    """Return the effective owners of one repository ``path``."""
    return resolve_owners(parse_codeowners(content), path)


def audit_coverage(content: str, files: Iterable[str]) -> CodeownersCoverage:
    """Audit ``CODEOWNERS`` ``content`` against repository ``files``."""
    paths = sorted(set(map(repo_path, files)))
    base = audit_codeowners(content, paths)

    owners_by_path: dict[str, tuple[str, ...]] = {
        path: resolve_owners(base.rules, path) for path in paths
    }

    counts: dict[str, int] = {}
    for path in paths:
        for owner in owners_by_path[path]:
            counts[owner] = counts.get(owner, 0) + 1

    total = len(paths)
    percent = round(100 * len(base.owned) / total, 2) if total else 100.0

    return CodeownersCoverage(
        owners_by_path=owners_by_path,
        owner_counts=tuple(sorted(counts.items())),
        owned=base.owned,
        unowned=base.unowned,
        coverage_percent=percent,
        shadowed_rules=tuple(i for i in base.issues if i.kind == "shadowed"),
        invalid_owners=tuple(i for i in base.issues if i.kind == "invalid-owner"),
    )
