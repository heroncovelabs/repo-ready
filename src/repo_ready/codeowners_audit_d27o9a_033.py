"""GitHub CODEOWNERS parser, path matcher, and unowned-file coverage auditor.

Builds on :mod:`repo_ready.codeowners` and adds the report used by the
``codeowners`` audit: per-owner file counts and a coverage percentage.

- :func:`parse_rules` parses ``CODEOWNERS`` text.  Blank lines and ``#``
  comments are ignored; a ``#`` token after the pattern starts an inline
  comment, so ``*.js @js-owner #note`` has owner ``@js-owner`` only.
- :func:`match_pattern` applies one pattern to a repository path.  Patterns
  with a ``/`` (other than a trailing one) are anchored at the root; others
  match at any depth.
- :func:`resolve_owners` applies last-match-wins precedence.
- :func:`audit_repository` reports unowned paths, shadowed (dead) rules and
  invalid owner handles, together with deterministic per-owner counts and
  the coverage percentage.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field

from .codeowners import (
    CodeownersIssue,
    CodeownersRule,
    audit_codeowners,
    is_valid_owner,
    parse_codeowners,
    resolve_owners,
)
from .codeowners import _matches as _match

__all__ = [
    "CodeownersReport",
    "audit_repository",
    "coverage_percent",
    "is_valid_owner",
    "match_pattern",
    "owner_file_counts",
    "parse_rules",
    "resolve_owners",
]


@dataclass(frozen=True)
class CodeownersReport:
    """Coverage report for one ``CODEOWNERS`` file against tracked paths.

    ``owner_counts`` maps each owner handle to the number of tracked files it
    owns (sorted by handle); a file with several owners counts for each.
    ``coverage`` is the owned share of tracked files in percent, rounded to
    two decimals (``100.0`` when there are no tracked files).
    ``dead_rules`` lists line numbers of rules shadowed by later rules;
    ``invalid_owners`` lists ``(line, token)`` pairs for malformed handles.
    """

    rules: tuple[CodeownersRule, ...]
    issues: tuple[CodeownersIssue, ...]
    owned: tuple[str, ...]
    unowned: tuple[str, ...]
    owner_counts: dict[str, int] = field(default_factory=dict)
    coverage: float = 100.0

    @property
    def dead_rules(self) -> tuple[int, ...]:
        return tuple(sorted({i.line for i in self.issues if i.kind == "shadowed"}))

    @property
    def invalid_owners(self) -> tuple[tuple[int, str], ...]:
        return tuple(
            (rule.line, token)
            for rule in self.rules
            for token in rule.invalid_owners
        )


def parse_rules(content: str) -> tuple[CodeownersRule, ...]:
    """Parse ``CODEOWNERS`` text into rules in file order."""
    return parse_codeowners(content)


def match_pattern(pattern: str, path: str) -> bool:
    """Return ``True`` when ``pattern`` matches repository-relative ``path``."""
    return _match(pattern, path)


def owner_file_counts(content: str, tracked_paths: Iterable[str]) -> dict[str, int]:
    """Return ``{owner: file_count}`` over tracked paths, sorted by owner."""
    rules = parse_rules(content)
    counts: dict[str, int] = {}
    for path in sorted(set(tracked_paths)):
        for owner in resolve_owners(rules, path):
            counts[owner] = counts.get(owner, 0) + 1
    return dict(sorted(counts.items()))


def coverage_percent(owned: int, total: int) -> float:
    """Return ``owned / total`` as a percentage rounded to two decimals."""
    if total <= 0:
        return 100.0
    return round(100.0 * owned / total, 2)


def audit_repository(content: str, tracked_paths: Iterable[str]) -> CodeownersReport:
    """Audit ``CODEOWNERS`` text against tracked repository paths."""
    paths = list(tracked_paths)
    audit = audit_codeowners(content, paths)
    return CodeownersReport(
        rules=audit.rules,
        issues=audit.issues,
        owned=audit.owned,
        unowned=audit.unowned,
        owner_counts=owner_file_counts(content, paths),
        coverage=coverage_percent(len(audit.owned), audit.total),
    )
