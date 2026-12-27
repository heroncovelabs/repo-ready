"""Audit how completely a ``CODEOWNERS`` file covers a repository's files.

Parsing and pattern matching come from :mod:`repo_ready.codeowners`: comments
and blank lines are ignored, a pattern containing a non-trailing ``/`` is
anchored at the repository root while one without matches at any depth, a
directory pattern owns everything beneath it, and ``*``/``?``/``**`` follow
gitignore rules.  For every file the *last* matching rule wins.

:func:`audit_coverage` builds on that to report each file's effective owners,
the unowned files, dead rules that never win for any file, owner handles that
are not a valid user, team, or email, per-owner file counts, and the coverage
percentage.  All collections are sorted so the report is deterministic.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass

from .codeowners import CodeownersRule, parse_codeowners
from .models import repo_path


@dataclass(frozen=True)
class InvalidOwner:
    """An owner token on ``line`` that is not ``@user``, ``@org/team``, or an email."""

    line: int
    owner: str


@dataclass(frozen=True)
class DeadRule:
    """A rule that is the effective rule for no file.

    ``reason`` is ``"unmatched"`` when the pattern matches no file, or
    ``"shadowed"`` when every matching file is claimed by a later rule;
    ``shadowed_by`` then lists the overriding lines in ascending order.
    """

    rule: CodeownersRule
    reason: str
    shadowed_by: tuple[int, ...] = ()


@dataclass(frozen=True)
class CoverageReport:
    """Result of :func:`audit_coverage`.

    ``owners`` maps every de-duplicated file, in sorted order, to its effective
    owners (``()`` when unowned).  ``owner_counts`` holds ``(owner, files)``
    pairs ordered by descending count, then owner.
    """

    owners: tuple[tuple[str, tuple[str, ...]], ...]
    unowned: tuple[str, ...]
    dead_rules: tuple[DeadRule, ...]
    invalid_owners: tuple[InvalidOwner, ...]
    owner_counts: tuple[tuple[str, int], ...]

    @property
    def coverage_percent(self) -> float:
        """Return the share of owned files as a percentage rounded to 2 places.

        A repository with no files is fully covered.
        """
        if not self.owners:
            return 100.0
        owned = len(self.owners) - len(self.unowned)
        return round(100 * owned / len(self.owners), 2)


def effective_rule(rules: Iterable[CodeownersRule], path: str) -> CodeownersRule | None:
    """Return the last rule matching ``path``, skipping rules with invalid owners.

    GitHub ignores a line that has any invalid owner, so such rules never win.
    """
    path = repo_path(path)
    for rule in reversed(tuple(rules)):
        if not rule.invalid_owners and rule.matches(path):
            return rule
    return None


def audit_coverage(content: str, files: Iterable[str]) -> CoverageReport:
    """Audit ``CODEOWNERS`` text against the repository ``files``."""
    rules = parse_codeowners(content)
    paths = sorted(set(map(repo_path, files)))
    winners = {path: rule for path in paths if (rule := effective_rule(rules, path))}

    owners = tuple((path, winners[path].owners if path in winners else ()) for path in paths)
    unowned = tuple(path for path, path_owners in owners if not path_owners)
    counts = Counter(owner for _, path_owners in owners for owner in path_owners)

    invalid = tuple(
        InvalidOwner(rule.line, owner) for rule in rules for owner in rule.invalid_owners
    )
    return CoverageReport(
        owners=owners,
        unowned=unowned,
        dead_rules=_dead_rules(rules, paths, winners),
        invalid_owners=invalid,
        owner_counts=tuple(sorted(counts.items(), key=lambda item: (-item[1], item[0]))),
    )


def _dead_rules(
    rules: tuple[CodeownersRule, ...], paths: list[str], winners: dict[str, CodeownersRule]
) -> tuple[DeadRule, ...]:
    dead = []
    for rule in rules:
        if rule.invalid_owners:
            continue
        matched = [path for path in paths if rule.matches(path)]
        if not matched:
            dead.append(DeadRule(rule, "unmatched"))
        elif all(winners[path] is not rule for path in matched):
            overriding = sorted({winners[path].line for path in matched})
            dead.append(DeadRule(rule, "shadowed", tuple(overriding)))
    return tuple(dead)
