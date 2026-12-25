"""Audit ownership coverage of a repository against a GitHub ``CODEOWNERS`` file.

``parse_codeowners`` reads rules in file order, ``rule_matches`` applies one
pattern to a repository-relative path, ``resolve_owners`` applies GitHub's
*last match wins* precedence, and ``audit_codeowners`` reports unowned files,
dead rules, invalid owner handles, per-owner file counts, and coverage.

Pattern semantics (the gitignore subset GitHub supports):

- a pattern containing ``/`` anywhere but at its end is anchored at the
  repository root; otherwise it matches at any depth;
- a trailing ``/`` matches only directories, i.e. every file beneath them;
- a pattern naming a directory owns everything beneath it, except that a final
  ``/*`` segment (``docs/*``) only matches direct children;
- ``*`` and ``?`` never cross ``/``; ``**`` spans any number of directories.

As on GitHub, a rule with any invalid owner handle is ignored when resolving,
and a rule without owners leaves matching files unowned.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass

from .models import repo_path

_USER_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9]){0,38}$")
_TEAM_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9]){0,38}/[A-Za-z0-9][A-Za-z0-9_.-]*$")
_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+$")


@dataclass(frozen=True)
class CodeownersRule:
    """One ``pattern owner...`` line; ``line`` is its 1-based line number."""

    line: int
    pattern: str
    owners: tuple[str, ...]

    @property
    def invalid_owners(self) -> tuple[str, ...]:
        """Return owner tokens that are not ``@user``, ``@org/team``, or an email."""
        return tuple(owner for owner in self.owners if not is_valid_owner(owner))


@dataclass(frozen=True)
class DeadRule:
    """A valid rule that is the effective rule for no file.

    ``shadowed_by`` lists the lines of the later rules that override it for
    every file it matches; it is empty when the rule matches no file at all.
    """

    rule: CodeownersRule
    shadowed_by: tuple[int, ...]


@dataclass(frozen=True)
class InvalidOwner:
    line: int
    owner: str


@dataclass(frozen=True)
class CodeownersReport:
    """Result of :func:`audit_codeowners`.

    ``owners`` maps every de-duplicated file (sorted) to its effective owners;
    ``owner_file_counts`` is keyed by owner in sorted order; ``coverage_percent``
    is the owned share rounded to two decimals, ``100.0`` for no files.
    """

    owners: dict[str, tuple[str, ...]]
    unowned: tuple[str, ...]
    dead_rules: tuple[DeadRule, ...]
    invalid_owners: tuple[InvalidOwner, ...]
    owner_file_counts: dict[str, int]
    coverage_percent: float


def is_valid_owner(token: str) -> bool:
    """Return ``True`` for ``@user``, ``@org/team``, or an email address."""
    return bool(_USER_RE.match(token) or _TEAM_RE.match(token) or _EMAIL_RE.match(token))


def parse_codeowners(content: str) -> tuple[CodeownersRule, ...]:
    """Parse ``CODEOWNERS`` text into rules in file order.

    Blank lines and ``#`` comments (whole-line or trailing) are skipped, and a
    leading ``\\#`` escapes a pattern that starts with ``#``.
    """
    rules = []
    for number, raw in enumerate(content.splitlines(), start=1):
        tokens = raw.split()
        if not tokens or tokens[0].startswith("#"):
            continue
        pattern, *rest = tokens
        if pattern.startswith("\\#"):
            pattern = pattern[1:]
        owners = []
        for token in rest:
            if token.startswith("#"):
                break
            owners.append(token)
        rules.append(CodeownersRule(number, pattern, tuple(owners)))
    return tuple(rules)


def rule_matches(pattern: str, path: str) -> bool:
    """Return ``True`` when ``pattern`` matches repository-relative ``path``."""
    return _compile(pattern).fullmatch(repo_path(path)) is not None


def resolve_owners(rules: Iterable[CodeownersRule], path: str) -> tuple[str, ...]:
    """Return the owners of ``path`` from the last matching valid rule, or ``()``."""
    rule = _effective_rule(tuple(rules), repo_path(path))
    return rule.owners if rule else ()


def audit_codeowners(content: str, files: Iterable[str]) -> CodeownersReport:
    """Resolve every file's owners and report coverage gaps and rule problems."""
    rules = parse_codeowners(content)
    paths = sorted(set(map(repo_path, files)))

    owners: dict[str, tuple[str, ...]] = {}
    winners: dict[str, CodeownersRule] = {}
    for path in paths:
        rule = _effective_rule(rules, path)
        if rule:
            winners[path] = rule
        owners[path] = rule.owners if rule else ()

    dead_rules = []
    for rule in rules:
        if rule.invalid_owners:
            continue
        # Any path a valid rule matches has a winner, at worst the rule itself.
        matched = [path for path in paths if rule_matches(rule.pattern, path)]
        if all(winners[path] is not rule for path in matched):
            shadowed_by = sorted({winners[path].line for path in matched})
            dead_rules.append(DeadRule(rule, tuple(shadowed_by)))

    invalid = tuple(
        InvalidOwner(rule.line, owner) for rule in rules for owner in rule.invalid_owners
    )
    unowned = tuple(path for path in paths if not owners[path])
    counts = Counter(owner for path in paths for owner in owners[path])
    coverage = 100.0 if not paths else round(100 * (len(paths) - len(unowned)) / len(paths), 2)

    return CodeownersReport(
        owners=owners,
        unowned=unowned,
        dead_rules=tuple(dead_rules),
        invalid_owners=invalid,
        owner_file_counts=dict(sorted(counts.items())),
        coverage_percent=coverage,
    )


def _effective_rule(rules: tuple[CodeownersRule, ...], path: str) -> CodeownersRule | None:
    for rule in reversed(rules):
        if not rule.invalid_owners and rule_matches(rule.pattern, path):
            return rule
    return None


def _compile(pattern: str) -> re.Pattern[str]:
    dir_only = pattern.endswith("/")
    body = pattern.strip("/")
    if not body:
        return re.compile(".+")
    anchored = "/" in pattern.rstrip("/")
    out = [] if anchored else ["(?:.*/)?"]
    i = 0
    while i < len(body):
        if body.startswith("**/", i):
            out.append("(?:.*/)?")
            i += 3
        elif body.startswith("**", i):
            out.append(".*")
            i += 2
        elif body[i] == "*":
            out.append("[^/]*")
            i += 1
        elif body[i] == "?":
            out.append("[^/]")
            i += 1
        else:
            out.append(re.escape(body[i]))
            i += 1
    if dir_only:
        out.append("/.+")
    elif not body.endswith("/*"):
        out.append("(?:/.+)?")
    return re.compile("".join(out))
