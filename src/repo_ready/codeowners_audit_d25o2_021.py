"""GitHub ``CODEOWNERS`` parser, path matcher and unowned-file coverage auditor.

Public API:

- :func:`parse_codeowners` turns ``CODEOWNERS`` text into :class:`Rule` objects
  in file order.
- :func:`resolve_owners` returns the effective owners of one repository path
  using *last match wins*.
- :func:`audit_codeowners` resolves owners for a list of repository files and
  reports unowned files, dead rules and invalid owner handles, plus
  deterministic per-owner file counts and the coverage percentage.

Syntax (GitHub's gitignore-style subset):

- blank lines and lines whose first token starts with ``#`` are comments;
- a ``#`` token after the pattern starts an inline comment: the rest of the
  line is neither an owner nor an invalid owner;
- a pattern without a ``/`` (other than a trailing one) matches at any depth,
  otherwise it is anchored to the repository root (``/docs`` or ``docs/api``);
- a trailing ``/`` matches directories only, and a directory match covers all
  files beneath it;
- a final ``*`` segment (``docs/*``) matches direct children only;
- ``*`` and ``?`` never cross ``/``; ``**/`` matches zero or more directories
  and a trailing ``/**`` matches everything beneath a directory.

A rule whose owner list contains an invalid handle is ignored for resolution
(it neither grants ownership nor overrides earlier rules) and is reported as an
``invalid-owner`` issue.  A valid rule with no owners makes matching paths
unowned.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from functools import lru_cache

MAX_USERNAME_LENGTH = 39

_USER_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9])*$")
_TEAM_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9])*/[A-Za-z0-9][A-Za-z0-9_.-]*$")
_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+$")


def is_valid_owner(token: str) -> bool:
    """Return ``True`` for a ``@user``, ``@org/team`` or email owner handle."""
    if _USER_RE.match(token):
        return len(token) - 1 <= MAX_USERNAME_LENGTH
    if _TEAM_RE.match(token):
        return token.index("/") - 1 <= MAX_USERNAME_LENGTH
    return bool(_EMAIL_RE.match(token))


def normalize_path(path: str) -> str:
    """Return a canonical repository-relative path.

    Leading ``./`` is removed.  Absolute paths and empty, ``.`` or ``..``
    segments raise :class:`ValueError`.
    """
    while path.startswith("./"):
        path = path[2:]
    parts = path.split("/")
    if not path or path.startswith("/") or any(part in ("", ".", "..") for part in parts):
        raise ValueError(f"not a repository-relative path: {path!r}")
    return path


@dataclass(frozen=True)
class Rule:
    """One CODEOWNERS line. ``line`` is the 1-based line number."""

    line: int
    pattern: str
    owners: tuple[str, ...]

    @property
    def invalid_owners(self) -> tuple[str, ...]:
        return tuple(owner for owner in self.owners if not is_valid_owner(owner))

    @property
    def usable(self) -> bool:
        """``True`` when the rule takes part in resolution (no invalid owners)."""
        return not self.invalid_owners

    def matches(self, path: str) -> bool:
        return pattern_matches(self.pattern, path)


@dataclass(frozen=True)
class Issue:
    """A finding. ``kind`` is ``invalid-owner``, ``shadowed`` or ``unmatched``."""

    line: int
    kind: str
    message: str


@dataclass(frozen=True)
class CoverageReport:
    """Result of :func:`audit_codeowners`.

    ``assignments`` maps every audited path (sorted) to its effective owners
    (empty tuple when unowned).  ``owner_counts`` lists ``(owner, files)`` sorted
    by owner.  ``coverage_percent`` is the owned share rounded to two decimals
    (``100.0`` when there are no files).
    """

    rules: tuple[Rule, ...]
    issues: tuple[Issue, ...]
    assignments: tuple[tuple[str, tuple[str, ...]], ...]
    owned: tuple[str, ...]
    unowned: tuple[str, ...]
    owner_counts: tuple[tuple[str, int], ...]
    coverage_percent: float

    @property
    def total(self) -> int:
        return len(self.assignments)

    @property
    def dead_rules(self) -> tuple[int, ...]:
        """Line numbers of rules that can never own an audited file."""
        return tuple(sorted({i.line for i in self.issues if i.kind in ("shadowed", "unmatched")}))

    @property
    def ok(self) -> bool:
        return not self.issues and not self.unowned


def parse_codeowners(content: str) -> tuple[Rule, ...]:
    """Parse ``CODEOWNERS`` text into rules in file order."""
    rules = []
    for number, raw in enumerate(content.splitlines(), start=1):
        tokens = raw.split()
        if not tokens or tokens[0].startswith("#"):
            continue
        pattern, *rest = tokens
        owners = []
        for token in rest:
            if token.startswith("#"):
                break  # inline comment: the remainder is not an owner
            owners.append(token)
        rules.append(Rule(number, pattern, tuple(owners)))
    return tuple(rules)


def resolve_owners(rules: Iterable[Rule], path: str) -> tuple[str, ...]:
    """Return the owners of ``path`` from the last usable matching rule."""
    rule = _winning_rule(tuple(rules), normalize_path(path))
    return rule.owners if rule else ()


def audit_codeowners(content: str, tracked_paths: Iterable[str]) -> CoverageReport:
    """Audit ``CODEOWNERS`` text against repository files."""
    rules = parse_codeowners(content)
    paths = sorted({normalize_path(p) for p in tracked_paths})

    winners = {path: _winning_rule(rules, path) for path in paths}
    issues: list[Issue] = []

    for rule in rules:
        if not rule.usable:
            issues.append(
                Issue(
                    rule.line,
                    "invalid-owner",
                    f"{rule.pattern}: invalid owner(s) {', '.join(rule.invalid_owners)}",
                )
            )
            continue
        matched = [path for path in paths if rule.matches(path)]
        if not matched:
            issues.append(
                Issue(rule.line, "unmatched", f"{rule.pattern}: matches no audited file")
            )
        elif all(winners[path] is not rule for path in matched):
            overriding = sorted({winners[path].line for path in matched if winners[path]})
            lines = ", ".join(map(str, overriding))
            issues.append(
                Issue(
                    rule.line,
                    "shadowed",
                    f"{rule.pattern}: every matching file is overridden by line(s) {lines}",
                )
            )

    assignments = []
    owned, unowned = [], []
    counts: Counter[str] = Counter()
    for path in paths:
        rule = winners[path]
        owners = rule.owners if rule else ()
        assignments.append((path, owners))
        if owners:
            owned.append(path)
            counts.update(owners)
        else:
            unowned.append(path)

    total = len(paths)
    coverage = round(100.0 * len(owned) / total, 2) if total else 100.0
    return CoverageReport(
        rules=rules,
        issues=tuple(sorted(issues, key=lambda i: (i.line, i.kind))),
        assignments=tuple(assignments),
        owned=tuple(owned),
        unowned=tuple(unowned),
        owner_counts=tuple(sorted(counts.items())),
        coverage_percent=coverage,
    )


def pattern_matches(pattern: str, path: str) -> bool:
    """Return ``True`` when CODEOWNERS ``pattern`` covers repository ``path``."""
    matcher = _compile_pattern(pattern)
    if matcher is None:
        return False
    regex, dir_only, final_star = matcher
    parts = path.split("/")
    ancestors = ["/".join(parts[:i]) for i in range(1, len(parts))]
    if dir_only:
        return any(regex.fullmatch(d) for d in ancestors)
    if regex.fullmatch(path):
        return True
    return not final_star and any(regex.fullmatch(d) for d in ancestors)


def _winning_rule(rules: tuple[Rule, ...], path: str) -> Rule | None:
    for rule in reversed(rules):
        if rule.usable and rule.matches(path):
            return rule
    return None


@lru_cache(maxsize=None)
def _compile_pattern(pattern: str) -> tuple[re.Pattern[str], bool, bool] | None:
    body = pattern[1:] if pattern.startswith("\\#") else pattern
    dir_only = body.endswith("/")
    body = body.rstrip("/")
    anchored = "/" in body
    body = body.lstrip("/")
    if not body:
        return None
    final_star = body.rsplit("/", 1)[-1] == "*"

    prefix = "" if anchored else "(?:.*/)?"
    if body.endswith("/**"):
        regex_body = _translate(body[:-3]) + "/.+"
    else:
        regex_body = _translate(body)
    return re.compile(prefix + regex_body), dir_only, final_star


def _translate(body: str) -> str:
    out = []
    i = 0
    while i < len(body):
        if body.startswith("**/", i) and (i == 0 or body[i - 1] == "/"):
            out.append("(?:.*/)?")
            i += 3
        elif body[i] == "*":
            out.append("[^/]*")
            i += 1
        elif body[i] == "?":
            out.append("[^/]")
            i += 1
        else:
            out.append(re.escape(body[i]))
            i += 1
    return "".join(out)
