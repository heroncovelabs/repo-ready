"""GitHub ``CODEOWNERS`` parser, path matcher, and unowned-file coverage auditor.

* :func:`parse_codeowners` turns ``CODEOWNERS`` text into ordered
  :class:`Rule` objects.  Blank lines and comments are skipped.  A ``#`` that
  starts a token after the pattern begins an inline comment that runs to the
  end of the line; the words after it are neither owners nor errors.  A
  pattern may not start with an unescaped ``#`` (that line is a comment);
  ``\\#`` escapes a literal leading ``#``.
* :func:`match_rule` implements GitHub's gitignore-style matching: a pattern
  without an inner ``/`` matches at any depth, otherwise it is anchored at the
  repository root; a trailing ``/`` makes it match directories only (and so
  everything beneath them); a final ``docs/*`` segment matches direct children
  only; ``*`` and ``?`` never cross ``/``; ``**/`` spans any number of
  directories.
* :func:`resolve_owners` applies *last match wins*.  Rules with invalid owner
  handles are skipped when resolving, as GitHub ignores them.
* :func:`audit_codeowners` reports invalid owner handles, dead rules (valid
  rules that win for no tracked file, either because they match nothing or
  because later rules override every match), unowned files, deterministic
  per-owner file counts and the coverage percentage.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field

__all__ = [
    "CodeownersAudit",
    "Issue",
    "Rule",
    "audit_codeowners",
    "is_valid_owner",
    "match_rule",
    "normalize_path",
    "parse_codeowners",
    "resolve_owners",
    "winning_rule",
]

_MAX_USERNAME_LENGTH = 39
_USER_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9])*$")
_TEAM_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9])*/[A-Za-z0-9][A-Za-z0-9_.-]*$")
_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+$")


@dataclass(frozen=True)
class Rule:
    """One ``pattern owner...`` line; ``line`` is its 1-based line number."""

    line: int
    pattern: str
    owners: tuple[str, ...]

    @property
    def invalid_owners(self) -> tuple[str, ...]:
        return tuple(owner for owner in self.owners if not is_valid_owner(owner))

    @property
    def is_valid(self) -> bool:
        return not self.invalid_owners


@dataclass(frozen=True)
class Issue:
    """A problem found by :func:`audit_codeowners`.

    ``kind`` is ``"invalid-owner"`` or ``"dead"``.
    """

    line: int
    kind: str
    message: str


@dataclass(frozen=True)
class CodeownersAudit:
    """Result of :func:`audit_codeowners`.

    ``owners_by_path`` maps every tracked path (sorted) to its effective owners
    (empty tuple when unowned).  ``unowned`` lists the unowned paths.
    ``owner_counts`` maps each owner to the number of files it owns, sorted by
    owner name.  ``coverage_percent`` is the owned share of tracked files,
    rounded to two decimals; it is ``100.0`` when there are no files.
    """

    rules: tuple[Rule, ...]
    issues: tuple[Issue, ...]
    owners_by_path: dict[str, tuple[str, ...]] = field(default_factory=dict)
    unowned: tuple[str, ...] = ()
    owner_counts: dict[str, int] = field(default_factory=dict)
    coverage_percent: float = 100.0

    @property
    def total_files(self) -> int:
        return len(self.owners_by_path)

    @property
    def ok(self) -> bool:
        return not self.issues and not self.unowned


def is_valid_owner(token: str) -> bool:
    """Return ``True`` for ``@user``, ``@org/team`` or an email address."""
    if _USER_RE.match(token):
        return len(token) - 1 <= _MAX_USERNAME_LENGTH
    if _TEAM_RE.match(token):
        return token.index("/") - 1 <= _MAX_USERNAME_LENGTH
    return bool(_EMAIL_RE.match(token))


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
            if token.startswith("#"):  # inline comment: the rest of the line
                break
            owners.append(token)
        rules.append(Rule(number, pattern, tuple(owners)))
    return tuple(rules)


def normalize_path(path: str) -> str:
    """Return ``path`` as a repository-relative POSIX path without ``./``."""
    parts = [p for p in path.replace("\\", "/").split("/") if p not in ("", ".")]
    if not parts:
        raise ValueError(f"empty repository path: {path!r}")
    if ".." in parts:
        raise ValueError(f"path must stay inside the repository: {path!r}")
    return "/".join(parts)


def match_rule(rule: Rule | str, path: str) -> bool:
    """Return ``True`` when the rule's pattern matches repository file ``path``."""
    pattern = rule.pattern if isinstance(rule, Rule) else rule
    path = normalize_path(path)

    body = pattern[1:] if pattern.startswith("\\#") else pattern
    dir_only = body.endswith("/")
    body = body.strip("/") if dir_only else body.lstrip("/")
    if not body:
        return False
    anchored = pattern.startswith("/") or "/" in body
    regex = _compile(body, anchored)

    parts = path.split("/")
    # Every ancestor directory is a candidate: a directory pattern owns its
    # contents.  A final "*" segment only matches direct children.
    candidates = ["/".join(parts[:end]) for end in range(1, len(parts))]
    if not dir_only:
        if body == "*" or body.endswith("/*"):
            candidates = []
        candidates.append(path)
    return any(regex.fullmatch(candidate) for candidate in candidates)


def winning_rule(rules: Iterable[Rule], path: str) -> Rule | None:
    """Return the last valid rule matching ``path`` (last match wins)."""
    path = normalize_path(path)
    winner = None
    for rule in rules:
        if rule.is_valid and match_rule(rule, path):
            winner = rule
    return winner


def resolve_owners(rules: Iterable[Rule], path: str) -> tuple[str, ...]:
    """Return the effective owners of ``path``; ``()`` when unowned."""
    rule = winning_rule(rules, path)
    return rule.owners if rule else ()


def audit_codeowners(content: str, tracked_paths: Iterable[str]) -> CodeownersAudit:
    """Audit ``CODEOWNERS`` text against the repository's tracked files."""
    rules = parse_codeowners(content)
    paths = sorted({normalize_path(p) for p in tracked_paths})

    issues = [
        Issue(
            rule.line,
            "invalid-owner",
            f"{rule.pattern}: invalid owner(s) {', '.join(rule.invalid_owners)}",
        )
        for rule in rules
        if not rule.is_valid
    ]

    winners = {path: winning_rule(rules, path) for path in paths}
    owners_by_path = {path: (w.owners if w else ()) for path, w in winners.items()}
    unowned = tuple(path for path in paths if not owners_by_path[path])

    counts: dict[str, int] = {}
    for path in paths:
        for owner in sorted(set(owners_by_path[path])):
            counts[owner] = counts.get(owner, 0) + 1
    owner_counts = {owner: counts[owner] for owner in sorted(counts)}

    for rule in rules:
        if not rule.is_valid:
            continue
        if any(w is rule for w in winners.values()):
            continue
        matched = [p for p in paths if match_rule(rule, p)]
        if matched:
            lines = sorted({winners[p].line for p in matched})
            reason = f"every matching file is overridden by line(s) {', '.join(map(str, lines))}"
        else:
            reason = "matches no tracked file"
        issues.append(Issue(rule.line, "dead", f"{rule.pattern}: {reason}"))

    issues.sort(key=lambda issue: (issue.line, issue.kind, issue.message))

    total = len(paths)
    coverage = 100.0 if not total else round(100.0 * (total - len(unowned)) / total, 2)
    return CodeownersAudit(
        rules=rules,
        issues=tuple(issues),
        owners_by_path=owners_by_path,
        unowned=unowned,
        owner_counts=owner_counts,
        coverage_percent=coverage,
    )


def _compile(body: str, anchored: bool) -> re.Pattern[str]:
    out = [] if anchored else ["(?:.*/)?"]
    i = 0
    while i < len(body):
        if body.startswith("**/", i) and (i == 0 or body[i - 1] == "/"):
            out.append("(?:.*/)?")
            i += 3
        elif body.startswith("**", i) and i + 2 == len(body) and body[i - 1 : i] == "/":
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
    return re.compile("".join(out))
