"""GitHub CODEOWNERS parser, path matcher, and unowned-file coverage auditor.

- :func:`parse_codeowners` turns ``CODEOWNERS`` text into ordered
  :class:`Rule` objects. Blank lines and whole-line comments are skipped.
  A ``#`` that starts a token after the pattern ends the line as an inline
  comment (``*.js @js-owner #note``): whatever follows it is neither an owner
  nor an invalid owner. ``\\#`` escapes a pattern that begins with ``#``.
- :func:`effective_owners` applies GitHub's *last match wins* rule to each
  repository-relative path. Rules with an invalid owner handle are skipped
  entirely, as GitHub does for owners it cannot resolve.
- :func:`audit_coverage` reports unowned paths, dead rules (valid rules that
  never win for any tracked path, either because later rules shadow them or
  because they match nothing), invalid owner handles, per-owner file counts,
  and the coverage percentage.

Pattern semantics (gitignore-style subset used by GitHub):

- a pattern without a ``/`` (other than a trailing one) matches at any depth;
  otherwise it is anchored at the repository root;
- a trailing ``/`` matches directories only, so everything beneath them;
- a pattern naming a directory also owns everything beneath it, except that a
  final ``*`` segment (``docs/*``) only matches direct children;
- ``*`` and ``?`` never cross ``/``; ``**/`` spans any number of directories.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import PurePosixPath, PureWindowsPath

MAX_USERNAME_LENGTH = 39
_USER_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9])*$")
_TEAM_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9])*/[A-Za-z0-9][A-Za-z0-9_.-]*$")
_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+$")


@dataclass(frozen=True)
class Rule:
    """One CODEOWNERS pattern line. ``line`` is the 1-based line number."""

    line: int
    pattern: str
    owners: tuple[str, ...]

    @property
    def invalid_owners(self) -> tuple[str, ...]:
        return tuple(owner for owner in self.owners if not is_valid_owner(owner))

    @property
    def is_valid(self) -> bool:
        """A rule is usable when none of its owner handles are invalid."""
        return not self.invalid_owners

    def matches(self, path: str) -> bool:
        return pattern_matches(self.pattern, path)


@dataclass(frozen=True)
class Issue:
    """A problem found by :func:`audit_coverage`.

    ``kind`` is ``"invalid-owner"`` or ``"dead-rule"``. ``shadowed_by`` lists
    the line numbers of the later rules that take every path this rule
    matches; it is empty for a dead rule that matches no tracked path.
    """

    line: int
    kind: str
    message: str
    shadowed_by: tuple[int, ...] = ()


@dataclass(frozen=True)
class CoverageReport:
    """Result of :func:`audit_coverage`.

    ``owned`` and ``unowned`` partition the de-duplicated, sorted tracked
    paths. ``owner_counts`` maps each owner to the number of owned paths it
    wins (a path with several owners counts once for each), sorted by owner.
    ``coverage_percent`` is the owned share rounded to two decimals, and
    ``100.0`` when there are no tracked paths.
    """

    rules: tuple[Rule, ...]
    issues: tuple[Issue, ...]
    owned: tuple[str, ...]
    unowned: tuple[str, ...]
    owner_counts: Mapping[str, int] = field(default_factory=dict)

    @property
    def total(self) -> int:
        return len(self.owned) + len(self.unowned)

    @property
    def coverage_percent(self) -> float:
        if not self.total:
            return 100.0
        return round(100.0 * len(self.owned) / self.total, 2)

    @property
    def ok(self) -> bool:
        return not self.issues and not self.unowned


def is_valid_owner(token: str) -> bool:
    """Return ``True`` for ``@user``, ``@org/team``, or an email address."""
    if _USER_RE.match(token):
        return len(token) - 1 <= MAX_USERNAME_LENGTH
    if _TEAM_RE.match(token):
        return token.index("/") - 1 <= MAX_USERNAME_LENGTH
    return bool(_EMAIL_RE.match(token))


def parse_codeowners(content: str) -> tuple[Rule, ...]:
    """Parse CODEOWNERS text into rules in file order.

    Owner tokens are kept verbatim so that invalid ones can be reported.
    """
    rules = []
    for number, raw in enumerate(content.splitlines(), start=1):
        tokens = raw.split()
        if not tokens or tokens[0].startswith("#"):
            continue
        pattern, *rest = tokens
        owners = []
        for token in rest:
            if token.startswith("#"):
                break  # inline comment: nothing after it is an owner
            owners.append(token)
        rules.append(Rule(number, pattern, tuple(owners)))
    return tuple(rules)


def normalize_path(path: str) -> str:
    """Return a repository-relative POSIX path, rejecting escapes."""
    posix = PurePosixPath(path.replace("\\", "/"))
    if posix.is_absolute() or PureWindowsPath(path).is_absolute():
        raise ValueError(f"path must be repository-relative: {path!r}")
    if ".." in posix.parts:
        raise ValueError(f"path must stay inside the repository: {path!r}")
    normalized = posix.as_posix()
    if normalized in ("", "."):
        raise ValueError(f"path must name a file: {path!r}")
    return normalized


def pattern_matches(pattern: str, path: str) -> bool:
    """Return ``True`` when CODEOWNERS ``pattern`` covers repository ``path``."""
    body = pattern[1:] if pattern.startswith("\\#") else pattern
    dir_only = body.endswith("/")
    body = body.strip("/") if dir_only else body.lstrip("/")
    if not body:
        return False
    anchored = pattern.startswith("/") or "/" in body
    regex = _compile(body, anchored)

    parts = path.split("/")
    # Directories containing the path. A final ``*`` segment only matches
    # direct children, so it never matches through an ancestor directory.
    ancestors = ["/".join(parts[:end]) for end in range(1, len(parts))]
    if body.split("/")[-1] == "*":
        ancestors = []
    if dir_only:
        candidates = ancestors
    else:
        candidates = [*ancestors, path]
    return any(regex.fullmatch(candidate) for candidate in candidates)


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


def _winning_rule_index(rules: tuple[Rule, ...], path: str) -> int | None:
    for index in range(len(rules) - 1, -1, -1):
        rule = rules[index]
        if rule.is_valid and rule.matches(path):
            return index
    return None


def effective_owners(rules: Iterable[Rule], path: str) -> tuple[str, ...]:
    """Return the owners of ``path`` from the last matching valid rule.

    Returns ``()`` when no valid rule matches or the winning rule has no
    owners (the path is then unowned).
    """
    ordered = tuple(rules)
    index = _winning_rule_index(ordered, normalize_path(path))
    return ordered[index].owners if index is not None else ()


def audit_coverage(content: str, tracked_paths: Iterable[str]) -> CoverageReport:
    """Audit CODEOWNERS ``content`` against the repository's tracked files."""
    rules = parse_codeowners(content)
    paths = sorted({normalize_path(p) for p in tracked_paths})

    winners = {path: _winning_rule_index(rules, path) for path in paths}
    owned = tuple(p for p in paths if winners[p] is not None and rules[winners[p]].owners)
    unowned = tuple(p for p in paths if not (winners[p] is not None and rules[winners[p]].owners))

    owner_counts: Counter[str] = Counter()
    for path in owned:
        owner_counts.update(rules[winners[path]].owners)

    issues = []
    for index, rule in enumerate(rules):
        if not rule.is_valid:
            issues.append(
                Issue(
                    rule.line,
                    "invalid-owner",
                    f"{rule.pattern}: invalid owner(s) {', '.join(rule.invalid_owners)}",
                )
            )
            continue
        matched = [p for p in paths if rule.matches(p)]
        if any(winners[p] == index for p in matched):
            continue  # the rule wins for at least one path, so it is live
        if matched:
            shadowers = tuple(sorted({rules[winners[p]].line for p in matched}))
            lines = ", ".join(map(str, shadowers))
            message = f"{rule.pattern}: every matching path is overridden by line(s) {lines}"
        else:
            shadowers = ()
            message = f"{rule.pattern}: matches no tracked path"
        issues.append(Issue(rule.line, "dead-rule", message, shadowers))

    issues.sort(key=lambda issue: (issue.line, issue.kind))
    return CoverageReport(
        rules=rules,
        issues=tuple(issues),
        owned=owned,
        unowned=unowned,
        owner_counts=dict(sorted(owner_counts.items())),
    )
