"""GitHub ``CODEOWNERS`` parser, path matcher and unowned-file coverage auditor.

- :func:`parse_codeowners` turns ``CODEOWNERS`` text into ordered rules.
  Blank lines and comment lines are skipped.  A ``#`` token ends the line, so
  ``*.js @js-owner #note`` has owner ``@js-owner`` and the trailing words are
  neither owners nor errors.  ``\\#`` escapes a pattern starting with ``#``.
- :func:`resolve_owners` applies last-match-wins precedence to one path.
- :func:`audit_codeowners` resolves a list of tracked files and reports
  unowned files, invalid owner handles and dead rules, plus deterministic
  per-owner file counts and coverage.

Pattern semantics follow GitHub's gitignore-style subset:

- a pattern with no ``/`` other than a trailing one matches at any depth;
  otherwise it is anchored at the repository root (leading ``/`` is optional);
- a pattern naming a directory also owns everything beneath it;
- a trailing ``/`` makes the pattern match directories only, so it owns the
  contents of matching directories but not a file of the same name;
- ``*`` and ``?`` never cross ``/``; ``**`` spans any number of directories;
- a final ``*`` segment (``docs/*``) only matches direct children, not the
  contents of subdirectories.

A rule with an invalid owner is ignored when resolving, as on GitHub.  A rule
with no owners (``docs/``) explicitly leaves matching paths unowned.
"""

from __future__ import annotations

import functools
import re
from collections.abc import Iterable
from dataclasses import dataclass
from fractions import Fraction

_MAX_NAME_LENGTH = 39
_USER_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9])*$")
_TEAM_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9])*/[A-Za-z0-9][A-Za-z0-9_.-]*$")
_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+$")


@dataclass(frozen=True)
class CodeownersRule:
    """One ``pattern owner...`` line; ``line`` is its 1-based line number."""

    line: int
    pattern: str
    owners: tuple[str, ...]

    @property
    def invalid_owners(self) -> tuple[str, ...]:
        """Owner tokens that are neither ``@user``, ``@org/team`` nor an email."""
        return tuple(owner for owner in self.owners if not is_valid_owner(owner))

    @property
    def is_valid(self) -> bool:
        return not self.invalid_owners

    def matches(self, path: str) -> bool:
        """Return ``True`` when this rule's pattern covers repository ``path``."""
        return _compile(self.pattern).matches(normalize_path(path))


@dataclass(frozen=True)
class CodeownersIssue:
    """A problem found by :func:`audit_codeowners`.

    ``kind`` is ``"invalid-owner"``, ``"shadowed"`` (matches tracked files but
    every one is overridden by a later rule) or ``"unmatched"`` (matches no
    tracked file).
    """

    line: int
    kind: str
    message: str


@dataclass(frozen=True)
class CodeownersAudit:
    """Result of :func:`audit_codeowners`.

    ``owned`` and ``unowned`` partition the de-duplicated, sorted tracked
    paths.  ``assignments`` maps each path to its effective owners.
    ``owner_file_counts`` is sorted by owner; a file with several owners counts
    once for each.  ``coverage`` is ``owned / total`` as an exact fraction and
    ``coverage_percent`` is the same rounded to two decimals; both are 100
    when there are no tracked paths.
    """

    rules: tuple[CodeownersRule, ...]
    issues: tuple[CodeownersIssue, ...]
    assignments: tuple[tuple[str, tuple[str, ...]], ...]
    owned: tuple[str, ...]
    unowned: tuple[str, ...]
    owner_file_counts: tuple[tuple[str, int], ...]

    @property
    def total(self) -> int:
        return len(self.owned) + len(self.unowned)

    @property
    def coverage(self) -> Fraction:
        if not self.total:
            return Fraction(1)
        return Fraction(len(self.owned), self.total)

    @property
    def coverage_percent(self) -> float:
        return round(float(self.coverage * 100), 2)

    @property
    def ok(self) -> bool:
        """``True`` when there are no issues and every tracked path is owned."""
        return not self.issues and not self.unowned


def is_valid_owner(token: str) -> bool:
    """Return ``True`` for ``@user``, ``@org/team`` or an email address."""
    if _USER_RE.match(token):
        return len(token) - 1 <= _MAX_NAME_LENGTH
    if _TEAM_RE.match(token):
        return token.index("/") - 1 <= _MAX_NAME_LENGTH
    return bool(_EMAIL_RE.match(token))


def normalize_path(path: str) -> str:
    """Return ``path`` as a repository-relative ``/``-separated string."""
    path = path.replace("\\", "/")
    while path.startswith("./"):
        path = path[2:]
    return path.lstrip("/")


def parse_codeowners(content: str) -> tuple[CodeownersRule, ...]:
    """Parse ``CODEOWNERS`` text into rules, in file order.

    Owner tokens are kept verbatim so invalid ones can be reported.  Tokens
    from the first ``#``-prefixed word onward are an inline comment and are
    dropped without being treated as owners.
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
                break
            owners.append(token)
        rules.append(CodeownersRule(number, pattern, tuple(owners)))
    return tuple(rules)


def winning_rule(rules: Iterable[CodeownersRule], path: str) -> CodeownersRule | None:
    """Return the last valid rule matching ``path`` (last match wins)."""
    target = normalize_path(path)
    for rule in reversed(tuple(rules)):
        if rule.is_valid and rule.matches(target):
            return rule
    return None


def resolve_owners(rules: Iterable[CodeownersRule], path: str) -> tuple[str, ...]:
    """Return the effective owners of ``path``.

    Returns ``()`` when no valid rule matches or the winning rule has no owners.
    """
    rule = winning_rule(rules, path)
    return rule.owners if rule else ()


def audit_codeowners(content: str, tracked_paths: Iterable[str]) -> CodeownersAudit:
    """Audit ``CODEOWNERS`` text against the repository's tracked files."""
    rules = parse_codeowners(content)
    paths = sorted({normalize_path(p) for p in tracked_paths if normalize_path(p)})

    issues: list[CodeownersIssue] = [
        CodeownersIssue(
            rule.line,
            "invalid-owner",
            f"{rule.pattern}: invalid owner(s) {', '.join(rule.invalid_owners)}",
        )
        for rule in rules
        if not rule.is_valid
    ]

    assignments = []
    owned, unowned = [], []
    winners: dict[str, CodeownersRule] = {}
    for path in paths:
        rule = winning_rule(rules, path)
        if rule is not None:
            winners[path] = rule
        owners = rule.owners if rule else ()
        assignments.append((path, owners))
        (owned if owners else unowned).append(path)

    for rule in rules:
        if not rule.is_valid:
            continue
        matched = [path for path in paths if rule.matches(path)]
        if not matched:
            issues.append(
                CodeownersIssue(rule.line, "unmatched", f"{rule.pattern}: matches no tracked file")
            )
        elif all(winners.get(path) is not rule for path in matched):
            overriding = sorted({winners[path].line for path in matched if path in winners})
            lines = ", ".join(map(str, overriding))
            issues.append(
                CodeownersIssue(
                    rule.line,
                    "shadowed",
                    f"{rule.pattern}: every matching file is overridden by line(s) {lines}",
                )
            )

    counts: dict[str, int] = {}
    for _, owners in assignments:
        for owner in owners:
            counts[owner] = counts.get(owner, 0) + 1

    issues.sort(key=lambda issue: (issue.line, issue.kind, issue.message))
    return CodeownersAudit(
        rules=rules,
        issues=tuple(issues),
        assignments=tuple(assignments),
        owned=tuple(owned),
        unowned=tuple(unowned),
        owner_file_counts=tuple(sorted(counts.items())),
    )


@dataclass(frozen=True)
class _CompiledPattern:
    regex: re.Pattern[str]
    dir_only: bool
    # A final literal "*" (``docs/*``) covers only the file itself, not the
    # contents of directories it names.
    cover_contents: bool

    def matches(self, path: str) -> bool:
        parts = path.split("/")
        ancestors = ["/".join(parts[:i]) for i in range(1, len(parts))]
        if not self.dir_only:
            if self.regex.match(path):
                return True
        if not self.cover_contents and not self.dir_only:
            return False
        return any(self.regex.match(ancestor) for ancestor in ancestors)


@functools.lru_cache(maxsize=None)
def _compile(pattern: str) -> _CompiledPattern:
    body = pattern
    dir_only = body.endswith("/")
    body = body.rstrip("/") if dir_only else body
    anchored = body.startswith("/") or "/" in body
    body = body.lstrip("/")
    segments = body.split("/") if body else []
    cover_contents = not (segments and segments[-1] == "*" and not dir_only)
    if not segments:
        return _CompiledPattern(re.compile(r"(?!)"), dir_only, cover_contents)

    pieces: list[str] = []
    last = len(segments) - 1
    for index, segment in enumerate(segments):
        if segment == "**" and index < last:
            pieces.append("(?:[^/]+/)*")
            continue
        if segment == "**":
            pieces.append(".+")
            continue
        pieces.append(_segment_regex(segment))
        if index < last:
            pieces.append("/")
    core = "".join(pieces)
    prefix = "" if anchored else "(?:.*/)?"
    return _CompiledPattern(re.compile(f"^{prefix}{core}$"), dir_only, cover_contents)


def _segment_regex(segment: str) -> str:
    out: list[str] = []
    i = 0
    while i < len(segment):
        char = segment[i]
        if char == "*":
            out.append("[^/]*")
        elif char == "?":
            out.append("[^/]")
        elif char == "\\" and i + 1 < len(segment):
            i += 1
            out.append(re.escape(segment[i]))
        elif char == "[" and "]" in segment[i + 1 :]:
            end = segment.index("]", i + 1)
            cls = segment[i + 1 : end]
            negate = cls.startswith("!")
            cls = cls[1:] if negate else cls
            out.append("[" + ("^" if negate else "") + cls.replace("\\", "\\\\") + "]")
            i = end
        else:
            out.append(re.escape(char))
        i += 1
    return "".join(out)
