"""GitHub ``CODEOWNERS`` parser, path matcher, and unowned-file coverage auditor.

- :func:`parse_codeowners` turns ``CODEOWNERS`` text into ordered
  :class:`CodeownersRule` entries. Blank lines and full-line comments are
  skipped. A ``#`` that starts a token after the pattern ends the line, so
  ``*.js @js-owner #note`` has owner ``@js-owner`` only. ``\\#`` escapes a
  pattern beginning with ``#``.
- :func:`resolve_owners` applies *last match wins*: the last rule that matches
  a path decides its owners. A rule with no owners makes the path unowned.
  Rules with an invalid owner token are skipped entirely, as on GitHub.
- Patterns: a pattern with no ``/`` (other than a trailing one) matches at any
  depth; otherwise it is anchored at the repository root. A trailing ``/``
  matches only paths beneath the directory. A pattern naming a directory also
  owns everything beneath it, except that a final glob segment (``docs/*``)
  matches direct children only. ``*`` and ``?`` do not cross ``/``; ``**``
  spans any number of directories.
- :func:`audit_codeowners` reports invalid owner handles, shadowed rules (they
  match tracked files but never win), unmatched rules (they match no tracked
  file), and per-owner file counts plus coverage over the tracked files.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

_MAX_NAME_LENGTH = 39
_USER_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9])*$")
_TEAM_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9])*/[A-Za-z0-9][A-Za-z0-9_.-]*$")
_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+$")


def is_valid_owner(token: str) -> bool:
    """Return ``True`` for ``@user``, ``@org/team`` or an email address."""
    if _USER_RE.match(token):
        return len(token) - 1 <= _MAX_NAME_LENGTH
    if _TEAM_RE.match(token):
        return token.index("/") - 1 <= _MAX_NAME_LENGTH
    return bool(_EMAIL_RE.match(token))


def normalize_path(path: str) -> str:
    """Return a repository-relative path with leading ``./`` and ``/`` removed."""
    path = path.strip().replace("\\", "/")
    while path.startswith("./"):
        path = path[2:]
    return path.lstrip("/")


@dataclass(frozen=True)
class CodeownersRule:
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

    def matches(self, path: str) -> bool:
        """Return ``True`` when the rule's pattern matches repository ``path``."""
        return compile_pattern(self.pattern).match(normalize_path(path)) is not None


@dataclass(frozen=True)
class CodeownersIssue:
    """A problem found by :func:`audit_codeowners`.

    ``kind`` is ``"invalid-owner"``, ``"shadowed"`` (matches tracked files but
    never wins) or ``"unmatched"`` (matches no tracked file).
    """

    line: int
    kind: str
    message: str


@dataclass(frozen=True)
class CodeownersAudit:
    """Result of :func:`audit_codeowners`.

    ``owned`` and ``unowned`` partition the de-duplicated, sorted tracked paths.
    ``owner_counts`` is a sorted tuple of ``(owner, file_count)``; a file with
    several owners counts for each of them. ``coverage_percent`` is
    ``owned / total`` as a percentage rounded to two decimals (``100.0`` when
    there are no tracked paths).
    """

    rules: tuple[CodeownersRule, ...]
    issues: tuple[CodeownersIssue, ...]
    owned: tuple[str, ...]
    unowned: tuple[str, ...]
    owner_counts: tuple[tuple[str, int], ...]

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
        """``True`` when there are no issues and every tracked path is owned."""
        return not self.issues and not self.unowned


def parse_codeowners(content: str) -> tuple[CodeownersRule, ...]:
    """Parse ``CODEOWNERS`` text into rules in file order."""
    rules = []
    for number, raw in enumerate(content.splitlines(), start=1):
        tokens = raw.split()
        if not tokens or tokens[0].startswith("#"):
            continue
        pattern, *rest = tokens
        owners: list[str] = []
        for token in rest:
            cut = token.find("#")
            if cut >= 0:
                if cut > 0:
                    owners.append(token[:cut])
                break
            owners.append(token)
        rules.append(CodeownersRule(number, pattern, tuple(owners)))
    return tuple(rules)


def _translate_segment(segment: str) -> str:
    out = []
    i = 0
    while i < len(segment):
        ch = segment[i]
        if ch == "\\" and i + 1 < len(segment):
            i += 1
            out.append(re.escape(segment[i]))
        elif ch == "*":
            out.append("[^/]*")
        elif ch == "?":
            out.append("[^/]")
        else:
            out.append(re.escape(ch))
        i += 1
    return "".join(out)


def _is_glob(segment: str) -> bool:
    return "*" in segment or "?" in segment


_cache: dict[str, re.Pattern[str]] = {}


def compile_pattern(pattern: str) -> re.Pattern[str]:
    """Compile a CODEOWNERS pattern into an anchored regular expression."""
    cached = _cache.get(pattern)
    if cached is not None:
        return cached

    directory_only = pattern.endswith("/")
    body_src = pattern.rstrip("/")
    anchored = body_src.startswith("/") or "/" in body_src
    body_src = body_src.lstrip("/")

    if not body_src:
        regex = r"^.+$"
    else:
        segments = body_src.split("/")
        out = ""
        for index, segment in enumerate(segments):
            last = index == len(segments) - 1
            if segment == "**":
                if last:
                    out += ".+"
                else:
                    out += "(?:.*/)?"
            else:
                out += _translate_segment(segment)
                if not last:
                    out += "/"
        last_segment = segments[-1]
        if directory_only:
            suffix = "/.+"
        elif last_segment == "**" or _is_glob(last_segment):
            suffix = ""
        else:
            suffix = "(?:/.*)?"
        prefix = "" if anchored else "(?:.*/)?"
        regex = "^" + prefix + out + suffix + "$"

    compiled = re.compile(regex)
    _cache[pattern] = compiled
    return compiled


def winning_rule(rules: Iterable[CodeownersRule], path: str) -> CodeownersRule | None:
    """Return the last valid rule matching ``path``, or ``None``."""
    normalized = normalize_path(path)
    winner = None
    for rule in rules:
        if rule.is_valid and compile_pattern(rule.pattern).match(normalized):
            winner = rule
    return winner


def resolve_owners(rules: Iterable[CodeownersRule], path: str) -> tuple[str, ...]:
    """Return the owners of ``path`` (``()`` when unowned)."""
    rule = winning_rule(tuple(rules), path)
    return rule.owners if rule else ()


def audit_codeowners(content: str, tracked_paths: Iterable[str]) -> CodeownersAudit:
    """Audit ``CODEOWNERS`` text against the repository's tracked paths."""
    rules = parse_codeowners(content)
    paths = sorted({normalize_path(p) for p in tracked_paths if normalize_path(p)})

    issues: list[CodeownersIssue] = []
    winners: set[int] = set()
    matched: set[int] = set()
    owned: list[str] = []
    unowned: list[str] = []
    counts: dict[str, int] = {}

    for rule in rules:
        if rule.invalid_owners:
            issues.append(
                CodeownersIssue(
                    rule.line,
                    "invalid-owner",
                    f"invalid owner(s) {', '.join(rule.invalid_owners)} in rule '{rule.pattern}'",
                )
            )

    for path in paths:
        hits = [
            index
            for index, rule in enumerate(rules)
            if rule.is_valid and compile_pattern(rule.pattern).match(path)
        ]
        matched.update(hits)
        winner_index = hits[-1] if hits else None
        if winner_index is not None:
            winners.add(winner_index)
        owners = rules[winner_index].owners if winner_index is not None else ()
        if owners:
            owned.append(path)
            for owner in sorted(set(owners)):
                counts[owner] = counts.get(owner, 0) + 1
        else:
            unowned.append(path)

    for index, rule in enumerate(rules):
        if not rule.is_valid:
            continue
        if index in winners:
            continue
        if index in matched:
            issues.append(
                CodeownersIssue(
                    rule.line,
                    "shadowed",
                    f"rule '{rule.pattern}' matches tracked files but is always overridden by a later rule",
                )
            )
        else:
            issues.append(
                CodeownersIssue(
                    rule.line,
                    "unmatched",
                    f"rule '{rule.pattern}' matches no tracked file",
                )
            )

    issues.sort(key=lambda issue: (issue.line, issue.kind))
    return CodeownersAudit(
        rules=rules,
        issues=tuple(issues),
        owned=tuple(owned),
        unowned=tuple(unowned),
        owner_counts=tuple(sorted(counts.items())),
    )
