"""GitHub CODEOWNERS parser, path matcher and unowned-file coverage auditor.

Standalone module (standard library only).  It parses CODEOWNERS text into
ordered rules, resolves the effective owners of repository paths with GitHub's
last-match-wins precedence, and audits a list of tracked files for:

* unowned paths (no matching rule, or the winning rule lists no owners);
* shadowed dead rules (a valid rule that wins for no tracked path);
* invalid owner handles (not ``@user``, ``@org/team`` or an email address).

Pattern rules (gitignore-style subset used by GitHub):

* a pattern without a ``/`` (other than a trailing one) matches at any depth;
  otherwise it is anchored at the repository root (leading ``/`` is optional);
* a trailing ``/`` makes the pattern match directories only, i.e. everything
  beneath them;
* ``*`` and ``?`` never cross ``/``; ``**/`` matches zero or more directories;
* a bare ``*`` or ``dir/*`` names direct children only when used as a
  directory-owning pattern.

Owner tokens that are invalid make a rule ignored when resolving owners, as on
GitHub.  Results are deterministic: paths are sorted and counts are ordered.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from fractions import Fraction

__all__ = [
    "CodeownersAudit",
    "CodeownersIssue",
    "CodeownersRule",
    "audit_codeowners_coverage",
    "is_valid_owner",
    "normalize_path",
    "parse_codeowners",
    "pattern_matches",
    "resolve_owner",
    "resolve_owners_for_files",
]

# GitHub username: alphanumerics with single hyphens, at most 39 characters.
_USER_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9])*$")
_TEAM_RE = re.compile(
    r"^@[A-Za-z0-9](?:-?[A-Za-z0-9])*/[A-Za-z0-9](?:[A-Za-z0-9_.-])*$"
)
_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+$")
_MAX_USERNAME_LENGTH = 39


@dataclass(frozen=True)
class CodeownersRule:
    """One ``pattern owner...`` line; ``line`` is its 1-based line number."""

    line: int
    pattern: str
    owners: tuple[str, ...]

    @property
    def invalid_owners(self) -> tuple[str, ...]:
        """Owner tokens that are not a valid user, team or email."""
        return tuple(o for o in self.owners if not is_valid_owner(o))

    @property
    def valid(self) -> bool:
        """``True`` when every owner token is valid (rule is usable)."""
        return not self.invalid_owners


@dataclass(frozen=True)
class CodeownersIssue:
    """A problem found by :func:`audit_codeowners_coverage`.

    ``kind`` is ``"invalid-owner"`` or ``"shadowed"``.
    """

    line: int
    kind: str
    message: str


@dataclass(frozen=True)
class CodeownersAudit:
    """Result of :func:`audit_codeowners_coverage`.

    ``owned`` and ``unowned`` partition the de-duplicated tracked paths (both
    sorted).  ``owner_counts`` maps each owner to the number of owned paths it
    wins, sorted by owner.  ``coverage`` is ``len(owned) / total`` as an exact
    :class:`~fractions.Fraction`, and ``Fraction(1)`` when there are no paths.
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
    def coverage(self) -> Fraction:
        if not self.total:
            return Fraction(1)
        return Fraction(len(self.owned), self.total)

    @property
    def coverage_percent(self) -> Fraction:
        """Coverage as an exact percentage (``coverage * 100``)."""
        return self.coverage * 100

    @property
    def ok(self) -> bool:
        """``True`` when there are no issues and every path is owned."""
        return not self.issues and not self.unowned


def is_valid_owner(token: str) -> bool:
    """Return ``True`` for ``@user``, ``@org/team`` or an email address."""
    if not isinstance(token, str):
        return False
    if _USER_RE.match(token):
        return len(token) - 1 <= _MAX_USERNAME_LENGTH
    if _TEAM_RE.match(token):
        return token.index("/") - 1 <= _MAX_USERNAME_LENGTH
    return bool(_EMAIL_RE.match(token))


def normalize_path(path: str) -> str:
    """Normalize a repository-relative path to a POSIX string.

    Backslashes become ``/``; empty, absolute, ``.``/``..`` or otherwise
    unsafe paths raise ``ValueError``.
    """
    if not isinstance(path, str):
        raise ValueError(f"path must be a string: {path!r}")
    text = path.replace("\\", "/")
    if not text or text.strip() == "":
        raise ValueError("path must not be empty")
    if text.startswith("/") or re.match(r"^[A-Za-z]:", text):
        raise ValueError(f"path must be repository-relative: {path!r}")
    parts = [p for p in text.split("/") if p not in ("", ".")]
    if not parts:
        raise ValueError(f"path must name a file: {path!r}")
    if ".." in parts:
        raise ValueError(f"path must stay inside the repository: {path!r}")
    return "/".join(parts)


def parse_codeowners(content: str) -> tuple[CodeownersRule, ...]:
    """Parse CODEOWNERS text into rules in file order.

    Blank lines and full-line comments are skipped.  A ``#`` token starts an
    inline comment that ends the line.  ``\\#`` escapes a pattern starting with
    ``#``.  Owner tokens are kept verbatim so invalid ones can be reported.
    A pattern with no owners is kept (it makes matching paths unowned).
    """
    if not isinstance(content, str):
        raise ValueError("CODEOWNERS content must be a string")
    rules = []
    for number, raw in enumerate(content.splitlines(), start=1):
        tokens = []
        for token in raw.split():
            if token.startswith("#"):
                break
            tokens.append(token)
        if not tokens:
            continue
        pattern, *owners = tokens
        rules.append(CodeownersRule(number, pattern, tuple(owners)))
    return tuple(rules)


def pattern_matches(pattern: str, path: str) -> bool:
    """Return ``True`` when CODEOWNERS ``pattern`` covers repository ``path``.

    * Unanchored patterns (no ``/`` other than a trailing one) match at any
      depth; anchored patterns (leading or inner ``/``) match from the root.
    * A pattern that names a directory also covers everything beneath it.
    * A trailing ``/`` restricts the pattern to directories (their contents).
    * A final ``/*`` segment matches direct children only.
    """
    path = normalize_path(path)
    body = pattern
    if body.startswith("\\#"):
        body = body[1:]
    dir_only = body.endswith("/")
    body = body.strip("/") if dir_only else body.lstrip("/")
    if not body:
        return False
    anchored = pattern.startswith("/") or "/" in body
    regex = _compile(body, anchored)

    parts = path.split("/")
    # Every proper directory prefix of ``path`` (``a``, ``a/b`` for ``a/b/c``).
    candidates = ["/".join(parts[:end]) for end in range(1, len(parts))]
    if not dir_only:
        # A final "*" names only direct children, so it never owns a directory.
        if body == "*" or body.endswith("/*"):
            candidates = []
        candidates.append(path)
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


def _winning_rule(rules: tuple[CodeownersRule, ...], path: str) -> CodeownersRule | None:
    """Return the last valid rule matching ``path`` (last match wins)."""
    for rule in reversed(rules):
        if rule.valid and pattern_matches(rule.pattern, path):
            return rule
    return None


def resolve_owner(rules: Iterable[CodeownersRule], path: str) -> tuple[str, ...]:
    """Return the owners of ``path`` from the last matching valid rule.

    Returns ``()`` when no valid rule matches or the winning rule has no owners.
    """
    winner = _winning_rule(tuple(rules), normalize_path(path))
    return winner.owners if winner else ()


def resolve_owners_for_files(
    rules: Iterable[CodeownersRule], paths: Iterable[str]
) -> dict[str, tuple[str, ...]]:
    """Return ``{path: owners}`` for every normalized, de-duplicated path, sorted.

    Each value follows :func:`resolve_owner`: ``()`` means the path is unowned.
    """
    rule_tuple = tuple(rules)
    return {
        path: resolve_owner(rule_tuple, path)
        for path in sorted({normalize_path(p) for p in paths})
    }


def audit_codeowners_coverage(
    content: str, tracked_paths: Iterable[str]
) -> CodeownersAudit:
    """Audit CODEOWNERS ``content`` against the repository's ``tracked_paths``.

    * ``invalid-owner`` issue for each rule with malformed owner tokens; such
      rules are ignored when resolving owners.
    * ``shadowed`` issue for each valid rule that matches tracked paths yet
      wins for none of them (later rules always override it).
    * Paths are de-duplicated and sorted; a path is owned when its winning rule
      lists at least one owner, otherwise it is unowned.
    * ``owner_counts`` counts, per owner, the owned paths that owner wins for
      (a rule with several owners credits each of them).
    """
    rules = parse_codeowners(content)
    paths = sorted({normalize_path(p) for p in tracked_paths})

    issues = [
        CodeownersIssue(
            rule.line,
            "invalid-owner",
            f"{rule.pattern}: invalid owner(s) {', '.join(rule.invalid_owners)}",
        )
        for rule in rules
        if not rule.valid
    ]

    owned: list[str] = []
    unowned: list[str] = []
    winners: dict[str, CodeownersRule] = {}
    counts: Counter[str] = Counter()
    for path in paths:
        winner = _winning_rule(rules, path)
        if winner is not None:
            winners[path] = winner
        if winner is not None and winner.owners:
            owned.append(path)
            counts.update(winner.owners)
        else:
            unowned.append(path)

    for rule in rules:
        if not rule.valid:
            continue
        matched = [p for p in paths if pattern_matches(rule.pattern, p)]
        if matched and all(winners.get(p) is not rule for p in matched):
            overriding = sorted({winners[p].line for p in matched if p in winners})
            lines = ", ".join(map(str, overriding))
            issues.append(
                CodeownersIssue(
                    rule.line,
                    "shadowed",
                    f"{rule.pattern}: every matching path is overridden by line(s) {lines}",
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
