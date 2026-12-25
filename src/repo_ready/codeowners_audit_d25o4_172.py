"""GitHub ``CODEOWNERS`` parser, path matcher, and unowned-file auditor.

:func:`parse_codeowners` turns ``CODEOWNERS`` text into ordered
:class:`CodeownersRule` entries.  :func:`resolve_owners` applies GitHub's
*last match wins* precedence to a repository-relative path.
:func:`audit_codeowners` resolves owners for a list of tracked files and
reports unowned files, per-owner file counts, coverage, shadowed (dead) rules
and invalid owner handles.

Pattern semantics follow GitHub's gitignore-style subset:

- a leading ``/`` anchors the pattern at the repository root; a pattern with
  a ``/`` anywhere other than its trailing position is anchored too; otherwise
  it matches at any depth (``*.js`` owns ``a/b/c.js``);
- a trailing ``/`` makes the pattern match directories only, i.e. it owns
  everything beneath a matching directory (``docs/`` owns ``docs/a.md``);
- a pattern naming a path also owns everything beneath it, except when its
  final segment contains a wildcard: ``docs/*`` owns ``docs/a.md`` but not
  ``docs/sub/a.md``;
- ``*`` and ``?`` never cross ``/``; ``**/`` at the start, ``/**/`` in the
  middle and ``/**`` at the end span any number of directories;
- a ``#`` that starts a whitespace-separated token begins a comment that runs
  to the end of the line; ``\\#`` escapes a literal leading ``#``.

A rule with an invalid owner handle is ignored when resolving owners (GitHub
rejects such lines).  A rule without owners makes the paths it wins unowned.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field

__all__ = [
    "CodeownersAudit",
    "CodeownersIssue",
    "CodeownersRule",
    "audit_codeowners",
    "is_valid_owner",
    "normalize_path",
    "parse_codeowners",
    "resolve_owners",
]

_MAX_USERNAME_LENGTH = 39
_USER_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9])*$")
_TEAM_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9])*/[A-Za-z0-9][A-Za-z0-9_.-]*$")
_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+$")


def normalize_path(path: str) -> str:
    """Return ``path`` as a repository-relative POSIX path without ``./``.

    Raises ``ValueError`` for absolute paths or paths that escape the
    repository via ``..``.
    """
    text = path.replace("\\", "/")
    if text.startswith("/") or re.match(r"^[A-Za-z]:", text):
        raise ValueError(f"path must be repository-relative: {path!r}")
    parts = [part for part in text.split("/") if part not in ("", ".")]
    if ".." in parts:
        raise ValueError(f"path must stay inside the repository: {path!r}")
    return "/".join(parts)


def is_valid_owner(token: str) -> bool:
    """Return ``True`` for a ``@user``, an ``@org/team`` or an email address."""
    if _USER_RE.match(token):
        return len(token) - 1 <= _MAX_USERNAME_LENGTH
    if _TEAM_RE.match(token):
        return token.index("/") - 1 <= _MAX_USERNAME_LENGTH
    return bool(_EMAIL_RE.match(token))


def _translate(body: str) -> str:
    """Translate the glob ``body`` (no anchor, no trailing slash) to regex."""
    out: list[str] = []
    i = 0
    n = len(body)
    while i < n:
        c = body[i]
        if body.startswith("**", i):
            at_start = i == 0
            after_slash = i > 0 and body[i - 1] == "/"
            if at_start and body[i + 2 : i + 3] == "/":
                out.append("(?:.*/)?")
                i += 3
                continue
            if after_slash and body[i + 2 : i + 3] == "/":
                # ``/**/`` was already emitted as ``/``; replace it below.
                out.append("(?:.*/)?")
                i += 3
                continue
            if after_slash and i + 2 == n:
                # trailing ``/**`` (the ``/`` was emitted already).
                out.append(".*")
                i += 2
                continue
            out.append("[^/]*")
            i += 2
            continue
        if c == "*":
            out.append("[^/]*")
        elif c == "?":
            out.append("[^/]")
        elif c == "[":
            end = body.find("]", i + 2 if body[i + 1 : i + 2] in ("!", "^") else i + 1)
            if end == -1:
                out.append(re.escape(c))
            else:
                content = body[i + 1 : end]
                if content[:1] == "!":
                    content = "^" + content[1:]
                content = content.replace("\\", "\\\\")
                out.append("[" + content + "]")
                i = end + 1
                continue
        elif c == "\\" and i + 1 < n:
            i += 1
            out.append(re.escape(body[i]))
        else:
            out.append(re.escape(c))
        i += 1
    return "".join(out)


@dataclass(frozen=True)
class CodeownersRule:
    """One ``pattern owner...`` line.

    ``line`` is the 1-based line number, ``owners`` the owner tokens kept
    verbatim (invalid ones are reported by the audit) and ``pattern`` the
    pattern as written.
    """

    line: int
    pattern: str
    owners: tuple[str, ...]
    _exact: re.Pattern[str] | None = field(init=False, repr=False, compare=False)
    _descendants: re.Pattern[str] | None = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        exact, descendants = _compile_pattern(self.pattern)
        object.__setattr__(self, "_exact", exact)
        object.__setattr__(self, "_descendants", descendants)

    @property
    def invalid_owners(self) -> tuple[str, ...]:
        """Return owner tokens that are not a valid user, team or email."""
        return tuple(owner for owner in self.owners if not is_valid_owner(owner))

    @property
    def valid(self) -> bool:
        """``True`` when every owner token is valid (a rule with no owners is valid)."""
        return not self.invalid_owners

    def matches(self, path: str) -> bool:
        """Return ``True`` when this rule's pattern owns repository ``path``."""
        path = normalize_path(path)
        if self._exact is not None and self._exact.fullmatch(path):
            return True
        return self._descendants is not None and self._descendants.fullmatch(path) is not None


def _compile_pattern(pattern: str) -> tuple[re.Pattern[str] | None, re.Pattern[str] | None]:
    """Compile ``pattern`` to (exact, descendants) regexes.

    ``exact`` matches the path itself; ``descendants`` (``None`` when not
    applicable) matches paths beneath a path matching the pattern.
    """
    text = pattern
    anchored = False
    if text.startswith("/"):
        anchored = True
        text = text.lstrip("/")
    dir_only = text.endswith("/") and not text.endswith("\\/")
    if dir_only:
        text = text.rstrip("/")
    if "/" in text:
        anchored = True
    if not text:
        return None, None
    body = _translate(text)
    prefix = "" if anchored else "(?:.*/)?"
    exact_re = re.compile(prefix + body)
    last_segment = text.rsplit("/", 1)[-1]
    if dir_only:
        return None, re.compile(prefix + body + "/.+")
    wildcard_last = "*" in last_segment or "?" in last_segment
    descendants = None if wildcard_last else re.compile(prefix + body + "/.+")
    return exact_re, descendants


def _split_line(raw: str) -> tuple[str, list[str]] | None:
    """Split one line into (pattern, owner tokens); ``None`` for blank/comment."""
    tokens: list[str] = []
    for token in raw.split():
        if token.startswith("#"):
            break
        tokens.append(token)
    if not tokens:
        return None
    pattern, *owners = tokens
    return pattern, owners


def parse_codeowners(content: str) -> tuple[CodeownersRule, ...]:
    """Parse ``CODEOWNERS`` text into rules in file order.

    Blank lines and comment-only lines are skipped.  A comment that follows
    a pattern (``*.js @owner # note``) ends the line, so its words are never
    read as owners.
    """
    rules = []
    for number, raw in enumerate(content.splitlines(), start=1):
        parsed = _split_line(raw)
        if parsed is None:
            continue
        pattern, owners = parsed
        rules.append(CodeownersRule(number, pattern, tuple(owners)))
    return tuple(rules)


def _winning_index(rules: tuple[CodeownersRule, ...], path: str) -> int | None:
    for index in range(len(rules) - 1, -1, -1):
        rule = rules[index]
        if rule.valid and rule.matches(path):
            return index
    return None


def resolve_owners(rules: Iterable[CodeownersRule], path: str) -> tuple[str, ...]:
    """Return the owners of ``path`` from the last matching valid rule.

    Returns ``()`` when no valid rule matches or the winning rule lists no
    owners.
    """
    rules = tuple(rules)
    index = _winning_index(rules, normalize_path(path))
    return rules[index].owners if index is not None else ()


@dataclass(frozen=True)
class CodeownersIssue:
    """A problem found by :func:`audit_codeowners`.

    ``kind`` is ``"invalid-owner"`` (the rule is ignored) or ``"shadowed"``
    (a dead rule: it matches tracked files but never wins for any of them).
    """

    line: int
    kind: str
    message: str


@dataclass(frozen=True)
class CodeownersAudit:
    """Result of :func:`audit_codeowners`.

    ``owned`` and ``unowned`` partition the sorted, de-duplicated tracked
    paths.  ``owner_counts`` maps each owner to the number of tracked files it
    owns (a file with several owners counts for each), sorted by owner.
    ``coverage_percent`` is the owned share rounded to two decimals (100.0
    when there are no tracked paths).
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


def audit_codeowners(content: str, tracked_paths: Iterable[str]) -> CodeownersAudit:
    """Audit ``CODEOWNERS`` text against the repository's tracked files."""
    rules = parse_codeowners(content)
    paths = sorted({normalize_path(p) for p in tracked_paths})

    issues: list[CodeownersIssue] = []
    for rule in rules:
        bad = rule.invalid_owners
        if bad:
            issues.append(
                CodeownersIssue(
                    rule.line,
                    "invalid-owner",
                    f"invalid owner(s) {', '.join(bad)}; rule ignored",
                )
            )

    winners: dict[int, int] = {}  # rule index -> number of paths it wins
    owned: list[str] = []
    unowned: list[str] = []
    counts: dict[str, int] = {}
    for path in paths:
        index = _winning_index(rules, path)
        if index is None:
            unowned.append(path)
            continue
        winner = rules[index]
        winners[index] = winners.get(index, 0) + 1
        if winner.owners:
            owned.append(path)
            for owner in winner.owners:
                counts[owner] = counts.get(owner, 0) + 1
        else:
            unowned.append(path)

    for index, rule in enumerate(rules):
        if not rule.valid or winners.get(index):
            continue
        if any(rule.matches(path) for path in paths):
            issues.append(
                CodeownersIssue(
                    rule.line,
                    "shadowed",
                    f"rule {rule.pattern!r} matches tracked files but is overridden by later rules",
                )
            )

    issues.sort(key=lambda issue: (issue.line, issue.kind))
    return CodeownersAudit(
        rules=rules,
        issues=tuple(issues),
        owned=tuple(owned),
        unowned=tuple(sorted(unowned)),
        owner_counts=tuple(sorted(counts.items())),
    )
