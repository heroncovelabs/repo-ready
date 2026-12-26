"""Audit how completely a GitHub ``CODEOWNERS`` file covers a repository.

``parse_codeowners`` turns the file into ordered :class:`OwnerRule` entries,
``resolve_owners`` maps every path of a file list to its effective owners, and
``audit_codeowners`` reports unowned paths, dead rules, invalid owner handles,
per-owner file counts and the coverage percentage.

Patterns follow the case-sensitive gitignore subset GitHub supports:

- a pattern with a leading or inner ``/`` is anchored at the repository root,
  any other pattern matches at every depth;
- a trailing ``/`` matches directories only, i.e. everything beneath them;
- a pattern naming a directory also owns everything beneath it, except that a
  final ``/*`` only matches direct children;
- ``*`` and ``?`` never cross ``/``; ``**/``, ``/**/`` and a trailing ``/**``
  span any number of directories;
- a backslash escapes the next character, so ``\\ `` is a literal space.

GitHub does not support ``!`` negation, a ``\\#`` prefix or ``[ ]`` ranges.  The
first two are reported as unsupported patterns; brackets are literal characters.

The last matching rule wins.  As on GitHub, a line with an invalid owner or an
unsupported pattern is skipped entirely, and a rule without owners makes its
paths unowned.  Results depend only on the inputs, never on the order or
duplication of the file list.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from functools import lru_cache

from .models import repo_path

__all__ = [
    "CoverageAudit",
    "DeadRule",
    "InvalidOwner",
    "OwnerRule",
    "audit_codeowners",
    "is_valid_owner",
    "matches_pattern",
    "parse_codeowners",
    "resolve_owners",
]

_MAX_LOGIN_LENGTH = 39
# The optional ``_shortcode`` suffix belongs to enterprise managed users.
_USER = re.compile(r"@(?P<login>[A-Za-z0-9](?:-?[A-Za-z0-9])*(?:_[A-Za-z0-9]+)?)")
_TEAM = re.compile(r"@(?P<login>[A-Za-z0-9](?:-?[A-Za-z0-9])*)/[A-Za-z0-9_][A-Za-z0-9_.-]*")
_EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+")

# A backslash keeps the following character, even a space, inside the token.
_TOKEN = re.compile(r"(?:\\.|\S)+")

_CATCH_ALL_PATTERNS = ("*", "**", "/**", "**/*")


@dataclass(frozen=True)
class OwnerRule:
    """One ``pattern owner...`` line; ``line`` is its 1-based line number."""

    line: int
    pattern: str
    owners: tuple[str, ...]

    @property
    def invalid_owners(self) -> tuple[str, ...]:
        """Return the owner tokens that are not a user, team or email."""
        return tuple(owner for owner in self.owners if not is_valid_owner(owner))

    @property
    def supported(self) -> bool:
        """Return ``False`` for pattern syntax GitHub does not support."""
        return not self.pattern.startswith(("!", "\\#"))

    @property
    def effective(self) -> bool:
        """Return ``True`` when GitHub applies the line instead of skipping it."""
        return self.supported and not self.invalid_owners


@dataclass(frozen=True)
class InvalidOwner:
    """An owner token on ``line`` that is not ``@user``, ``@org/team`` or an email."""

    line: int
    owner: str


@dataclass(frozen=True)
class DeadRule:
    """A rule that never wins because the rules on lines ``shadowed_by`` do."""

    line: int
    pattern: str
    shadowed_by: tuple[int, ...]


@dataclass(frozen=True)
class CoverageAudit:
    """Result of :func:`audit_codeowners`.

    ``owned`` and ``unowned`` partition the de-duplicated paths, both sorted.
    ``owner_counts`` holds ``(owner, files)`` pairs sorted by owner, including
    owners with no files; a file with several owners counts once for each.
    ``unmatched_rules`` match no path but are not shadowed.  Issues about rules
    are in line order.
    """

    rules: tuple[OwnerRule, ...]
    owned: tuple[str, ...]
    unowned: tuple[str, ...]
    owner_counts: tuple[tuple[str, int], ...]
    dead_rules: tuple[DeadRule, ...]
    unmatched_rules: tuple[OwnerRule, ...]
    unsupported_rules: tuple[OwnerRule, ...]
    invalid_owners: tuple[InvalidOwner, ...]

    @property
    def total(self) -> int:
        return len(self.owned) + len(self.unowned)

    @property
    def coverage_percent(self) -> float:
        """Return the owned share of paths, rounded to two decimals.

        An empty file list is fully covered.  Rounding never reports ``100.0``
        while a path is still unowned.
        """
        if not self.unowned:
            return 100.0
        return min(round(100 * len(self.owned) / self.total, 2), 99.99)


def is_valid_owner(token: str) -> bool:
    """Return ``True`` for ``@user``, ``@org/team`` or an email address."""
    match = _USER.fullmatch(token) or _TEAM.fullmatch(token)
    if match:
        return len(match.group("login")) <= _MAX_LOGIN_LENGTH
    return _EMAIL.fullmatch(token) is not None


def parse_codeowners(content: str) -> tuple[OwnerRule, ...]:
    """Parse ``CODEOWNERS`` text into rules in file order.

    Blank lines are skipped and a token starting with ``#`` comments out the
    rest of its line.  Patterns and owners are kept verbatim, so that the audit
    can report the invalid ones.
    """
    rules = []
    for number, line in enumerate(content.removeprefix("\ufeff").splitlines(), start=1):
        tokens = []
        for token in _TOKEN.findall(line):
            if token.startswith("#"):
                break
            tokens.append(token)
        if tokens:
            rules.append(OwnerRule(number, tokens[0], tuple(tokens[1:])))
    return tuple(rules)


def matches_pattern(pattern: str, path: str) -> bool:
    """Return ``True`` when a ``CODEOWNERS`` pattern matches a repository file."""
    return _compile(pattern).fullmatch(repo_path(path)) is not None


def resolve_owners(
    rules: Iterable[OwnerRule], paths: Iterable[str]
) -> dict[str, tuple[str, ...]]:
    """Map each normalized path, in sorted order, to its effective owners.

    Paths that no effective rule matches, or whose winning rule has no owners,
    map to ``()``.  Raises ``ValueError`` for paths outside the repository.
    """
    ordered = tuple(rules)
    resolved = {}
    for path in _normalize(paths):
        matching = _matching_rules(ordered, path)
        resolved[path] = matching[-1].owners if matching else ()
    return resolved


def audit_codeowners(content: str, paths: Iterable[str]) -> CoverageAudit:
    """Audit ``CODEOWNERS`` text against the files of a repository.

    A rule is dead when later rules win for every path it matches, or when a
    later rule has an equivalent or catch-all pattern, whatever the paths are.
    Owners are compared case-insensitively and reported as first spelled.
    """
    rules = parse_codeowners(content)
    effective = tuple(rule for rule in rules if rule.effective)

    spellings: dict[str, str] = {}
    for rule in effective:
        for owner in rule.owners:
            spellings.setdefault(owner.lower(), owner)
    counts = dict.fromkeys(sorted(spellings), 0)

    owned, unowned = [], []
    # For each matching rule, the lines that win for the paths it matches.
    winning_lines: dict[int, set[int]] = {}
    for path in _normalize(paths):
        matching = _matching_rules(effective, path)
        for rule in matching:
            winning_lines.setdefault(rule.line, set()).add(matching[-1].line)
        owners = matching[-1].owners if matching else ()
        (owned if owners else unowned).append(path)
        for key in {owner.lower() for owner in owners}:
            counts[key] += 1

    dead, unmatched = [], []
    for index, rule in enumerate(effective):
        lines = winning_lines.get(rule.line)
        if lines is None:
            lines = _covering_lines(rule, effective[index + 1 :])
            if not lines:
                unmatched.append(rule)
                continue
        if rule.line not in lines:
            dead.append(DeadRule(rule.line, rule.pattern, tuple(sorted(lines))))

    return CoverageAudit(
        rules=rules,
        owned=tuple(owned),
        unowned=tuple(unowned),
        owner_counts=tuple((spellings[key], count) for key, count in counts.items()),
        dead_rules=tuple(dead),
        unmatched_rules=tuple(unmatched),
        unsupported_rules=tuple(rule for rule in rules if not rule.supported),
        invalid_owners=tuple(
            InvalidOwner(rule.line, owner) for rule in rules for owner in rule.invalid_owners
        ),
    )


def _normalize(paths: Iterable[str]) -> list[str]:
    return sorted({repo_path(path) for path in paths})


def _matching_rules(rules: tuple[OwnerRule, ...], path: str) -> list[OwnerRule]:
    return [rule for rule in rules if _compile(rule.pattern).fullmatch(path) and rule.effective]


def _covering_lines(rule: OwnerRule, later: tuple[OwnerRule, ...]) -> set[int]:
    """Return the lines of ``later`` rules that match whatever ``rule`` matches."""
    covering = {_compile(pattern) for pattern in (rule.pattern, *_CATCH_ALL_PATTERNS)}
    return {other.line for other in later if _compile(other.pattern) in covering}


@lru_cache(maxsize=4096)
def _compile(pattern: str) -> re.Pattern[str]:
    """Translate a pattern into a regex for the full path of a matching file."""
    directory_only = pattern.endswith("/")
    body = pattern.removesuffix("/")
    anchored = "/" in body
    body = body.removeprefix("/")
    if not body:
        return re.compile(r"(?!)")

    out = [] if anchored else ["(?:.*/)?"]
    index = 0
    while index < len(body):
        char = body[index]
        segment_start = index == 0 or body[index - 1] == "/"
        if segment_start and body.startswith("**/", index):
            out.append("(?:.*/)?")
            index += 3
            continue
        if segment_start and body[index:] == "**":
            out.append(".+")
            break
        if char == "*":
            out.append("[^/]*")
        elif char == "?":
            out.append("[^/]")
        else:
            if char == "\\" and index + 1 < len(body):
                index += 1
                char = body[index]
            out.append(re.escape(char))
        index += 1

    if directory_only:
        out.append("/.+")
    elif not (anchored and (body == "*" or body.endswith("/*"))):
        out.append("(?:/.+)?")
    return re.compile("".join(out), re.DOTALL)
