"""Audit how completely a GitHub ``CODEOWNERS`` file covers a repository.

``parse_codeowners`` turns the file into ordered :class:`OwnerRule` entries,
``resolve_owners`` maps every path of a file list to its effective owners, and
``audit_codeowners`` reports unowned paths, dead rules, invalid lines, per-owner
file counts and the coverage percentage.  Nothing is read from disk.

Pattern semantics
-----------------
- a pattern without a ``/`` (other than a trailing one) matches at any depth;
  any other pattern is anchored at the repository root;
- a trailing ``/`` matches only directories, i.e. everything beneath them;
- a pattern naming a directory also owns everything beneath it, except that a
  final ``*`` segment (``docs/*``) only matches direct children;
- ``*`` and ``?`` never cross ``/``; a ``**`` segment spans any number of
  directories;
- ``\\`` escapes the next character, so ``my\\ docs/`` names ``my docs/``;
- matching is case-sensitive.

The last matching rule wins, and a winning rule without owners leaves the path
unowned.  As on GitHub, a line with an invalid owner or with unsupported syntax
(``!`` negation, ``[ ]`` ranges, a leading ``\\#``, ``***``) is skipped when
resolving.  Whether a well-formed owner really exists cannot be checked offline.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from functools import lru_cache

from .codeowners import is_valid_owner
from .models import repo_path

__all__ = [
    "CodeownersCoverage",
    "DeadRule",
    "OwnerRule",
    "audit_codeowners",
    "parse_codeowners",
    "resolve_owners",
]

# A token is a run of non-blanks in which a backslash may escape a blank.
_TOKEN_RE = re.compile(r"(?:\\.|\S)+")
_UNSUPPORTED_RE = re.compile(r"!|\\#|(?:\\.|[^\\])*?(?:[\[\]]|\*{3})")
# Enterprise managed users have a ``_shortcode`` suffix.
_MANAGED_USER_RE = re.compile(
    r"@(?=.{1,39}$)[A-Za-z0-9](?:-?[A-Za-z0-9])*_[A-Za-z0-9]+"
)


@dataclass(frozen=True)
class OwnerRule:
    """One ``pattern owner...`` line; ``line`` is its 1-based line number."""

    line: int
    pattern: str
    owners: tuple[str, ...]

    @property
    def invalid_owners(self) -> tuple[str, ...]:
        """Return the owner tokens that are not a user, team, or email."""
        return tuple(
            owner
            for owner in self.owners
            if not is_valid_owner(owner) and not _MANAGED_USER_RE.fullmatch(owner)
        )

    @property
    def has_valid_pattern(self) -> bool:
        """Return ``False`` when the pattern uses syntax GitHub rejects."""
        return not _UNSUPPORTED_RE.match(self.pattern)

    @property
    def effective(self) -> bool:
        """Return ``True`` when the line takes part in owner resolution."""
        return self.has_valid_pattern and not self.invalid_owners

    def matches(self, path: str) -> bool:
        """Return ``True`` when the pattern matches repository file ``path``."""
        return self.has_valid_pattern and bool(
            _compile(self.pattern).fullmatch(_file_path(path))
        )


@dataclass(frozen=True)
class DeadRule:
    """A rule that matches files but never wins.

    ``shadowed_by`` holds the sorted line numbers of the rules that win instead.
    """

    rule: OwnerRule
    shadowed_by: tuple[int, ...]


@dataclass(frozen=True)
class CodeownersCoverage:
    """Result of :func:`audit_codeowners`.

    ``owners_by_path`` maps every de-duplicated path, in sorted order, to its
    owners.  ``owner_counts`` maps each owner of at least one file, in
    case-insensitive name order, to its number of files; a file with several
    owners counts once for each of them.  All rule tuples are in file order.
    """

    rules: tuple[OwnerRule, ...]
    owners_by_path: dict[str, tuple[str, ...]]
    owner_counts: dict[str, int]
    dead_rules: tuple[DeadRule, ...]
    unmatched_rules: tuple[OwnerRule, ...]

    @property
    def unowned(self) -> tuple[str, ...]:
        """Return the sorted paths that have no owner."""
        return tuple(path for path, owners in self.owners_by_path.items() if not owners)

    @property
    def invalid_owner_rules(self) -> tuple[OwnerRule, ...]:
        """Return the rules that have ``invalid_owners``."""
        return tuple(rule for rule in self.rules if rule.invalid_owners)

    @property
    def invalid_pattern_rules(self) -> tuple[OwnerRule, ...]:
        """Return the rules whose pattern uses unsupported syntax."""
        return tuple(rule for rule in self.rules if not rule.has_valid_pattern)

    @property
    def total_files(self) -> int:
        return len(self.owners_by_path)

    @property
    def owned_files(self) -> int:
        return self.total_files - len(self.unowned)

    @property
    def coverage_percent(self) -> float:
        """Return the owned share in percent, rounded to two decimals.

        It is ``100.0`` for an empty file list, and never rounds up to
        ``100.0`` while a path is unowned.
        """
        if self.owned_files == self.total_files:
            return 100.0
        return min(round(100 * self.owned_files / self.total_files, 2), 99.99)


def parse_codeowners(content: str) -> tuple[OwnerRule, ...]:
    """Parse ``CODEOWNERS`` text into rules in file order.

    Blank lines and comments are skipped; a token starting with ``#`` ends the
    line.  Invalid patterns and owners are kept verbatim so the audit can
    report them.
    """
    rules = []
    for number, raw in enumerate(content.removeprefix("\ufeff").splitlines(), start=1):
        tokens = []
        for token in _TOKEN_RE.findall(raw):
            if token.startswith("#"):
                break
            tokens.append(token)
        if tokens:
            rules.append(OwnerRule(number, tokens[0], tuple(tokens[1:])))
    return tuple(rules)


def resolve_owners(
    rules: Iterable[OwnerRule], paths: Iterable[str]
) -> dict[str, tuple[str, ...]]:
    """Map each path, sorted and de-duplicated, to its effective owners.

    The value is ``()`` for unowned paths.  Raises ``TypeError`` when ``paths``
    is a single string and ``ValueError`` for paths outside the repository.
    """
    ordered = tuple(rules)
    return {
        path: matching[-1].owners if matching else ()
        for path, matching in _matching_rules(ordered, paths).items()
    }


def audit_codeowners(content: str, paths: Iterable[str]) -> CodeownersCoverage:
    """Audit ``CODEOWNERS`` text against the repository files ``paths``.

    An effective rule is dead when it matches files but a later rule wins for
    every one of them, and unmatched when it matches no file at all.  Raises
    the same errors as :func:`resolve_owners`.
    """
    rules = parse_codeowners(content)
    matching_rules = _matching_rules(rules, paths)

    # Owner names are case-insensitive: count them under their first spelling.
    spelling: dict[str, str] = {}
    for rule in rules:
        if rule.effective:
            for owner in rule.owners:
                spelling.setdefault(owner.lower(), owner)

    owners_by_path: dict[str, tuple[str, ...]] = {}
    counts: dict[str, int] = {}
    winning_lines: dict[int, set[int]] = {}
    for path, matching in matching_rules.items():
        owners_by_path[path] = matching[-1].owners if matching else ()
        for owner in {owner.lower() for owner in owners_by_path[path]}:
            counts[owner] = counts.get(owner, 0) + 1
        for rule in matching:
            winning_lines.setdefault(rule.line, set()).add(matching[-1].line)

    dead = []
    unmatched = []
    for rule in rules:
        if not rule.effective:
            continue
        winners = winning_lines.get(rule.line)
        if winners is None:
            unmatched.append(rule)
        elif rule.line not in winners:
            dead.append(DeadRule(rule, tuple(sorted(winners))))

    return CodeownersCoverage(
        rules=rules,
        owners_by_path=owners_by_path,
        owner_counts={spelling[owner]: counts[owner] for owner in sorted(counts)},
        dead_rules=tuple(dead),
        unmatched_rules=tuple(unmatched),
    )


def _matching_rules(
    rules: tuple[OwnerRule, ...], paths: Iterable[str]
) -> dict[str, list[OwnerRule]]:
    """Map each sorted path to the effective rules matching it, in file order."""
    if isinstance(paths, str):
        raise TypeError("paths must be an iterable of paths, not a string")
    compiled = [(rule, _compile(rule.pattern)) for rule in rules if rule.effective]
    return {
        path: [rule for rule, regex in compiled if regex.fullmatch(path)]
        for path in sorted({_file_path(path) for path in paths})
    }


def _file_path(path: str) -> str:
    normalized = repo_path(path)
    if normalized == ".":
        raise ValueError(f"path must name a file: {path!r}")
    return normalized


@lru_cache(maxsize=1024)
def _compile(pattern: str) -> re.Pattern[str]:
    """Translate a supported ``CODEOWNERS`` pattern to a full-path regex."""
    if pattern == "/":
        return re.compile(r"(?!)")  # Names the root itself, never a file.
    segments = pattern.split("/")
    if segments[0] == "":
        del segments[0]
    elif "/" not in pattern[:-1]:
        segments.insert(0, "**")
    if segments[-1] == "":
        # ``**/`` must consume at least one directory, not match files directly.
        segments[-1:] = ["*", "**"] if segments[-2] == "**" else ["**"]

    *parents, last = segments
    out = []
    previous = None
    for segment in parents:
        if segment != "**":
            out.append(_segment_regex(segment) + "/")
        elif previous != "**":
            out.append("(?:.+/)?")
        previous = segment
    if last == "**":
        out.append(".+")
    elif last == "*":
        out.append("[^/]+")
    else:
        out.append(_segment_regex(last) + "(?:/.+)?")
    return re.compile("".join(out), re.DOTALL)


def _segment_regex(segment: str) -> str:
    out = []
    for token in re.findall(r"\\.|\*+|.", segment, re.DOTALL):
        if token.startswith("*"):
            out.append("[^/]*")
        elif token == "?":
            out.append("[^/]")
        else:
            out.append(re.escape(token[-1]))
    return "".join(out)
