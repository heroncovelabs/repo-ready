"""Audit how well a GitHub ``CODEOWNERS`` file covers a list of repository files.

Parsing, pattern matching and owner validation are those of
:mod:`repo_ready.codeowners`: comments are skipped, patterns may be anchored,
unanchored, directory prefixes or globs, and the last matching rule wins.  A
line with an invalid owner handle is ignored when resolving, and a winning rule
without owners leaves the file unowned.

A rule is *dead* (shadowed) when later valid rules override it: either they
together match every path it could ever match, whatever files are listed, or it
matches listed files and loses every one of them.  A rule whose pattern cannot
match any path is not reported.
"""

from __future__ import annotations

from collections import Counter, deque
from collections.abc import Iterable
from dataclasses import dataclass

from .codeowners import CodeownersRule, is_valid_owner, parse_codeowners
from .models import repo_path

__all__ = [
    "CodeownersRule",
    "CoverageReport",
    "DeadRule",
    "InvalidOwner",
    "audit_coverage",
    "is_valid_owner",
    "parse_codeowners",
]


@dataclass(frozen=True)
class InvalidOwner:
    """A malformed owner handle and the 1-based line it appears on."""

    line: int
    owner: str


@dataclass(frozen=True)
class DeadRule:
    """A shadowed rule; ``shadowed_by`` lists the overriding line numbers."""

    line: int
    pattern: str
    shadowed_by: tuple[int, ...]


@dataclass(frozen=True)
class CoverageReport:
    """Result of :func:`audit_coverage`.

    ``owners`` holds ``(path, owners)`` pairs sorted by path, and
    ``file_counts`` holds ``(owner, files)`` pairs sorted by owner.  A file with
    several owners counts once for each of them.  ``coverage_percent`` is the
    share of owned files rounded to two decimals, ``100.0`` for no files.
    """

    owners: tuple[tuple[str, tuple[str, ...]], ...]
    unowned: tuple[str, ...]
    dead_rules: tuple[DeadRule, ...]
    invalid_owners: tuple[InvalidOwner, ...]
    file_counts: tuple[tuple[str, int], ...]
    coverage_percent: float


def audit_coverage(content: str, files: Iterable[str]) -> CoverageReport:
    """Audit ``CODEOWNERS`` text against repository-relative ``files``.

    Paths are normalized and de-duplicated.  Raises ``TypeError`` when ``files``
    is a single string and ``ValueError`` for a path that is absolute or leaves
    the repository.
    """
    if isinstance(files, str):
        raise TypeError("files must be an iterable of paths, not a single string")
    paths = sorted({repo_path(path) for path in files})
    rules = parse_codeowners(content)
    valid = tuple(rule for rule in rules if not rule.invalid_owners)

    matches = {path: tuple(rule for rule in valid if rule.matches(path)) for path in paths}
    owners = tuple(
        (path, found[-1].owners if found else ()) for path, found in matches.items()
    )
    unowned = tuple(path for path, names in owners if not names)
    counts = Counter(name for _, names in owners for name in set(names))
    percent = round(100 * (len(paths) - len(unowned)) / len(paths), 2) if paths else 100.0

    return CoverageReport(
        owners=owners,
        unowned=unowned,
        dead_rules=_dead_rules(valid, matches),
        invalid_owners=tuple(
            InvalidOwner(rule.line, owner)
            for rule in rules
            for owner in rule.invalid_owners
        ),
        file_counts=tuple(sorted(counts.items())),
        coverage_percent=percent,
    )


def _dead_rules(
    rules: tuple[CodeownersRule, ...],
    matches: dict[str, tuple[CodeownersRule, ...]],
) -> tuple[DeadRule, ...]:
    """Return the shadowed rules among the valid ``rules``, in file order."""
    globs = [_Glob(rule.pattern) for rule in rules]
    dead = []
    for index, rule in enumerate(rules):
        matched = [found for found in matches.values() if rule in found]
        if any(found[-1] == rule for found in matched):
            continue
        shadowed_by = {found[-1].line for found in matched}
        shadowed_by.update(rules[i].line for i in _covering(globs, index))
        if shadowed_by:
            dead.append(DeadRule(rule.line, rule.pattern, tuple(sorted(shadowed_by))))
    return tuple(dead)


def _covering(globs: list[_Glob], index: int) -> list[int]:
    """Return indexes of later globs that together cover ``globs[index]``.

    The result has no redundant member, preferring rules later in the file.  It
    is empty when the glob is not covered or cannot match any path.
    """
    target = globs[index]
    cover = list(range(index + 1, len(globs)))
    if not cover or not _has_path(target, []):
        return []
    if _has_path(target, [globs[i] for i in cover]):
        return []
    for candidate in tuple(cover):
        rest = [i for i in cover if i != candidate]
        if not _has_path(target, [globs[i] for i in rest]):
            cover = rest
    return cover


# A matcher position is (token index, inside a "**/" run); a glob state is the
# set of live positions plus whether a parent directory has already matched.
_State = tuple[frozenset[tuple[int, bool]], bool]


class _Glob:
    """Incremental form of :meth:`CodeownersRule.matches`, fed one character at a time.

    This allows searching all possible paths, not only the listed ones.
    """

    def __init__(self, pattern: str) -> None:
        body = pattern[1:] if pattern.startswith("\\#") else pattern
        self.dir_only = body.endswith("/")
        body = body.strip("/") if self.dir_only else body.lstrip("/")
        # "dir/*" owns direct children only, never what lies beneath them.
        self.shallow = not self.dir_only and (body == "*" or body.endswith("/*"))
        self.literals: set[str] = set()
        self.tokens: list[str] = []
        anchored = pattern.startswith("/") or "/" in body
        if not anchored:
            self.tokens.append("dirs")
        i = 0
        while i < len(body):
            if body.startswith("**/", i) and (i == 0 or body[i - 1] == "/"):
                self.tokens.append("dirs")
                i += 3
            elif body.startswith("**", i) and i + 2 == len(body) and body[i - 1 : i] == "/":
                self.tokens.append("all")
                i += 2
            elif body[i] in "*?":
                self.tokens.append(body[i])
                i += 1
            else:
                self.tokens.append(body[i])
                self.literals.add(body[i])
                i += 1
        positions = self._closure({(0, False)}) if body else frozenset()
        self.start: _State = (positions, False)

    def _closure(self, positions: set[tuple[int, bool]]) -> frozenset[tuple[int, bool]]:
        """Add the positions reachable by letting wildcards match nothing."""
        pending = list(positions)
        while pending:
            i, inside = pending.pop()
            if not inside and i < len(self.tokens) and self.tokens[i] in ("*", "all", "dirs"):
                following = (i + 1, False)
                if following not in positions:
                    positions.add(following)
                    pending.append(following)
        return frozenset(positions)

    def step(self, state: _State, char: str) -> _State:
        positions, matched = state
        end = (len(self.tokens), False)
        if matched or (char == "/" and not self.shallow and end in positions):
            return (frozenset(), True)
        reached = set()
        for i, _ in positions:
            if i == len(self.tokens):
                continue
            token = self.tokens[i]
            if token == "dirs":
                reached.add((i, True))
                if char == "/":
                    reached.add((i + 1, False))
            elif token == "all":
                reached.add((i, False))
            elif token == "*":
                if char != "/":
                    reached.add((i, False))
            elif char == token or (token == "?" and char != "/"):
                reached.add((i + 1, False))
        return (self._closure(reached), False)

    def accepts(self, state: _State) -> bool:
        """Return ``True`` when a path ending in ``state`` matches."""
        positions, matched = state
        return matched or (not self.dir_only and (len(self.tokens), False) in positions)


def _has_path(target: _Glob, others: list[_Glob]) -> bool:
    """Return ``True`` if some path matches ``target`` and none of ``others``.

    Breadth-first search over normalized repository paths.  Characters that no
    pattern names are interchangeable, so one stand-in represents them all.
    """
    literals = target.literals.union(*(glob.literals for glob in others))
    other = next(c for c in map(chr, range(ord("a"), 0x3000)) if c not in literals)
    # repo_path turns "\" into "/", so a normalized path never contains one.
    alphabet = sorted((literals | {".", "/", other}) - {"\\"})

    # ``segment`` is "", ".", ".." or "name": the first three cannot end a segment.
    start = ("", target.start, tuple(glob.start for glob in others))
    seen = {start}
    queue = deque([start])
    while queue:
        segment, own, rest = queue.popleft()
        for char in alphabet:
            if char == "/":
                if segment != "name":
                    continue
                following = ""
            elif char == "." and segment in ("", "."):
                following = segment + "."
            else:
                following = "name"
            own_next = target.step(own, char)
            if not own_next[0] and not own_next[1]:
                continue
            rest_next = tuple(glob.step(state, char) for glob, state in zip(others, rest))
            # A matched parent directory covers every longer path too.
            if any(matched for _, matched in rest_next):
                continue
            if (
                following == "name"
                and target.accepts(own_next)
                and not any(g.accepts(s) for g, s in zip(others, rest_next))
            ):
                return True
            node = (following, own_next, rest_next)
            if node not in seen:
                seen.add(node)
                queue.append(node)
    return False
