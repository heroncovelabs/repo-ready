"""Deterministic CODEOWNERS parsing and ownership lookup.

Implements the subset of GitHub's CODEOWNERS semantics needed to answer "who
owns this file?" without any network access:

* blank lines and ``#`` comments are ignored; a token starting with ``#``
  after the pattern begins an inline comment;
* each remaining line is ``<pattern> [owner ...]`` where owners are
  ``@user``, ``@org/team`` or e-mail addresses;
* patterns follow gitignore-style globbing: ``*`` and ``?`` never cross ``/``,
  ``**`` spans directories, a leading ``/`` or an inner ``/`` anchors the
  pattern to the repository root, a trailing ``/`` matches directories only,
  and a pattern matching a directory also matches everything beneath it
  (except a trailing ``/*``, which GitHub limits to direct children);
* the **last** matching rule wins, and a matching rule with no owners makes
  the path unowned.

Lines GitHub would reject (negation with ``!``, character ranges with ``[ ]``,
invalid owners) are skipped rather than raised, mirroring GitHub, which
ignores invalid lines.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

from .models import repo_path

_BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"
_TOKEN_RE = re.compile(r"(?:\\.|\S)+")
_OWNER_RE = re.compile(
    r"@[A-Za-z0-9](?:[A-Za-z0-9-]*[A-Za-z0-9])?(?:/[A-Za-z0-9._-]+)?"
    r"|[^@\s/]+@[^@\s/]+\.[^@\s/]+"
)


@dataclass(frozen=True)
class CodeownersRule:
    """One parsed CODEOWNERS line.

    ``pattern`` is the raw glob, ``owners`` the owners in file order (possibly
    empty, meaning "explicitly unowned") and ``line`` the 1-based source line.
    Raises ``ValueError`` when ``pattern`` uses syntax GitHub does not support.
    """

    pattern: str
    owners: tuple[str, ...] = ()
    line: int = 0
    _regex: re.Pattern[str] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "owners", tuple(self.owners))
        object.__setattr__(self, "_regex", _compile_pattern(self.pattern))

    def matches(self, relpath: str) -> bool:
        """Return whether this rule applies to the repo-relative ``relpath``."""
        normalized = _normalize_path(relpath)
        return normalized is not None and self._regex.fullmatch(normalized) is not None


def parse_codeowners(text: str) -> tuple[CodeownersRule, ...]:
    """Parse CODEOWNERS ``text`` into rules, preserving file order.

    Blank lines, comments and invalid lines are skipped, so malformed input
    yields fewer rules instead of an exception.  Raises ``TypeError`` only
    when ``text`` is not a string.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a string")

    rules: list[CodeownersRule] = []
    for number, raw in enumerate(text.removeprefix(_BOM).splitlines(), start=1):
        tokens = _TOKEN_RE.findall(raw)
        if not tokens or tokens[0].startswith("#"):
            continue
        pattern, rest = tokens[0], tokens[1:]
        owners: list[str] = []
        for token in rest:
            if token.startswith("#"):
                break
            owners.append(token)
        if not all(_OWNER_RE.fullmatch(owner) for owner in owners):
            continue
        try:
            rules.append(CodeownersRule(pattern, tuple(owners), number))
        except ValueError:
            continue
    return tuple(rules)


def match_owners(rules: Iterable[CodeownersRule], relpath: str) -> tuple[str, ...]:
    """Return the owners of ``relpath`` using last-match-wins semantics.

    Returns an empty tuple when no rule matches, when the last matching rule
    lists no owners, or when ``relpath`` is not a safe repo-relative path.
    """
    normalized = _normalize_path(relpath)
    if normalized is None:
        return ()
    owners: tuple[str, ...] = ()
    for rule in rules:
        if rule._regex.fullmatch(normalized) is not None:
            owners = rule.owners
    return owners


def find_unowned_files(
    rules: Iterable[CodeownersRule], repo_files: Iterable[str]
) -> tuple[str, ...]:
    """Return sorted, de-duplicated repo-relative paths that have no owner.

    Paths are normalized to POSIX form; non-string entries and paths that are
    absolute or escape the repository are ignored.
    """
    if isinstance(repo_files, str):
        repo_files = (repo_files,)
    rule_list: Sequence[CodeownersRule] = tuple(rules)
    unowned: set[str] = set()
    for path in repo_files:
        normalized = _normalize_path(path)
        if normalized is not None and not match_owners(rule_list, normalized):
            unowned.add(normalized)
    return tuple(sorted(unowned))


def _normalize_path(path: object) -> str | None:
    """Return ``path`` as a safe repo-relative POSIX path, or ``None``."""
    if not isinstance(path, str) or not path.strip():
        return None
    try:
        normalized = repo_path(path)
    except ValueError:
        return None
    return None if normalized in ("", ".") else normalized


def _compile_pattern(pattern: str) -> re.Pattern[str]:
    """Translate a CODEOWNERS glob into an anchored regular expression."""
    if not isinstance(pattern, str):
        raise ValueError("pattern must be a string")
    if pattern.startswith("!") or re.search(r"(?<!\\)[\[\]]", pattern):
        raise ValueError("negation and character ranges are not supported")

    dir_only = pattern.endswith("/")
    segments = [segment for segment in pattern.split("/") if segment]
    if not segments:
        raise ValueError("pattern must name at least one path component")
    anchored = pattern.startswith("/") or len(segments) > 1

    parts: list[str] = [] if anchored else ["(?:.*/)?"]
    for index, segment in enumerate(segments):
        last = index == len(segments) - 1
        if segment == "**":
            parts.append(".*" if last else "(?:.*/)?")
            continue
        parts.append(_translate_segment(segment))
        if not last:
            parts.append("/")
    if dir_only:
        parts.append("/.*")
    elif not (len(segments) > 1 and segments[-1] == "*"):
        # A matched directory owns everything beneath it, except that GitHub
        # limits a trailing ``/*`` to the directory's direct children.
        parts.append("(?:/.*)?")
    return re.compile("".join(parts), re.DOTALL)


def _translate_segment(segment: str) -> str:
    """Translate one ``/``-free glob segment into a regular expression."""
    out: list[str] = []
    index = 0
    while index < len(segment):
        char = segment[index]
        if char == "\\" and index + 1 < len(segment):
            out.append(re.escape(segment[index + 1]))
            index += 2
            continue
        if char == "*":
            out.append("[^/]*")
        elif char == "?":
            out.append("[^/]")
        else:
            out.append(re.escape(char))
        index += 1
    return "".join(out)
