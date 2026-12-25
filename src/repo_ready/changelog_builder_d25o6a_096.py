"""Parse Conventional Commits and build SemVer release notes.

Pure standard library.  The three entry points are:

- :func:`parse_commit` turns one commit message into a :class:`ParsedCommit`.
  The header must look like ``type(scope)!: subject`` (scope and ``!`` are
  optional).  A ``BREAKING CHANGE:`` or ``BREAKING-CHANGE:`` footer, or the
  ``!`` marker, makes the commit breaking.  Messages whose header does not
  match are kept as non-conventional commits (``type`` is ``None``).
- :func:`next_version` computes the next ``MAJOR.MINOR.PATCH`` version from a
  base version and a commit list.  Breaking changes bump major, ``feat`` bumps
  minor and ``fix``/``perf`` bump patch.  Before 1.0.0 a breaking change bumps
  minor instead of major.  When no commit triggers a release the base version
  is returned unchanged.
- :func:`render_release_notes` renders grouped Markdown release notes with
  the sections of :data:`SECTIONS`, in that order.  Entries are sorted by
  scope then subject, so the output does not depend on commit order.

Commit lists may hold message strings or already parsed commits.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "SECTIONS",
    "ParsedCommit",
    "next_version",
    "parse_commit",
    "render_release_notes",
]

#: Release notes section titles, in render order.
SECTIONS: tuple[str, ...] = ("Breaking Changes", "Features", "Bug Fixes", "Other Changes")

_HEADER = re.compile(
    r"^(?P<type>[A-Za-z]+)(?:\((?P<scope>[^()]*[^()\s][^()]*)\))?(?P<bang>!)?: (?P<subject>\S.*)$"
)
_BREAKING_FOOTER = re.compile(r"^BREAKING[ -]CHANGE: ?(?P<text>.*)$")
_FOOTER_TOKEN = re.compile(r"^(?:[A-Za-z][\w-]*|BREAKING CHANGE)(?:: | #)")
_VERSION = re.compile(r"^(?P<prefix>v?)(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)$")

_MAJOR, _MINOR, _PATCH = 3, 2, 1
_PATCH_TYPES = frozenset({"fix", "perf"})


@dataclass(frozen=True)
class ParsedCommit:
    """One commit message split into its Conventional Commit parts.

    ``type`` and ``scope`` are ``None`` when absent; ``type`` is lower-cased.
    ``breaking_notes`` holds the text of every breaking change footer.
    """

    type: str | None
    scope: str | None
    subject: str
    breaking: bool
    breaking_notes: tuple[str, ...] = ()

    @property
    def conventional(self) -> bool:
        return self.type is not None


def parse_commit(message: str) -> ParsedCommit:
    """Parse ``message``; raise :class:`TypeError` if it is not a string and
    :class:`ValueError` if it is blank."""
    if not isinstance(message, str):
        raise TypeError("commit message must be a string")
    lines = message.strip().splitlines()
    if not lines:
        raise ValueError("commit message is blank")
    header = lines[0].strip()
    match = _HEADER.match(header)
    if match is None:
        return ParsedCommit(type=None, scope=None, subject=header, breaking=False)
    notes = _breaking_notes(lines[1:])
    scope = match.group("scope")
    return ParsedCommit(
        type=match.group("type").lower(),
        scope=scope.strip() if scope is not None else None,
        subject=match.group("subject").strip(),
        breaking=bool(match.group("bang")) or bool(notes),
        breaking_notes=notes,
    )


def _breaking_notes(body: list[str]) -> tuple[str, ...]:
    """Collect breaking change footers, joining their continuation lines."""
    notes: list[list[str]] = []
    collecting = False
    for line in body:
        footer = _BREAKING_FOOTER.match(line)
        if footer is not None:
            notes.append([footer.group("text").strip()])
            collecting = True
        elif collecting and line.strip() and not _FOOTER_TOKEN.match(line):
            notes[-1].append(line.strip())
        else:
            collecting = False
    joined = (" ".join(part for part in parts if part) for parts in notes)
    return tuple(note for note in joined if note)


def _coerce(commits: Iterable[str | ParsedCommit]) -> list[ParsedCommit]:
    return [commit if isinstance(commit, ParsedCommit) else parse_commit(commit) for commit in commits]


def _bump_level(commit: ParsedCommit) -> int:
    if commit.breaking:
        return _MAJOR
    if commit.type == "feat":
        return _MINOR
    if commit.type in _PATCH_TYPES:
        return _PATCH
    return 0


def next_version(base: str, commits: Iterable[str | ParsedCommit]) -> str:
    """Return the version after ``base`` that ``commits`` call for.

    ``base`` is ``MAJOR.MINOR.PATCH`` with an optional ``v`` prefix, which is
    kept in the result.  Raise :class:`ValueError` for any other format.
    """
    match = _VERSION.match(base.strip()) if isinstance(base, str) else None
    if match is None:
        raise ValueError(f"invalid base version: {base!r}")
    major, minor, patch = (int(match.group(part)) for part in ("major", "minor", "patch"))
    level = max((_bump_level(commit) for commit in _coerce(commits)), default=0)
    if major == 0 and level == _MAJOR:
        level = _MINOR
    if level == _MAJOR:
        major, minor, patch = major + 1, 0, 0
    elif level == _MINOR:
        minor, patch = minor + 1, 0
    elif level == _PATCH:
        patch += 1
    return f"{match.group('prefix')}{major}.{minor}.{patch}"


def _scoped(scope: str | None, text: str) -> str:
    return f"- **{scope}:** {text}" if scope else f"- {text}"


def render_release_notes(
    version: str,
    commits: Iterable[str | ParsedCommit],
    date: str | None = None,
) -> str:
    """Render Markdown release notes for ``version`` from ``commits``.

    A breaking commit is listed under "Breaking Changes" (with its footer
    notes, or its subject when it has none) and also under its type section.
    Empty sections are omitted.
    """
    sections: dict[str, list[tuple[str, str, str]]] = {title: [] for title in SECTIONS}
    for commit in _coerce(commits):
        scope = commit.scope or ""
        if commit.breaking:
            for note in commit.breaking_notes or (commit.subject,):
                sections["Breaking Changes"].append((scope, note, _scoped(commit.scope, note)))
        if commit.type == "feat":
            title, line = "Features", _scoped(commit.scope, commit.subject)
        elif commit.type == "fix":
            title, line = "Bug Fixes", _scoped(commit.scope, commit.subject)
        elif commit.type is None:
            title, line = "Other Changes", f"- {commit.subject}"
        else:
            label = f"{commit.type}({commit.scope})" if commit.scope else commit.type
            title, line = "Other Changes", f"- **{label}:** {commit.subject}"
        sections[title].append((scope, commit.subject, line))

    heading = f"## {version} ({date})" if date else f"## {version}"
    blocks = [heading]
    for title in SECTIONS:
        entries = sorted(sections[title])
        if entries:
            blocks.append(f"### {title}\n\n" + "\n".join(line for _, _, line in entries))
    if len(blocks) == 1:
        blocks.append("_No changes._")
    return "\n\n".join(blocks) + "\n"
