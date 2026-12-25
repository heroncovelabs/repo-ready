"""Conventional Commits parsing and deterministic SemVer release notes.

- :func:`parse_commit` turns one commit message into a
  :class:`ConventionalCommit` (type, optional scope, ``!`` breaking marker,
  ``BREAKING CHANGE`` footer, subject).  Messages that do not follow the
  convention are still returned, with ``conventional=False``.
- :func:`next_version` computes the next SemVer version from a base version
  and a commit list.  Breaking changes bump major, ``feat`` bumps minor and
  ``fix`` bumps patch.  While the major version is ``0`` every level shifts
  down one place: a breaking change bumps minor, and features and fixes bump
  patch, so a ``0.x`` project never jumps to ``1.0.0`` on its own.
- :func:`render_release_notes` renders grouped Markdown release notes in the
  order breaking changes, features, fixes, other changes.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, Optional, Sequence, Union

__all__ = [
    "ConventionalCommit",
    "parse_commit",
    "next_version",
    "render_release_notes",
]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z]+)(?:\((?P<scope>[^()\r\n]+)\))?(?P<bang>!)?:[ \t]+(?P<subject>\S.*)$"
)
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE:[ \t]*(?P<text>.*)$", re.MULTILINE)
_BASE_RE = re.compile(r"^v?(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)$")


@dataclass(frozen=True)
class ConventionalCommit:
    """A parsed commit message.

    ``type`` is lower-cased; ``scope`` is ``None`` when absent.  For a
    non-conventional message ``type`` and ``scope`` are ``None``,
    ``breaking`` is ``False`` and ``subject`` is the first line.
    ``breaking_notes`` holds the text of each ``BREAKING CHANGE`` footer.
    """

    raw: str
    conventional: bool
    type: Optional[str]
    scope: Optional[str]
    subject: str
    breaking: bool
    body: str = ""
    breaking_notes: tuple = ()


def parse_commit(message: str) -> ConventionalCommit:
    """Parse one commit message.

    Raises ``TypeError`` when *message* is not a string and ``ValueError``
    when it is empty or whitespace only.
    """
    if not isinstance(message, str):
        raise TypeError("commit message must be a string")
    lines = message.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    header = lines[0].strip()
    if not header:
        raise ValueError("commit message is empty")
    body = "\n".join(lines[1:]).strip()

    match = _HEADER_RE.match(header)
    if match is None:
        return ConventionalCommit(
            raw=message,
            conventional=False,
            type=None,
            scope=None,
            subject=header,
            breaking=False,
            body=body,
        )

    notes = tuple(m.group("text").strip() for m in _BREAKING_FOOTER_RE.finditer(body))
    return ConventionalCommit(
        raw=message,
        conventional=True,
        type=match.group("type").lower(),
        scope=match.group("scope"),
        subject=match.group("subject").strip(),
        breaking=bool(match.group("bang")) or bool(notes),
        body=body,
        breaking_notes=notes,
    )


CommitLike = Union[str, ConventionalCommit]


def _as_commits(commits: Iterable[CommitLike]) -> list:
    result = []
    for item in commits:
        if isinstance(item, ConventionalCommit):
            result.append(item)
        else:
            result.append(parse_commit(item))
    return result


def _parse_base(base: str) -> tuple:
    if not isinstance(base, str):
        raise TypeError("base version must be a string")
    match = _BASE_RE.match(base.strip())
    if match is None:
        raise ValueError(f"invalid base version: {base!r}")
    return (int(match.group("major")), int(match.group("minor")), int(match.group("patch")))


def next_version(base: str, commits: Iterable[CommitLike]) -> str:
    """Return the next ``MAJOR.MINOR.PATCH`` version for *commits*.

    *base* is ``MAJOR.MINOR.PATCH`` with an optional leading ``v``.  Commits
    may be raw messages or :class:`ConventionalCommit` objects.  When no
    commit warrants a release the base version is returned unchanged (without
    a leading ``v``).  Raises ``TypeError``/``ValueError`` for a bad *base*.
    """
    major, minor, patch = _parse_base(base)
    parsed = _as_commits(commits)

    if any(c.breaking for c in parsed):
        level = "major"
    elif any(c.conventional and c.type == "feat" for c in parsed):
        level = "minor"
    elif any(c.conventional and c.type == "fix" for c in parsed):
        level = "patch"
    else:
        level = None

    if level is None:
        pass
    elif major == 0:
        # Pre-1.0: the breaking slot is minor, and everything else is patch.
        if level == "major":
            minor, patch = minor + 1, 0
        else:
            patch += 1
    elif level == "major":
        major, minor, patch = major + 1, 0, 0
    elif level == "minor":
        minor, patch = minor + 1, 0
    else:
        patch += 1
    return f"{major}.{minor}.{patch}"


_SECTIONS = (
    ("Breaking Changes", "breaking"),
    ("Features", "feat"),
    ("Fixes", "fix"),
    ("Other Changes", "other"),
)


def render_release_notes(version: str, commits: Iterable[CommitLike]) -> str:
    """Render Markdown release notes for *version* grouped by change kind.

    Entries keep input order within each group.  A breaking commit appears
    only under *Breaking Changes*.  Empty groups are omitted.  Non-conventional
    commits go under *Other Changes* with their first line as the entry.
    """
    if not isinstance(version, str):
        raise TypeError("version must be a string")
    groups = {key: [] for _, key in _SECTIONS}
    for commit in _as_commits(commits):
        if commit.breaking:
            key = "breaking"
        elif commit.conventional and commit.type == "feat":
            key = "feat"
        elif commit.conventional and commit.type == "fix":
            key = "fix"
        else:
            key = "other"
        entry = f"- **{commit.scope}:** {commit.subject}" if commit.scope else f"- {commit.subject}"
        groups[key].append(entry)

    lines = [f"## {version}", ""]
    for title, key in _SECTIONS:
        if not groups[key]:
            continue
        lines.append(f"### {title}")
        lines.extend(groups[key])
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"
