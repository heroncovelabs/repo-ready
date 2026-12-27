"""Conventional Commits parser and deterministic SemVer release builder.

The module is pure: it never touches git or the clock.  Given commit
messages and a base version it produces:

- :func:`parse_commit` - a :class:`ParsedCommit` with ``type``, ``scope``,
  ``breaking`` (``!`` marker or ``BREAKING CHANGE`` footer), ``description``,
  ``body`` and ``footers``.  Messages that do not follow the convention are
  still returned, with ``conventional=False`` and ``type=None``.
- :func:`bump_level` / :func:`next_version` - the SemVer bump implied by a
  commit list.

Bump rules (``MAJOR.MINOR.PATCH`` base, leading ``v`` accepted):

- breaking change: ``major`` bump when ``MAJOR >= 1``;
- for ``0.x`` versions a breaking change bumps ``minor`` instead and resets
  ``patch`` (the pre-1.0 convention: the public API is not yet stable);
- ``feat``: ``minor`` bump (also in ``0.x``);
- ``fix`` and ``perf``: ``patch`` bump;
- any other type, or a non-conventional message, does not bump the version.

When no commit implies a bump, :func:`next_version` returns the base version
unchanged.  Pre-release or build-metadata base versions are rejected with
``ValueError`` so that the result is always a plain ``MAJOR.MINOR.PATCH``.

:func:`render_release_notes` renders grouped Markdown with the sections
*Breaking Changes*, *Features*, *Fixes* and *Other Changes* (empty sections
are omitted).  Each commit appears in exactly one section (the first that
applies), and entries keep the order of the input list, so the same inputs
always produce byte-identical output.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterable, Optional, Sequence, Union

__all__ = [
    "ParsedCommit",
    "parse_commit",
    "parse_commits",
    "bump_level",
    "next_version",
    "render_release_notes",
    "build_release",
]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z]+)"
    r"(?:\((?P<scope>[^()\r\n]*)\))?"
    r"(?P<bang>!)?"
    r": (?P<description>\S.*)$"
)
_FOOTER_RE = re.compile(
    r"^(?P<token>BREAKING[ -]CHANGE|[A-Za-z][A-Za-z0-9-]*)"
    r"(?::[ \t]+| #)(?P<value>.*)$"
)
_SEMVER_RE = re.compile(
    r"^v?(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)$"
)

_LEVELS = {"patch": 1, "minor": 2, "major": 3}


@dataclass(frozen=True)
class ParsedCommit:
    """A parsed commit message.

    ``type`` and ``scope`` are lower-cased type / verbatim scope (``None``
    when absent).  ``breaking_note`` is the text of the ``BREAKING CHANGE``
    footer when present.  ``raw`` is the original message.
    """

    raw: str
    subject: str
    conventional: bool
    type: Optional[str] = None
    scope: Optional[str] = None
    description: str = ""
    breaking: bool = False
    breaking_note: Optional[str] = None
    body: str = ""
    footers: tuple[tuple[str, str], ...] = field(default_factory=tuple)


def _split_footers(paragraphs: list[list[str]]) -> tuple[list[list[str]], list[tuple[str, str]]]:
    """Split trailing footer paragraph off the body paragraphs."""
    if not paragraphs:
        return paragraphs, []
    last = paragraphs[-1]
    if not _FOOTER_RE.match(last[0]):
        return paragraphs, []
    footers: list[tuple[str, str]] = []
    for line in last:
        match = _FOOTER_RE.match(line)
        if match:
            footers.append((match.group("token"), match.group("value").strip()))
        elif footers and line[:1] in (" ", "\t"):
            token, value = footers[-1]
            footers[-1] = (token, f"{value}\n{line.strip()}".strip())
        else:
            # Not a footer paragraph: it is ordinary body text.
            return paragraphs, []
    return paragraphs[:-1], footers


def parse_commit(message: str) -> ParsedCommit:
    """Parse one commit message.

    Raises ``ValueError`` for a blank message.  A message whose first line
    is not ``type(scope)!: description`` is returned as a non-conventional
    commit whose ``subject`` is the first line.
    """
    if not isinstance(message, str):
        raise TypeError("commit message must be a string")
    text = message.replace("\r\n", "\n").replace("\r", "\n").strip("\n")
    if not text.strip():
        raise ValueError("commit message is empty")

    lines = text.split("\n")
    subject = lines[0].strip()
    header = _HEADER_RE.match(subject)
    if header is None:
        return ParsedCommit(raw=message, subject=subject, conventional=False)

    # Group the remaining lines into blank-line separated paragraphs.
    paragraphs: list[list[str]] = []
    current: list[str] = []
    for line in lines[1:]:
        if line.strip():
            current.append(line.rstrip())
        elif current:
            paragraphs.append(current)
            current = []
    if current:
        paragraphs.append(current)

    body_paragraphs, footers = _split_footers(paragraphs)
    body = "\n\n".join("\n".join(p) for p in body_paragraphs).strip()

    breaking_note = None
    for token, value in footers:
        if token in ("BREAKING CHANGE", "BREAKING-CHANGE"):
            breaking_note = value
            break

    scope = header.group("scope")
    if scope is not None:
        scope = scope.strip() or None
    return ParsedCommit(
        raw=message,
        subject=subject,
        conventional=True,
        type=header.group("type").lower(),
        scope=scope,
        description=header.group("description").strip(),
        breaking=bool(header.group("bang")) or breaking_note is not None,
        breaking_note=breaking_note,
        body=body,
        footers=tuple(footers),
    )


def parse_commits(messages: Iterable[str]) -> list[ParsedCommit]:
    """Parse several commit messages, preserving their order."""
    return [parse_commit(message) for message in messages]


CommitLike = Union[str, ParsedCommit]


def _as_parsed(commits: Iterable[CommitLike]) -> list[ParsedCommit]:
    return [c if isinstance(c, ParsedCommit) else parse_commit(c) for c in commits]


def _parse_base(version: str) -> tuple[int, int, int]:
    match = _SEMVER_RE.match(version.strip()) if isinstance(version, str) else None
    if match is None:
        raise ValueError(f"base version must be MAJOR.MINOR.PATCH, got {version!r}")
    return int(match.group("major")), int(match.group("minor")), int(match.group("patch"))


def _commit_level(commit: ParsedCommit, major: int) -> Optional[str]:
    if not commit.conventional:
        return None
    if commit.breaking:
        return "major" if major >= 1 else "minor"
    if commit.type == "feat":
        return "minor"
    if commit.type in ("fix", "perf"):
        return "patch"
    return None


def bump_level(commits: Iterable[CommitLike], base_major: int = 1) -> Optional[str]:
    """Return the highest bump (``"major"``, ``"minor"``, ``"patch"``) or ``None``.

    ``base_major`` selects the 0.x rules when it is ``0``.  The default of
    ``1`` applies the post-1.0 rules.  Prefer :func:`next_version`, which
    reads the major number from the base version itself.
    """
    best: Optional[str] = None
    for commit in _as_parsed(commits):
        level = _commit_level(commit, base_major)
        if level is not None and (best is None or _LEVELS[level] > _LEVELS[best]):
            best = level
    return best


def next_version(base: str, commits: Iterable[CommitLike]) -> str:
    """Compute the next ``MAJOR.MINOR.PATCH`` version for ``commits``.

    Returns ``base`` (normalised without a leading ``v``) when no commit
    implies a bump.
    """
    major, minor, patch = _parse_base(base)
    level = bump_level(commits, base_major=major)
    if level == "major":
        return f"{major + 1}.0.0"
    if level == "minor":
        return f"{major}.{minor + 1}.0"
    if level == "patch":
        return f"{major}.{minor}.{patch + 1}"
    return f"{major}.{minor}.{patch}"


def _entry(commit: ParsedCommit) -> str:
    if not commit.conventional:
        return f"- {commit.subject}"
    text = commit.description
    if commit.scope:
        text = f"**{commit.scope}:** {text}"
    if commit.breaking_note:
        text = f"{text} (BREAKING: {commit.breaking_note})"
    return f"- {text}"


def render_release_notes(
    version: str,
    commits: Iterable[CommitLike],
    date: Optional[str] = None,
) -> str:
    """Render Markdown release notes for ``version``.

    The heading is ``## [version] - date`` when ``date`` is given, otherwise
    ``## [version]``.  Sections appear in the order Breaking Changes,
    Features, Fixes, Other Changes; empty sections are omitted.
    """
    parsed = _as_parsed(commits)
    groups: dict[str, list[str]] = {
        "Breaking Changes": [],
        "Features": [],
        "Fixes": [],
        "Other Changes": [],
    }
    for commit in parsed:
        if commit.conventional and commit.breaking:
            section = "Breaking Changes"
        elif commit.conventional and commit.type == "feat":
            section = "Features"
        elif commit.conventional and commit.type in ("fix", "perf"):
            section = "Fixes"
        else:
            section = "Other Changes"
        groups[section].append(_entry(commit))

    heading = f"## [{version}]" + (f" - {date}" if date else "")
    out = [heading, ""]
    for title, entries in groups.items():
        if not entries:
            continue
        out.append(f"### {title}")
        out.append("")
        out.extend(entries)
        out.append("")
    return "\n".join(out).rstrip("\n") + "\n"


def build_release(
    base: str,
    messages: Sequence[str],
    date: Optional[str] = None,
) -> tuple[str, str]:
    """Return ``(next_version, release_notes_markdown)`` for raw messages."""
    commits = parse_commits(messages)
    version = next_version(base, commits)
    return version, render_release_notes(version, commits, date=date)
