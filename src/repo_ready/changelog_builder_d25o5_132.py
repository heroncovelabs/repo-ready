"""Conventional Commits parsing, SemVer next-version and release-note rendering.

- :func:`parse_commit` splits a commit message into type, optional scope,
  the ``!`` breaking marker, footers (including ``BREAKING CHANGE``) and the
  subject.  Messages that do not follow the Conventional Commits header
  format are returned with ``conventional=False`` instead of being rejected.
- :func:`next_version` computes the next ``MAJOR.MINOR.PATCH`` version from a
  base version and a list of commit messages.  While the major version is
  ``0`` (pre-1.0), breaking changes bump the minor version and never the
  major version.
- :func:`render_release_notes` renders grouped Markdown release notes in a
  fixed order: breaking changes, features, fixes, other changes.

All functions are pure and deterministic: the same inputs always produce the
same output, and no dates or clocks are involved.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, List, Optional, Tuple

__all__ = [
    "ConventionalCommit",
    "parse_commit",
    "parse_version",
    "next_version",
    "render_release_notes",
]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z]+)"
    r"(?:\((?P<scope>[^()\n]+)\))?"
    r"(?P<breaking>!)?"
    r":[ \t]+(?P<subject>\S.*)$"
)
_FOOTER_RE = re.compile(
    r"^(?P<token>BREAKING[ -]CHANGE|[A-Za-z][A-Za-z0-9-]*)"
    r"(?::[ \t]|[ \t]#)(?P<value>.*)$"
)
_VERSION_RE = re.compile(r"^v?(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)$")


@dataclass(frozen=True)
class ConventionalCommit:
    """A parsed commit message.

    For non-conventional messages ``type``, ``scope`` and ``body`` are empty,
    ``breaking`` is ``False`` and ``subject`` is the first line of the message.
    """

    raw: str
    conventional: bool
    type: Optional[str]
    scope: Optional[str]
    subject: str
    breaking: bool
    body: str
    footers: Tuple[Tuple[str, str], ...]


def parse_commit(message: str) -> ConventionalCommit:
    """Parse a single commit message.

    Raises:
        TypeError: if ``message`` is not a ``str``.
    """
    if not isinstance(message, str):
        raise TypeError("commit message must be a str")

    text = message.replace("\r\n", "\n").replace("\r", "\n").strip("\n")
    lines = text.split("\n")
    first = lines[0].strip()
    match = _HEADER_RE.match(first)
    if match is None:
        return ConventionalCommit(
            raw=message,
            conventional=False,
            type=None,
            scope=None,
            subject=first,
            breaking=False,
            body="",
            footers=(),
        )

    rest = lines[1:]
    footers: List[Tuple[str, str]] = []
    for line in rest:
        footer = _FOOTER_RE.match(line.rstrip())
        if footer is not None:
            footers.append((footer.group("token"), footer.group("value").strip()))
    body = "\n".join(rest).strip("\n")

    breaking = bool(match.group("breaking")) or any(
        token in ("BREAKING CHANGE", "BREAKING-CHANGE") for token, _ in footers
    )
    return ConventionalCommit(
        raw=message,
        conventional=True,
        type=match.group("type").lower(),
        scope=match.group("scope"),
        subject=match.group("subject").strip(),
        breaking=breaking,
        body=body,
        footers=tuple(footers),
    )


def parse_version(version: str) -> Tuple[int, int, int]:
    """Parse ``MAJOR.MINOR.PATCH`` (optionally prefixed with ``v``).

    Raises:
        TypeError: if ``version`` is not a ``str``.
        ValueError: if ``version`` is not a plain SemVer core version.
    """
    if not isinstance(version, str):
        raise TypeError("version must be a str")
    match = _VERSION_RE.match(version.strip())
    if match is None:
        raise ValueError(f"invalid semantic version: {version!r}")
    return int(match.group("major")), int(match.group("minor")), int(match.group("patch"))


def _as_messages(messages: Iterable[str]) -> List[str]:
    if isinstance(messages, str):
        raise TypeError("messages must be an iterable of str, not a single str")
    return list(messages)


def next_version(base: str, messages: Iterable[str]) -> str:
    """Return the next version for ``base`` given commit ``messages``.

    Rules:
    - a breaking change bumps the major version, or the minor version while
      the major version is ``0`` (pre-1.0);
    - a ``feat`` commit bumps the minor version (resets patch);
    - a ``fix`` commit bumps the patch version;
    - anything else (other types, non-conventional messages) does not bump.

    When nothing bumps the version, the normalized base is returned.
    """
    major, minor, patch = parse_version(base)
    commits = [parse_commit(m) for m in _as_messages(messages)]

    if any(c.breaking for c in commits):
        if major == 0:
            minor, patch = minor + 1, 0
        else:
            major, minor, patch = major + 1, 0, 0
    elif any(c.type == "feat" for c in commits):
        minor, patch = minor + 1, 0
    elif any(c.type == "fix" for c in commits):
        patch += 1

    return f"{major}.{minor}.{patch}"


def _entry(commit: ConventionalCommit) -> str:
    if commit.scope:
        return f"- **{commit.scope}:** {commit.subject}"
    return f"- {commit.subject}"


def render_release_notes(version: str, messages: Iterable[str]) -> str:
    """Render Markdown release notes for ``version`` from commit ``messages``.

    Sections appear in the order *Breaking changes*, *Features*, *Fixes*,
    *Other changes*; empty sections are omitted.  Commits keep their input
    order within a section.  Commits without a subject are skipped.
    """
    major, minor, patch = parse_version(version)
    commits = [parse_commit(m) for m in _as_messages(messages)]
    commits = [c for c in commits if c.subject]

    breaking = [c for c in commits if c.breaking]
    features = [c for c in commits if not c.breaking and c.type == "feat"]
    fixes = [c for c in commits if not c.breaking and c.type == "fix"]
    other = [c for c in commits if not c.breaking and c.type not in ("feat", "fix")]

    sections = [
        ("Breaking changes", breaking),
        ("Features", features),
        ("Fixes", fixes),
        ("Other changes", other),
    ]

    lines = [f"## [{major}.{minor}.{patch}]", ""]
    if not any(items for _, items in sections):
        lines.append("_No notable changes._")
        lines.append("")
    for title, items in sections:
        if not items:
            continue
        lines.append(f"### {title}")
        lines.append("")
        lines.extend(_entry(c) for c in items)
        lines.append("")
    return "\n".join(lines).rstrip("\n") + "\n"
