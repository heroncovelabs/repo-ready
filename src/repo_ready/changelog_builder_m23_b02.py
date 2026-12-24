"""Conventional Commits parsing and deterministic SemVer release notes.

- :func:`parse_commit` turns one commit message into a
  :class:`ConventionalCommit` (type, optional scope, ``!`` breaking marker,
  ``BREAKING CHANGE`` footer, subject).  Messages that do not follow the
  convention are returned with ``conventional=False`` and ``type=None``.
- :func:`next_version` computes the next ``MAJOR.MINOR.PATCH`` from a base
  version and a commit list.  While the major version is ``0`` (pre-1.0),
  breaking changes bump the minor version and everything else bumps the patch
  version.
- :func:`render_release_notes` renders grouped Markdown release notes in the
  fixed order: breaking changes, features, fixes, other changes.  Output does
  not depend on the order of the input commits.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, List, Optional, Tuple, Union

__all__ = [
    "ConventionalCommit",
    "parse_commit",
    "parse_commits",
    "next_version",
    "render_release_notes",
]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z]+)(?:\((?P<scope>[^()\r\n]+)\))?(?P<bang>!)?:[ \t]+"
    r"(?P<subject>\S.*?)[ \t]*$"
)
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE:[ \t]*(?P<text>.*)$")
_FOOTER_TOKEN_RE = re.compile(r"^[A-Za-z][A-Za-z-]*(?::[ \t]|[ \t]#)")
_VERSION_RE = re.compile(
    r"^v?(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)$"
)


@dataclass(frozen=True)
class ConventionalCommit:
    """A parsed commit message.

    ``type`` is lower-cased.  ``scope`` is ``None`` when absent.
    ``breaking`` is true for a ``!`` marker or a ``BREAKING CHANGE`` footer;
    ``breaking_description`` holds the footer text (``None`` without footer).
    For non-conventional messages ``type`` and ``scope`` are ``None``,
    ``subject`` is the first line and ``body`` is the remaining text.
    """

    type: Optional[str]
    scope: Optional[str]
    subject: str
    breaking: bool
    breaking_description: Optional[str]
    body: str
    conventional: bool
    raw: str


def parse_commit(message: str) -> ConventionalCommit:
    """Parse one commit message.  Raises ``TypeError`` for non-strings."""
    if not isinstance(message, str):
        raise TypeError("commit message must be a str")
    lines = message.splitlines()
    header = lines[0].strip() if lines else ""
    rest = lines[1:]
    body = "\n".join(rest).strip()

    match = _HEADER_RE.match(header)
    if match is None:
        return ConventionalCommit(
            type=None,
            scope=None,
            subject=header,
            breaking=False,
            breaking_description=None,
            body=body,
            conventional=False,
            raw=message,
        )

    footer = _breaking_footer(rest)
    bang = match.group("bang") is not None
    scope = match.group("scope")
    return ConventionalCommit(
        type=match.group("type").lower(),
        scope=scope.strip() if scope is not None else None,
        subject=match.group("subject"),
        breaking=bang or footer is not None,
        breaking_description=footer,
        body=body,
        conventional=True,
        raw=message,
    )


def _breaking_footer(lines: List[str]) -> Optional[str]:
    """Return the ``BREAKING CHANGE`` footer text, or ``None`` if absent."""
    for index, line in enumerate(lines):
        match = _BREAKING_FOOTER_RE.match(line)
        if match is None:
            continue
        parts = [match.group("text").strip()]
        for continuation in lines[index + 1 :]:
            if _FOOTER_TOKEN_RE.match(continuation) or _BREAKING_FOOTER_RE.match(
                continuation
            ):
                break
            parts.append(continuation.strip())
        return "\n".join(parts).strip()
    return None


def parse_commits(messages: Iterable[str]) -> List[ConventionalCommit]:
    """Parse several commit messages, preserving their order."""
    return [parse_commit(message) for message in messages]


def _coerce(
    commits: Iterable[Union[str, ConventionalCommit]],
) -> List[ConventionalCommit]:
    return [
        c if isinstance(c, ConventionalCommit) else parse_commit(c) for c in commits
    ]


def _parse_version(version: str) -> Tuple[int, int, int]:
    match = _VERSION_RE.match(version.strip() if isinstance(version, str) else "")
    if match is None:
        raise ValueError(f"invalid base version: {version!r}")
    return (
        int(match.group("major")),
        int(match.group("minor")),
        int(match.group("patch")),
    )


def next_version(
    base: str, commits: Iterable[Union[str, ConventionalCommit]]
) -> str:
    """Return the next version for ``base`` given ``commits``.

    - No commits: ``base`` is returned unchanged (without a leading ``v``).
    - Major ``>= 1``: breaking -> major, ``feat`` -> minor, else -> patch.
    - Major ``0`` (pre-1.0): breaking -> minor, else -> patch.

    Raises ``ValueError`` if ``base`` is not ``MAJOR.MINOR.PATCH``.
    """
    major, minor, patch = _parse_version(base)
    items = _coerce(commits)
    if not items:
        return f"{major}.{minor}.{patch}"

    breaking = any(c.breaking for c in items)
    if major == 0:
        if breaking:
            minor, patch = minor + 1, 0
        else:
            patch += 1
    elif breaking:
        major, minor, patch = major + 1, 0, 0
    elif any(c.type == "feat" for c in items):
        minor, patch = minor + 1, 0
    else:
        patch += 1
    return f"{major}.{minor}.{patch}"


def _entry(commit: ConventionalCommit) -> str:
    if commit.scope:
        return f"- **{commit.scope}:** {commit.subject}"
    return f"- {commit.subject}"


def render_release_notes(
    version: str, commits: Iterable[Union[str, ConventionalCommit]]
) -> str:
    """Render Markdown release notes for ``version`` grouped by change kind.

    Sections appear in this order: Breaking Changes, Features, Fixes, Other
    Changes.  Empty sections are omitted.  Entries in each section are sorted
    by scope then subject, so the output is independent of input order.
    """
    items = _coerce(commits)
    groups = {"breaking": [], "feat": [], "fix": [], "other": []}
    for commit in items:
        if commit.breaking:
            groups["breaking"].append(commit)
        elif commit.type == "feat":
            groups["feat"].append(commit)
        elif commit.type == "fix":
            groups["fix"].append(commit)
        else:
            groups["other"].append(commit)

    sections = (
        ("breaking", "Breaking Changes"),
        ("feat", "Features"),
        ("fix", "Fixes"),
        ("other", "Other Changes"),
    )
    lines = [f"## {version}", ""]
    if not items:
        lines.append("_No changes._")
        return "\n".join(lines) + "\n"

    for key, title in sections:
        entries = sorted(groups[key], key=lambda c: (c.scope or "", c.subject))
        if not entries:
            continue
        lines.append(f"### {title}")
        lines.append("")
        lines.extend(_entry(c) for c in entries)
        lines.append("")
    return "\n".join(lines).rstrip("\n") + "\n"
