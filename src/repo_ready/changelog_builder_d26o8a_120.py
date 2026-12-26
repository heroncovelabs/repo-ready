"""Conventional Commits parsing and deterministic SemVer release notes.

- :func:`parse_commit` splits one commit message into its Conventional Commits
  parts (type, optional scope, ``!`` breaking marker, subject and
  ``BREAKING CHANGE`` footers).  A message that does not follow the
  convention is returned with ``conventional`` set to ``False`` rather than
  rejected, so callers can still list it in release notes.
- :func:`next_version` computes the next SemVer version from a base version
  and a list of commit messages.  While the major version is ``0`` the
  pre-1.0 rules apply: a breaking change bumps the minor version and a
  feature or fix bumps the patch version.
- :func:`render_release_notes` renders grouped Markdown release notes in the
  fixed order: breaking changes, features, fixes, other changes.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

__all__ = [
    "ParsedCommit",
    "parse_commit",
    "parse_commits",
    "next_version",
    "render_release_notes",
]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z]+)"
    r"(?:\((?P<scope>[^()\r\n]+)\))?"
    r"(?P<breaking>!)?"
    r": (?P<subject>\S.*)$"
)
_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE: ?(?P<text>.*)$")
_VERSION_RE = re.compile(r"^v?(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)$")

_BREAKING_TITLE = "Breaking Changes"
_FEATURE_TITLE = "Features"
_FIX_TITLE = "Fixes"
_OTHER_TITLE = "Other Changes"


@dataclass(frozen=True)
class ParsedCommit:
    """One parsed commit message.

    ``type``, ``scope`` and ``subject`` are ``None``/empty for non-conventional
    messages, where ``subject`` holds the first line of the message instead.
    ``breaking_notes`` lists the text of every ``BREAKING CHANGE`` footer.
    """

    raw: str
    conventional: bool
    type: str | None
    scope: str | None
    subject: str
    body: str
    breaking: bool
    breaking_notes: tuple[str, ...] = field(default_factory=tuple)


def parse_commit(message: str) -> ParsedCommit:
    """Parse one commit ``message``.

    Raises :class:`TypeError` for a non-string and :class:`ValueError` for an
    empty or whitespace-only message.
    """
    if not isinstance(message, str):
        raise TypeError("message must be a str")
    if not message.strip():
        raise ValueError("message must not be empty")

    lines = message.strip("\r\n").splitlines()
    header = lines[0].rstrip()
    rest = lines[1:]
    while rest and not rest[0].strip():
        rest = rest[1:]
    body = "\n".join(line.rstrip() for line in rest).strip()

    notes: list[str] = []
    for line in rest:
        footer = _FOOTER_RE.match(line.strip())
        if footer is not None:
            notes.append(footer.group("text").strip())

    match = _HEADER_RE.match(header)
    if match is None:
        return ParsedCommit(
            raw=message,
            conventional=False,
            type=None,
            scope=None,
            subject=header.strip(),
            body=body,
            breaking=bool(notes),
            breaking_notes=tuple(notes),
        )

    return ParsedCommit(
        raw=message,
        conventional=True,
        type=match.group("type").lower(),
        scope=match.group("scope"),
        subject=match.group("subject").strip(),
        body=body,
        breaking=bool(match.group("breaking")) or bool(notes),
        breaking_notes=tuple(notes),
    )


def parse_commits(messages: list[str] | tuple[str, ...]) -> list[ParsedCommit]:
    """Parse every message in ``messages``, preserving order.

    Raises :class:`TypeError` if ``messages`` is not a list or tuple, and the
    errors of :func:`parse_commit` for any bad item.
    """
    if not isinstance(messages, (list, tuple)):
        raise TypeError("messages must be a list or tuple of str")
    return [parse_commit(message) for message in messages]


def _parse_base(base_version: str) -> tuple[int, int, int]:
    if not isinstance(base_version, str):
        raise TypeError("base_version must be a str")
    match = _VERSION_RE.match(base_version.strip())
    if match is None:
        raise ValueError(
            f"base_version must be MAJOR.MINOR.PATCH, got {base_version!r}"
        )
    return (int(match.group("major")), int(match.group("minor")), int(match.group("patch")))


def next_version(base_version: str, messages: list[str] | tuple[str, ...]) -> str:
    """Return the next ``MAJOR.MINOR.PATCH`` version for ``messages``.

    Rules (highest applicable bump wins):

    - a breaking change bumps MAJOR and resets MINOR and PATCH; while MAJOR is
      ``0`` it bumps MINOR instead (pre-1.0 rule);
    - a ``feat`` commit bumps MINOR and resets PATCH; while MAJOR is ``0`` it
      bumps PATCH instead;
    - a ``fix`` commit bumps PATCH;
    - anything else (including non-conventional messages) changes nothing.

    When nothing changes the normalized base version is returned.  Raises
    :class:`ValueError` for a malformed ``base_version`` and :class:`TypeError`
    for a non-string version or message.
    """
    major, minor, patch = _parse_base(base_version)
    commits = parse_commits(messages)

    has_breaking = any(commit.breaking for commit in commits)
    has_feature = any(commit.conventional and commit.type == "feat" for commit in commits)
    has_fix = any(commit.conventional and commit.type == "fix" for commit in commits)

    if has_breaking:
        if major == 0:
            minor, patch = minor + 1, 0
        else:
            major, minor, patch = major + 1, 0, 0
    elif has_feature:
        if major == 0:
            patch += 1
        else:
            minor, patch = minor + 1, 0
    elif has_fix:
        patch += 1

    return f"{major}.{minor}.{patch}"


def _entry_line(commit: ParsedCommit) -> str:
    text = commit.subject
    if commit.conventional and commit.scope:
        text = f"**{commit.scope}**: {text}"
    if commit.breaking_notes:
        notes = "; ".join(commit.breaking_notes)
        text = f"{text} (BREAKING CHANGE: {notes})"
    return f"- {text}"


def render_release_notes(
    messages: list[str] | tuple[str, ...], version: str | None = None
) -> str:
    """Render grouped Markdown release notes for ``messages``.

    The heading is ``## [version]`` when ``version`` is given (``version`` must
    be a non-empty string) and ``## Unreleased`` otherwise.  Sections appear in
    the order Breaking Changes, Features, Fixes, Other Changes; empty sections
    are omitted and entries keep their input order.  A breaking commit is
    listed only under Breaking Changes.  Non-conventional messages go under
    Other Changes.  Raises :class:`TypeError`/:class:`ValueError` for bad input.
    """
    if version is not None:
        if not isinstance(version, str):
            raise TypeError("version must be a str or None")
        if not version.strip():
            raise ValueError("version must not be empty")
    commits = parse_commits(messages)

    groups: dict[str, list[str]] = {
        _BREAKING_TITLE: [],
        _FEATURE_TITLE: [],
        _FIX_TITLE: [],
        _OTHER_TITLE: [],
    }
    for commit in commits:
        line = _entry_line(commit)
        if commit.breaking:
            groups[_BREAKING_TITLE].append(line)
        elif commit.conventional and commit.type == "feat":
            groups[_FEATURE_TITLE].append(line)
        elif commit.conventional and commit.type == "fix":
            groups[_FIX_TITLE].append(line)
        else:
            groups[_OTHER_TITLE].append(line)

    heading = "## Unreleased" if version is None else f"## [{version.strip()}]"
    out = [heading, ""]
    if not commits:
        out.append("_No notable changes._")
        out.append("")
        return "\n".join(out)
    for title, lines in groups.items():
        if not lines:
            continue
        out.append(f"### {title}")
        out.append("")
        out.extend(lines)
        out.append("")
    return "\n".join(out)
