"""Conventional Commits parsing and deterministic SemVer release notes.

- :func:`parse_commit` splits one commit message into its Conventional Commits
  parts (type, optional scope, ``!`` breaking marker, ``BREAKING CHANGE``
  footers and subject).  Messages that do not follow the convention are
  returned with ``conventional=False`` instead of being rejected.
- :func:`next_version` computes the next SemVer version from a base
  ``MAJOR.MINOR.PATCH`` version and a list of commit messages.  Breaking
  changes bump the major version; features bump the minor version; fixes bump
  the patch version.  While the major version is ``0`` (pre-1.0) a breaking
  change bumps the minor version instead of the major one, and features bump
  the minor version as usual.
- :func:`render_release_notes` renders grouped Markdown release notes in the
  fixed order: breaking changes, features, fixes, other changes.

All outputs are deterministic: the same inputs always produce the same text,
and entries keep the order in which the commits were given.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterable

__all__ = [
    "ParsedCommit",
    "parse_commit",
    "next_version",
    "render_release_notes",
]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()\r\n]+)\))?"
    r"(?P<bang>!)?: (?P<subject>\S.*)$"
)
_FOOTER_RE = re.compile(
    r"^(?P<token>BREAKING[ -]CHANGE|[A-Za-z][A-Za-z0-9-]*)(?:: | #)(?P<value>.*)$"
)
_BASE_RE = re.compile(r"^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")

_GROUP_TITLES = (
    ("breaking", "Breaking Changes"),
    ("feat", "Features"),
    ("fix", "Fixes"),
    ("other", "Other Changes"),
)


@dataclass(frozen=True)
class ParsedCommit:
    """One parsed commit message.

    ``type`` and ``scope`` are lower-cased type / verbatim scope (``None``
    when absent).  ``breaking`` is true when the header has ``!`` or a
    ``BREAKING CHANGE`` footer exists.  ``breaking_notes`` lists the footer
    descriptions.  ``conventional`` is false for messages that do not follow
    the convention; for those ``type`` and ``scope`` are ``None`` and
    ``subject`` is the first line of the message.
    """

    raw: str
    conventional: bool
    type: str | None
    scope: str | None
    subject: str
    breaking: bool
    breaking_notes: tuple[str, ...] = ()
    body: str = ""
    footers: tuple[tuple[str, str], ...] = field(default_factory=tuple)


def parse_commit(message: str) -> ParsedCommit:
    """Parse one commit ``message``.

    Raises :class:`TypeError` for non-strings and :class:`ValueError` for a
    message that is empty or only whitespace.
    """
    if not isinstance(message, str):
        raise TypeError("commit message must be a str")
    if not message.strip():
        raise ValueError("commit message must not be empty")

    text = message.replace("\r\n", "\n").strip("\n")
    lines = text.split("\n")
    header = lines[0].rstrip()
    rest = lines[1:]

    match = _HEADER_RE.match(header)
    if match is None:
        return ParsedCommit(
            raw=message,
            conventional=False,
            type=None,
            scope=None,
            subject=header.strip(),
            breaking=False,
        )

    body_lines, footers, notes = _split_body_and_footers(rest)
    header_breaking = match.group("bang") is not None
    return ParsedCommit(
        raw=message,
        conventional=True,
        type=match.group("type").lower(),
        scope=match.group("scope"),
        subject=match.group("subject").strip(),
        breaking=header_breaking or bool(notes),
        breaking_notes=tuple(notes),
        body="\n".join(body_lines).strip("\n"),
        footers=tuple(footers),
    )


def _split_body_and_footers(
    rest: list[str],
) -> tuple[list[str], list[tuple[str, str]], list[str]]:
    """Split the lines after the header into body, footers and breaking notes.

    Footers are only recognised in the trailing paragraph of the message, so
    a line such as ``BREAKING CHANGE: ...`` inside the body text is treated as
    a footer only when it starts that final paragraph.
    """
    # Find the start of the last paragraph (the footer block).
    last_start = len(rest)
    while last_start > 0 and rest[last_start - 1].strip():
        last_start -= 1
    footer_candidates = rest[last_start:]
    body_lines = rest[:last_start]

    footers: list[tuple[str, str]] = []
    notes: list[str] = []
    all_footer = bool(footer_candidates) and all(
        _FOOTER_RE.match(line) for line in footer_candidates
    )
    if all_footer:
        for line in footer_candidates:
            found = _FOOTER_RE.match(line)
            assert found is not None
            token = found.group("token")
            value = found.group("value").strip()
            footers.append((token, value))
            if token.replace(" ", "-") == "BREAKING-CHANGE":
                notes.append(value)
    else:
        body_lines = rest
    while body_lines and not body_lines[-1].strip():
        body_lines = body_lines[:-1]
    while body_lines and not body_lines[0].strip():
        body_lines = body_lines[1:]
    return body_lines, footers, notes


def _validate_base(base: str) -> tuple[int, int, int]:
    if not isinstance(base, str):
        raise TypeError("base version must be a str")
    match = _BASE_RE.match(base)
    if match is None:
        raise ValueError(
            f"invalid base version {base!r} (expected MAJOR.MINOR.PATCH)"
        )
    return int(match.group(1)), int(match.group(2)), int(match.group(3))


def _parse_all(commits: Iterable[str]) -> list[ParsedCommit]:
    if isinstance(commits, str):
        raise TypeError("commits must be an iterable of str, not a single str")
    return [parse_commit(message) for message in commits]


def next_version(base: str, commits: Iterable[str]) -> str:
    """Return the next version after ``base`` for the commit ``commits``.

    ``base`` must be ``MAJOR.MINOR.PATCH`` (digits only, no leading zeros).
    The bump is the highest level found among the commits:

    - breaking change (``!`` or ``BREAKING CHANGE`` footer): major bump, or a
      minor bump while the major version is ``0``;
    - ``feat``: minor bump (resets patch);
    - ``fix``: patch bump.

    Other commit types and non-conventional messages do not bump the version.
    When no commit requires a bump, ``base`` is returned unchanged.

    Raises :class:`TypeError` for a non-string ``base`` or non-iterable /
    non-string commit items, and :class:`ValueError` for a malformed ``base``
    or an empty commit message.
    """
    major, minor, patch = _validate_base(base)
    parsed = _parse_all(commits)

    if any(commit.breaking for commit in parsed):
        if major == 0:
            return f"0.{minor + 1}.0"
        return f"{major + 1}.0.0"
    if any(commit.conventional and commit.type == "feat" for commit in parsed):
        return f"{major}.{minor + 1}.0"
    if any(commit.conventional and commit.type == "fix" for commit in parsed):
        return f"{major}.{minor}.{patch + 1}"
    return f"{major}.{minor}.{patch}"


def _entry(commit: ParsedCommit) -> str:
    if not commit.conventional:
        return f"- {commit.subject}"
    if commit.scope:
        return f"- **{commit.scope}**: {commit.subject}"
    return f"- {commit.subject}"


def render_release_notes(version: str, commits: Iterable[str]) -> str:
    """Render Markdown release notes for ``version`` from ``commits``.

    The result starts with ``## [version]``, followed by one ``###`` section
    per non-empty group in this order: Breaking Changes, Features, Fixes,
    Other Changes.  A commit with a breaking marker is listed only under
    Breaking Changes.  Other Changes holds the remaining conventional commits
    and all non-conventional messages.  Entries keep input order.  When there
    are no commits, a single line saying so is rendered.  The text ends with a
    newline.

    Raises :class:`TypeError` / :class:`ValueError` as :func:`parse_commit`
    and :func:`next_version` do; ``version`` must be a non-empty string.
    """
    if not isinstance(version, str):
        raise TypeError("version must be a str")
    if not version.strip():
        raise ValueError("version must not be empty")
    parsed = _parse_all(commits)

    groups: dict[str, list[str]] = {key: [] for key, _ in _GROUP_TITLES}
    for commit in parsed:
        if commit.breaking:
            key = "breaking"
        elif commit.conventional and commit.type == "feat":
            key = "feat"
        elif commit.conventional and commit.type == "fix":
            key = "fix"
        else:
            key = "other"
        groups[key].append(_entry(commit))

    lines = [f"## [{version.strip()}]", ""]
    if not parsed:
        lines.append("_No changes._")
    for key, title in _GROUP_TITLES:
        if not groups[key]:
            continue
        lines.append(f"### {title}")
        lines.append("")
        lines.extend(groups[key])
        lines.append("")
    while lines and lines[-1] == "":
        lines.pop()
    return "\n".join(lines) + "\n"
