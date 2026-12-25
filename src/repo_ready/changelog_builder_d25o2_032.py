"""Conventional Commits parsing and deterministic SemVer release building.

- :func:`parse_commit` parses one commit message into a :class:`ParsedCommit`
  (type, optional scope, ``!`` breaking marker, ``BREAKING CHANGE`` footer and
  subject).  Messages that do not follow the Conventional Commits header
  grammar are kept as non-conventional commits instead of being rejected.
- :func:`next_version` computes the next SemVer version from a base version
  and a list of commit messages.  Bump rules:

  * a breaking change bumps ``major`` when the base is ``>= 1.0.0``;
  * on ``0.x`` (pre-1.0) a breaking change bumps ``minor`` instead;
  * a ``feat`` bumps ``minor`` when the base is ``>= 1.0.0``;
  * on ``0.x`` a ``feat`` bumps ``patch`` instead;
  * a ``fix`` bumps ``patch``;
  * anything else (other types, non-conventional commits) does not bump.

- :func:`render_changelog` renders deterministic Markdown release notes grouped
  as *Breaking Changes*, *Features*, *Fixes* and *Other Changes*.  Empty
  groups are omitted and entries keep their input order.
- :func:`build_release` combines the two into one result dict.
"""

from __future__ import annotations

import datetime as _datetime
import re
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "ParsedCommit",
    "build_release",
    "determine_bump",
    "next_version",
    "parse_commit",
    "parse_commits",
    "parse_version",
    "render_changelog",
]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()\r\n]*)\))?"
    r"(?P<bang>!)?: (?P<subject>\S.*)$"
)
_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE: ?(?P<text>.*)$")
_VERSION_RE = re.compile(r"^v?(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")

_BUMP_ORDER = {"none": 0, "patch": 1, "minor": 2, "major": 3}


@dataclass(frozen=True)
class ParsedCommit:
    """A parsed commit message.

    ``type``, ``scope`` and ``breaking_description`` are ``None`` when absent;
    ``type`` is lower-cased.  For non-conventional commits ``conventional`` is
    ``False``, ``type`` and ``scope`` are ``None``, ``breaking`` is ``False``
    and ``subject`` is the first line of the message.
    """

    raw: str
    conventional: bool
    type: str | None
    scope: str | None
    subject: str
    breaking: bool
    breaking_description: str | None


def parse_commit(message: str) -> ParsedCommit:
    """Parse one commit ``message``.

    Raises :class:`TypeError` for non-string input and :class:`ValueError`
    for an empty or whitespace-only message.
    """
    if not isinstance(message, str):
        raise TypeError("commit message must be a str")
    text = message.strip().replace("\r\n", "\n")
    if not text:
        raise ValueError("commit message must not be empty")
    lines = text.split("\n")
    first = lines[0].rstrip()
    header = _HEADER_RE.match(first)
    if header is None or (
        header.group("scope") is not None and not header.group("scope").strip()
    ):
        return ParsedCommit(
            raw=message,
            conventional=False,
            type=None,
            scope=None,
            subject=first.strip(),
            breaking=False,
            breaking_description=None,
        )

    footer_text: str | None = None
    for line in lines[1:]:
        footer = _FOOTER_RE.match(line.rstrip())
        if footer is not None:
            footer_text = footer.group("text").strip()
            break

    scope = header.group("scope")
    breaking = header.group("bang") is not None or footer_text is not None
    return ParsedCommit(
        raw=message,
        conventional=True,
        type=header.group("type").lower(),
        scope=scope.strip() if scope is not None else None,
        subject=header.group("subject").strip(),
        breaking=breaking,
        breaking_description=footer_text,
    )


def parse_commits(messages: Iterable[str]) -> list[ParsedCommit]:
    """Parse every message in ``messages`` (a list or tuple of strings)."""
    if isinstance(messages, (str, bytes)) or not isinstance(messages, Iterable):
        raise TypeError("messages must be a list of commit message strings")
    return [parse_commit(message) for message in messages]


def parse_version(version: str) -> tuple[int, int, int]:
    """Parse ``MAJOR.MINOR.PATCH`` (optionally ``v``-prefixed) into integers.

    Raises :class:`TypeError` for non-string input and :class:`ValueError`
    for anything else that is not a strict SemVer core version.
    """
    if not isinstance(version, str):
        raise TypeError("version must be a str")
    match = _VERSION_RE.match(version)
    if match is None:
        raise ValueError(f"invalid semantic version: {version!r}")
    return int(match.group(1)), int(match.group(2)), int(match.group(3))


def determine_bump(base_version: str, messages: Iterable[str]) -> str:
    """Return the bump kind (``major``, ``minor``, ``patch`` or ``none``)."""
    major, _, _ = parse_version(base_version)
    commits = parse_commits(messages)
    if any(commit.breaking for commit in commits):
        return "major" if major >= 1 else "minor"
    if any(commit.type == "feat" for commit in commits):
        return "minor" if major >= 1 else "patch"
    if any(commit.type == "fix" for commit in commits):
        return "patch"
    return "none"


def next_version(base_version: str, messages: Iterable[str]) -> str:
    """Return the next version after applying ``messages`` to ``base_version``.

    The result is ``MAJOR.MINOR.PATCH`` without a ``v`` prefix.  When no
    commit warrants a bump the base version is returned unchanged.
    """
    major, minor, patch = parse_version(base_version)
    kind = determine_bump(base_version, messages)
    if kind == "major":
        return f"{major + 1}.0.0"
    if kind == "minor":
        return f"{major}.{minor + 1}.0"
    if kind == "patch":
        return f"{major}.{minor}.{patch + 1}"
    return f"{major}.{minor}.{patch}"


_SECTIONS = (
    ("Breaking Changes", "breaking"),
    ("Features", "feat"),
    ("Fixes", "fix"),
    ("Other Changes", "other"),
)


def _format_entry(commit: ParsedCommit) -> str:
    if commit.scope:
        return f"- **{commit.scope}**: {commit.subject}"
    return f"- {commit.subject}"


def _group_of(commit: ParsedCommit) -> str:
    if commit.breaking:
        return "breaking"
    if commit.type == "feat":
        return "feat"
    if commit.type == "fix":
        return "fix"
    return "other"


def render_changelog(
    version: str, date: str, messages: Iterable[str]
) -> str:
    """Render Markdown release notes for ``version`` released on ``date``.

    ``date`` must be an ISO ``YYYY-MM-DD`` calendar date.  Breaking changes
    come first, then features, fixes and other changes.  A commit that is
    breaking is listed only under *Breaking Changes*.  Non-conventional
    commits are listed under *Other Changes*.  Empty groups are omitted.

    Raises :class:`TypeError`/:class:`ValueError` for malformed input.
    """
    parse_version(version)
    if not isinstance(date, str):
        raise TypeError("date must be a str")
    try:
        _datetime.date.fromisoformat(date)
    except ValueError as exc:
        raise ValueError(f"invalid ISO date: {date!r}") from exc
    if len(date) != 10:
        raise ValueError(f"invalid ISO date: {date!r}")

    commits = parse_commits(messages)
    groups: dict[str, list[ParsedCommit]] = {key: [] for _, key in _SECTIONS}
    for commit in commits:
        groups[_group_of(commit)].append(commit)

    lines = [f"## [{version.lstrip('v')}] - {date}", ""]
    for title, key in _SECTIONS:
        if not groups[key]:
            continue
        lines.append(f"### {title}")
        lines.append("")
        lines.extend(_format_entry(commit) for commit in groups[key])
        lines.append("")
    return "\n".join(lines).rstrip("\n") + "\n"


def build_release(
    base_version: str, date: str, messages: Iterable[str]
) -> dict[str, object]:
    """Compute the next version and its release notes in one call.

    Returns a dict with ``version`` (the next version), ``bump`` (bump kind),
    ``commits`` (count of parsed messages), ``breaking`` (count of breaking
    commits) and ``notes`` (the Markdown from :func:`render_changelog`).
    """
    if isinstance(messages, (str, bytes)):
        raise TypeError("messages must be a list of commit message strings")
    message_list = list(messages)
    version = next_version(base_version, message_list)
    commits = parse_commits(message_list)
    return {
        "version": version,
        "bump": determine_bump(base_version, message_list),
        "commits": len(commits),
        "breaking": sum(1 for commit in commits if commit.breaking),
        "notes": render_changelog(version, date, message_list),
    }
