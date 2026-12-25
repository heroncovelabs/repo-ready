"""Conventional Commits parser and deterministic SemVer changelog builder.

- :func:`parse_commit` splits one commit message into its Conventional Commits
  parts: ``type``, optional ``scope``, the ``!`` breaking marker, the
  ``subject``, the body and any ``BREAKING CHANGE`` / ``BREAKING-CHANGE``
  footer.  Messages that do not follow the syntax are still accepted; they
  are returned with ``conventional=False`` and are never releasable.
- :func:`bump_level` and :func:`next_version` derive the next SemVer version
  from a base ``MAJOR.MINOR.PATCH`` version and a commit list, following the
  pre-1.0 rules: while ``MAJOR`` is ``0`` a breaking change bumps ``MINOR``
  and a feature bumps ``PATCH``.
- :func:`render_release_notes` renders grouped Markdown release notes in the
  fixed order *Breaking Changes*, *Features*, *Fixes*, *Other Changes*.  The
  output depends only on its inputs, so it is byte-for-byte reproducible.
"""

from __future__ import annotations

import datetime as _datetime
import re
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Union

__all__ = [
    "ParsedCommit",
    "parse_commit",
    "parse_commits",
    "bump_level",
    "next_version",
    "render_release_notes",
]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z]+)(?:\((?P<scope>[^()\r\n]+)\))?(?P<bang>!)?: (?P<subject>\S.*)$"
)
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE: ?(?P<text>.*)$")
_SEMVER_RE = re.compile(r"^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_SECTIONS = ("Breaking Changes", "Features", "Fixes", "Other Changes")

CommitInput = Union[str, "ParsedCommit"]


@dataclass(frozen=True)
class ParsedCommit:
    """One parsed commit message.

    ``type`` is lower-cased and ``scope`` is ``None`` when absent.  For a
    non-conventional message ``type`` and ``scope`` are ``None``,
    ``breaking`` is ``False`` and ``subject`` is the first line of the message.
    ``breaking_description`` holds the text of the first ``BREAKING CHANGE``
    footer (``None`` when there is none).
    """

    raw: str
    conventional: bool
    type: str | None
    scope: str | None
    subject: str
    breaking: bool
    breaking_description: str | None
    body: str


def parse_commit(message: str) -> ParsedCommit:
    """Parse one commit ``message``.

    Raises :class:`TypeError` if ``message`` is not a string and
    :class:`ValueError` if it is empty or contains only whitespace.
    """
    if not isinstance(message, str):
        raise TypeError("commit message must be a str")
    if not message.strip():
        raise ValueError("commit message must not be empty")

    lines = message.replace("\r\n", "\n").strip().split("\n")
    header = lines[0].strip()
    match = _HEADER_RE.match(header)
    if match is None:
        return ParsedCommit(
            raw=message,
            conventional=False,
            type=None,
            scope=None,
            subject=header,
            breaking=False,
            breaking_description=None,
            body="\n".join(lines[1:]).strip(),
        )

    notes: list[str] = []
    body_lines: list[str] = []
    collecting = False
    for line in lines[1:]:
        footer = _BREAKING_FOOTER_RE.match(line)
        if footer is not None:
            notes.append(footer.group("text").strip())
            collecting = True
            continue
        if collecting and line.strip():
            notes[-1] = f"{notes[-1]} {line.strip()}".strip()
            continue
        if not line.strip():
            collecting = False
        body_lines.append(line)

    scope = match.group("scope")
    breaking_description = notes[0] if notes else None
    return ParsedCommit(
        raw=message,
        conventional=True,
        type=match.group("type").lower(),
        scope=scope.strip() if scope is not None else None,
        subject=match.group("subject").strip(),
        breaking=bool(match.group("bang")) or bool(notes),
        breaking_description=breaking_description,
        body="\n".join(body_lines).strip(),
    )


def parse_commits(messages: Iterable[CommitInput]) -> list[ParsedCommit]:
    """Parse many commits, keeping input order.

    Each item may be a commit message string or an already parsed
    :class:`ParsedCommit`.  Raises :class:`TypeError` for any other item and
    :class:`ValueError` for empty messages (see :func:`parse_commit`).
    """
    parsed: list[ParsedCommit] = []
    for item in messages:
        if isinstance(item, ParsedCommit):
            parsed.append(item)
        else:
            parsed.append(parse_commit(item))
    return parsed


def _as_commits(commits: Iterable[CommitInput]) -> list[ParsedCommit]:
    if isinstance(commits, (str, ParsedCommit)):
        raise TypeError("commits must be an iterable of commit messages")
    return parse_commits(commits)


def bump_level(commits: Iterable[CommitInput], base_version: str = "0.0.0") -> str:
    """Return the SemVer bump level implied by ``commits``.

    The result is ``"major"``, ``"minor"``, ``"patch"`` or ``"none"``.
    A breaking change gives ``"major"``, a ``feat`` gives ``"minor"``, a
    ``fix`` gives ``"patch"``; any other type and any non-conventional message
    gives no bump.  ``base_version`` only selects the pre-1.0 rules: while the
    major version is ``0`` a breaking change is reported as ``"minor"`` and a
    feature as ``"patch"``.

    Raises :class:`ValueError` for a malformed ``base_version``.
    """
    major, _, _ = _parse_base(base_version)
    level = "none"
    for commit in _as_commits(commits):
        if not commit.conventional:
            continue
        if commit.breaking:
            candidate = "minor" if major == 0 else "major"
        elif commit.type == "feat":
            candidate = "patch" if major == 0 else "minor"
        elif commit.type == "fix":
            candidate = "patch"
        else:
            continue
        if _LEVEL_RANK[candidate] > _LEVEL_RANK[level]:
            level = candidate
    return level


_LEVEL_RANK = {"none": 0, "patch": 1, "minor": 2, "major": 3}


def _parse_base(base_version: str) -> tuple[int, int, int]:
    if not isinstance(base_version, str):
        raise TypeError("base_version must be a str")
    match = _SEMVER_RE.match(base_version)
    if match is None:
        raise ValueError(
            f"base_version must be MAJOR.MINOR.PATCH without prefix or suffix, "
            f"got {base_version!r}"
        )
    return int(match.group(1)), int(match.group(2)), int(match.group(3))


def next_version(base_version: str, commits: Iterable[CommitInput]) -> str:
    """Return the next SemVer version after ``base_version`` for ``commits``.

    ``base_version`` must be a plain ``MAJOR.MINOR.PATCH`` string.  When no
    commit warrants a bump the base version is returned unchanged.  Bumps
    reset the lower components to zero.  Pre-1.0 rules apply while the major
    version is ``0``: breaking changes bump the minor version and features
    bump the patch version.

    Raises :class:`ValueError` for a malformed ``base_version``.
    """
    major, minor, patch = _parse_base(base_version)
    level = bump_level(commits, base_version)
    if level == "major":
        return f"{major + 1}.0.0"
    if level == "minor":
        return f"{major}.{minor + 1}.0"
    if level == "patch":
        return f"{major}.{minor}.{patch + 1}"
    return f"{major}.{minor}.{patch}"


def _bullet(commit: ParsedCommit) -> str:
    if commit.scope:
        return f"- **{commit.scope}:** {commit.subject}"
    return f"- {commit.subject}"


def render_release_notes(
    version: str,
    commits: Iterable[CommitInput],
    date: str | None = None,
) -> str:
    """Render Markdown release notes for ``version`` from ``commits``.

    The heading is ``## [version] - date`` (or ``## [version]`` when ``date``
    is ``None``).  Sections appear in the order *Breaking Changes*,
    *Features*, *Fixes*, *Other Changes*; empty sections are omitted.  A
    breaking commit is listed only under *Breaking Changes*.  Entries keep
    input order.  Non-conventional messages go under *Other Changes*.

    Raises :class:`ValueError` for an invalid ``version`` (must be
    ``MAJOR.MINOR.PATCH``) or a ``date`` that is not a real ``YYYY-MM-DD``
    calendar date.
    """
    _parse_base(version)
    heading = f"## [{version}]"
    if date is not None:
        if not isinstance(date, str):
            raise TypeError("date must be a str or None")
        if _DATE_RE.match(date) is None:
            raise ValueError(f"date must be a YYYY-MM-DD calendar date, got {date!r}")
        try:
            _datetime.date.fromisoformat(date)
        except ValueError:
            raise ValueError(f"date must be a YYYY-MM-DD calendar date, got {date!r}")
        heading = f"{heading} - {date}"

    buckets: dict[str, list[str]] = {name: [] for name in _SECTIONS}
    for commit in _as_commits(commits):
        if commit.conventional and commit.breaking:
            buckets["Breaking Changes"].append(_bullet(commit))
        elif commit.conventional and commit.type == "feat":
            buckets["Features"].append(_bullet(commit))
        elif commit.conventional and commit.type == "fix":
            buckets["Fixes"].append(_bullet(commit))
        else:
            buckets["Other Changes"].append(_bullet(commit))

    lines = [heading, ""]
    if not any(buckets.values()):
        lines.append("_No notable changes._")
        return "\n".join(lines) + "\n"
    for name in _SECTIONS:
        if not buckets[name]:
            continue
        lines.append(f"### {name}")
        lines.append("")
        lines.extend(buckets[name])
        lines.append("")
    return "\n".join(lines).rstrip("\n") + "\n"
