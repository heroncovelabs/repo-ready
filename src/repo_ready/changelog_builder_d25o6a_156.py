"""Conventional Commits parser and deterministic SemVer changelog builder.

- :func:`parse_commit` turns one commit message into a :class:`Commit`
  (type, optional scope, ``!`` breaking marker, ``BREAKING CHANGE`` footer,
  subject).  Messages that do not follow the convention are returned with
  ``conventional=False`` instead of being rejected.
- :func:`next_version` computes the next semantic version from a base
  ``MAJOR.MINOR.PATCH`` version and a commit list.  Breaking changes bump the
  major version once the project is at 1.0.0 or later; before 1.0.0 they bump
  the minor version instead.  ``feat`` bumps the minor version and ``fix``
  bumps the patch version.  Commits that yield no bump leave the version
  unchanged.
- :func:`render_release_notes` renders grouped Markdown release notes with the
  sections ordered breaking changes, features, fixes and other changes.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

__all__ = [
    "Commit",
    "parse_commit",
    "next_version",
    "render_release_notes",
]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9_-]*)"
    r"(?:\((?P<scope>[^()]*)\))?"
    r"(?P<breaking>!)?"
    r": (?P<subject>.*)$"
)
_FOOTER_RE = re.compile(
    r"^(?P<token>BREAKING CHANGE|BREAKING-CHANGE|[A-Za-z][A-Za-z0-9-]*)"
    r"(?:: | #)(?P<value>.*)$"
)
_BASE_RE = re.compile(r"^(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)$")

_SECTION_TITLES = (
    ("breaking", "BREAKING CHANGES"),
    ("feature", "Features"),
    ("fix", "Bug Fixes"),
    ("other", "Other Changes"),
)


@dataclass(frozen=True)
class Commit:
    """A parsed commit message.

    ``type``, ``scope`` and ``subject`` are ``None`` (or the stripped first
    line for ``subject``) when the message is not a Conventional Commit.
    ``footers`` is a tuple of ``(token, value)`` pairs from the body.
    """

    raw: str
    conventional: bool
    type: str | None
    scope: str | None
    subject: str
    body: str
    breaking: bool
    footers: tuple[tuple[str, str], ...] = field(default_factory=tuple)

    @property
    def breaking_description(self) -> str | None:
        """Text of the first ``BREAKING CHANGE`` footer, if any."""
        for token, value in self.footers:
            if token in ("BREAKING CHANGE", "BREAKING-CHANGE"):
                return value
        return None


def parse_commit(message: str) -> Commit:
    """Parse one commit ``message``.

    Raises :class:`TypeError` for non-string input and :class:`ValueError`
    for an empty or whitespace-only message.
    """
    if not isinstance(message, str):
        raise TypeError("commit message must be a str")
    text = message.replace("\r\n", "\n").strip("\n")
    if not text.strip():
        raise ValueError("commit message must not be empty")

    header, _, rest = text.partition("\n")
    header = header.strip()
    body = rest.strip("\n")
    footers = _parse_footers(body)

    match = _HEADER_RE.match(header)
    if match is None or not match.group("subject").strip():
        return Commit(
            raw=message,
            conventional=False,
            type=None,
            scope=None,
            subject=header,
            body=body,
            breaking=False,
            footers=footers,
        )
    scope = match.group("scope")
    if scope is not None:
        scope = scope.strip()
        if not scope:
            return Commit(
                raw=message,
                conventional=False,
                type=None,
                scope=None,
                subject=header,
                body=body,
                breaking=False,
                footers=footers,
            )
    breaking = match.group("breaking") is not None or any(
        token in ("BREAKING CHANGE", "BREAKING-CHANGE") for token, _ in footers
    )
    return Commit(
        raw=message,
        conventional=True,
        type=match.group("type").lower(),
        scope=scope,
        subject=match.group("subject").strip(),
        body=body,
        breaking=breaking,
        footers=footers,
    )


def _parse_footers(body: str) -> tuple[tuple[str, str], ...]:
    """Return ``(token, value)`` footers found in ``body``.

    A footer starts at a line such as ``Token: value`` or ``Token #value``;
    continuation lines (indented or not matching a footer) are appended to the
    previous footer value.
    """
    footers: list[list[str]] = []
    for line in body.split("\n"):
        match = _FOOTER_RE.match(line)
        if match is not None:
            footers.append([match.group("token"), match.group("value").strip()])
        elif footers and line.strip():
            footers[-1][1] = (footers[-1][1] + "\n" + line.strip()).strip()
    return tuple((token, value) for token, value in footers)


def _parse_base(base: str) -> tuple[int, int, int]:
    if not isinstance(base, str):
        raise TypeError("base version must be a str")
    match = _BASE_RE.match(base)
    if match is None:
        raise ValueError(
            f"base version must be MAJOR.MINOR.PATCH without prefix, got {base!r}"
        )
    return int(match.group("major")), int(match.group("minor")), int(match.group("patch"))


def _commit_level(commit: Commit) -> str | None:
    if not commit.conventional:
        return None
    if commit.breaking:
        return "breaking"
    if commit.type == "feat":
        return "feature"
    if commit.type == "fix":
        return "fix"
    return None


def _parse_commits(commits: list[str] | tuple[str, ...]) -> list[Commit]:
    if isinstance(commits, str) or not isinstance(commits, (list, tuple)):
        raise TypeError("commits must be a list of commit message strings")
    parsed: list[Commit] = []
    for index, message in enumerate(commits):
        if not isinstance(message, str):
            raise TypeError(f"commit at index {index} must be a str")
        parsed.append(parse_commit(message))
    return parsed


def next_version(base: str, commits: list[str] | tuple[str, ...]) -> str:
    """Return the next version after ``base`` for the commit messages.

    ``base`` must be ``MAJOR.MINOR.PATCH``.  Returns ``base`` unchanged when
    no commit requires a release.  Raises :class:`ValueError` for a malformed
    base and :class:`TypeError` for wrong input types.
    """
    major, minor, patch = _parse_base(base)
    levels = {_commit_level(commit) for commit in _parse_commits(commits)}

    if "breaking" in levels:
        if major == 0:
            minor, patch = minor + 1, 0
        else:
            major, minor, patch = major + 1, 0, 0
    elif "feature" in levels:
        minor, patch = minor + 1, 0
    elif "fix" in levels:
        patch += 1
    return f"{major}.{minor}.{patch}"


def render_release_notes(version: str, commits: list[str] | tuple[str, ...]) -> str:
    """Render Markdown release notes for ``version`` from ``commits``.

    Each commit appears once: breaking changes go under ``BREAKING CHANGES``,
    otherwise ``feat`` under ``Features``, ``fix`` under ``Bug Fixes`` and
    everything else (including non-conventional messages) under
    ``Other Changes``.  Empty sections are omitted and commits keep their
    input order inside each section.
    """
    if not isinstance(version, str) or not version.strip():
        raise ValueError("version must be a non-empty string")
    parsed = _parse_commits(commits)

    groups: dict[str, list[str]] = {key: [] for key, _ in _SECTION_TITLES}
    for commit in parsed:
        level = _commit_level(commit)
        key = level if level is not None else "other"
        groups[key].append(_bullet(commit))

    lines = [f"## {version.strip()}", ""]
    if not parsed:
        lines.append("No changes.")
        return "\n".join(lines) + "\n"
    for key, title in _SECTION_TITLES:
        if not groups[key]:
            continue
        lines.append(f"### {title}")
        lines.append("")
        lines.extend(groups[key])
        lines.append("")
    return "\n".join(lines).rstrip("\n") + "\n"


def _bullet(commit: Commit) -> str:
    text = commit.subject if commit.conventional else commit.raw.strip().split("\n")[0]
    if commit.conventional and commit.scope:
        return f"- **{commit.scope}**: {text}"
    return f"- {text}"
