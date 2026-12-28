"""Conventional Commits parsing and deterministic SemVer release builder.

- :func:`parse_commit` splits a commit message into type, optional scope,
  the ``!`` breaking marker, the subject, the body and footers.  It also
  detects ``BREAKING CHANGE:`` / ``BREAKING-CHANGE:`` footers.  Messages that
  do not follow the convention are returned with ``conventional=False`` and
  are never treated as releasable.
- :func:`next_version` computes the next SemVer version from a base
  ``MAJOR.MINOR.PATCH`` version and a list of commit messages.  Before 1.0.0
  a breaking change bumps the minor version (``0.x`` rules) and features or
  fixes bump the patch version; from 1.0.0 onwards the usual major/minor/patch
  rules apply.
- :func:`render_release_notes` renders grouped Markdown release notes in the
  fixed order: breaking changes, features, bug fixes, other changes.  The
  order of entries inside each group follows the input order, so output is
  deterministic for a given commit list.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterable, Optional, Sequence

__all__ = [
    "ParsedCommit",
    "parse_commit",
    "parse_version",
    "bump_level",
    "next_version",
    "render_release_notes",
]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z]+)"
    r"(?:\((?P<scope>[^()\r\n]+)\))?"
    r"(?P<breaking>!)?"
    r": (?P<subject>\S.*)$"
)
_FOOTER_RE = re.compile(
    r"^(?P<token>BREAKING[ -]CHANGE|[A-Za-z][A-Za-z0-9-]*)(?:: | #)(?P<value>.*)$"
)
_SEMVER_RE = re.compile(r"^v?(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)$")

# Display order and headings for the release notes groups.
_GROUPS = (
    ("breaking", "BREAKING CHANGES"),
    ("feat", "Features"),
    ("fix", "Bug Fixes"),
    ("other", "Other Changes"),
)


@dataclass(frozen=True)
class ParsedCommit:
    """The structured view of one commit message."""

    raw: str
    subject: str
    conventional: bool
    type: Optional[str] = None
    scope: Optional[str] = None
    breaking: bool = False
    body: str = ""
    footers: tuple[tuple[str, str], ...] = field(default_factory=tuple)

    @property
    def breaking_footer(self) -> bool:
        """True when a ``BREAKING CHANGE`` / ``BREAKING-CHANGE`` footer exists."""
        return any(token in ("BREAKING CHANGE", "BREAKING-CHANGE") for token, _ in self.footers)


def parse_commit(message: str) -> ParsedCommit:
    """Parse one commit message according to the Conventional Commits spec.

    Non-conventional messages are returned with ``conventional=False``, the
    first line as ``subject`` and no type.  ``message`` may contain CRLF line
    endings; they are normalised.
    """
    raw = message
    text = message.replace("\r\n", "\n").replace("\r", "\n").strip("\n")
    lines = text.split("\n") if text else [""]
    header = lines[0].strip()
    match = _HEADER_RE.match(header)
    if not match:
        return ParsedCommit(raw=raw, subject=header, conventional=False)

    rest = lines[1:]
    # Drop the single blank line separating the header from the body.
    if rest and rest[0].strip() == "":
        rest = rest[1:]

    body_lines: list[str] = []
    footers: list[tuple[str, str]] = []
    # Footers start at the first token line that follows a blank line (or
    # opens the message) and run to the end, including continuation lines.
    footer_start = None
    for index, line in enumerate(rest):
        follows_blank = index == 0 or rest[index - 1].strip() == ""
        if follows_blank and _FOOTER_RE.match(line):
            footer_start = index
            break
    if footer_start is None:
        body_lines = rest
    else:
        body_lines = rest[:footer_start]
        for line in rest[footer_start:]:
            footer_match = _FOOTER_RE.match(line)
            if footer_match:
                footers.append((footer_match.group("token"), footer_match.group("value")))
            elif footers and line.strip() != "":
                # Continuation line of the previous footer value.
                token, value = footers[-1]
                footers[-1] = (token, value + "\n" + line.strip())
            # Blank lines inside the footer block are ignored.

    body = "\n".join(body_lines).strip()
    scope = match.group("scope")
    if scope is not None:
        scope = scope.strip()
        if not scope:
            return ParsedCommit(raw=raw, subject=header, conventional=False)
    breaking = match.group("breaking") is not None or any(
        token in ("BREAKING CHANGE", "BREAKING-CHANGE") for token, _ in footers
    )
    return ParsedCommit(
        raw=raw,
        subject=match.group("subject").strip(),
        conventional=True,
        type=match.group("type").lower(),
        scope=scope,
        breaking=breaking,
        body=body,
        footers=tuple(footers),
    )


def parse_version(version: str) -> tuple[int, int, int]:
    """Parse ``MAJOR.MINOR.PATCH`` (optionally ``v``-prefixed) into a tuple.

    Raises :class:`ValueError` for anything else.
    """
    match = _SEMVER_RE.match(version.strip())
    if not match:
        raise ValueError(f"not a MAJOR.MINOR.PATCH version: {version!r}")
    return (int(match.group("major")), int(match.group("minor")), int(match.group("patch")))


def bump_level(commits: Iterable[str]) -> Optional[str]:
    """Return ``"major"``, ``"minor"``, ``"patch"`` or ``None`` for a commit list.

    Only conventional commits can cause a bump: a breaking change is
    ``"major"``, a ``feat`` is ``"minor"`` and a ``fix`` is ``"patch"``.
    Other types (``docs``, ``chore``, ...) and non-conventional messages do
    not cause a release.
    """
    levels = {None: 0, "patch": 1, "minor": 2, "major": 3}
    best: Optional[str] = None
    for message in commits:
        parsed = parse_commit(message)
        if not parsed.conventional:
            continue
        if parsed.breaking:
            level: Optional[str] = "major"
        elif parsed.type == "feat":
            level = "minor"
        elif parsed.type == "fix":
            level = "patch"
        else:
            level = None
        if levels[level] > levels[best]:
            best = level
    return best


def next_version(base: str, commits: Iterable[str]) -> str:
    """Return the next version for ``base`` given the commit messages.

    When no commit warrants a release the base version is returned unchanged.
    For ``0.x`` bases (pre-1.0), a breaking change bumps the minor version
    and a feature or fix bumps the patch version; ``0.x`` never bumps to 1.0.0
    on its own.
    """
    major, minor, patch = parse_version(base)
    level = bump_level(commits)
    if level is None:
        return f"{major}.{minor}.{patch}"
    if major == 0:
        if level == "major":
            return f"0.{minor + 1}.0"
        if level == "minor":
            return f"0.{minor}.{patch + 1}"
        return f"0.{minor}.{patch + 1}"
    if level == "major":
        return f"{major + 1}.0.0"
    if level == "minor":
        return f"{major}.{minor + 1}.0"
    return f"{major}.{minor}.{patch + 1}"


def _entry(parsed: ParsedCommit) -> str:
    prefix = f"**{parsed.scope}:** " if parsed.scope else ""
    return f"- {prefix}{parsed.subject}"


def render_release_notes(version: str, commits: Sequence[str], date: Optional[str] = None) -> str:
    """Render Markdown release notes for ``version`` from commit messages.

    Breaking changes go under ``### BREAKING CHANGES`` (a commit is listed
    there only, even when it has a feature/fix type).  Other conventional
    commits go under Features (``feat``), Bug Fixes (``fix``) or Other Changes
    (every other type and every non-conventional message).  Empty groups are
    omitted.  ``date`` is appended to the heading when given.
    """
    buckets: dict[str, list[str]] = {key: [] for key, _ in _GROUPS}
    for message in commits:
        parsed = parse_commit(message)
        if parsed.breaking and parsed.conventional:
            key = "breaking"
        elif parsed.type == "feat":
            key = "feat"
        elif parsed.type == "fix":
            key = "fix"
        else:
            key = "other"
        buckets[key].append(_entry(parsed))

    heading = f"## [{version}]"
    if date:
        heading += f" - {date}"
    lines = [heading, ""]
    for key, title in _GROUPS:
        if not buckets[key]:
            continue
        lines.append(f"### {title}")
        lines.append("")
        lines.extend(buckets[key])
        lines.append("")
    if len(lines) == 2:
        lines.append("No notable changes.")
        lines.append("")
    return "\n".join(lines).rstrip("\n") + "\n"
