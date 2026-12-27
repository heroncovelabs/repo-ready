"""Conventional Commits parsing and deterministic SemVer release building.

Three public helpers are provided:

``parse_commit`` / ``parse_commits``
    Split a commit message into its Conventional Commits parts: ``type``,
    optional ``scope``, the ``!`` breaking marker, the subject, the body and
    footers, including ``BREAKING CHANGE:`` / ``BREAKING-CHANGE:`` footers.
    Messages that do not follow the convention are still returned, with
    ``conventional=False`` and ``type=None``; they never raise.

``next_version`` / ``bump_level``
    Compute the next ``MAJOR.MINOR.PATCH`` version from a base version and a
    commit list.  Rules:

    * ``BREAKING CHANGE`` (``!`` or footer) bumps MAJOR, ``feat`` bumps MINOR,
      ``fix`` bumps PATCH; any other commit is not releasable.
    * While the base is ``0.x`` (pre-1.0, "anything may change"), a breaking
      change bumps MINOR instead of MAJOR, ``feat`` bumps MINOR and ``fix``
      bumps PATCH.  A ``0.x`` release never jumps to ``1.0.0`` on its own.
    * When no commit is releasable the base version is returned unchanged.

``render_release_notes``
    Render a Keep-a-Changelog style Markdown section, grouped and ordered as
    *Breaking Changes*, *Features*, *Bug Fixes*, *Other Changes*.  Empty
    groups are omitted; commits keep their input order inside a group so the
    output is a pure function of its inputs.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterable, Optional, Sequence

__all__ = [
    "Commit",
    "parse_commit",
    "parse_commits",
    "parse_version",
    "format_version",
    "bump_level",
    "next_version",
    "render_release_notes",
]

# ``type(scope)!: subject`` -- the header line of a Conventional Commit.
_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z]+)"
    r"(?:\((?P<scope>[^()\r\n]+)\))?"
    r"(?P<breaking>!)?"
    r": (?P<subject>\S.*)$"
)

# A footer line: ``Token: value`` or ``Token #value``.  ``BREAKING CHANGE`` is
# the only token allowed to contain a space.
_FOOTER_RE = re.compile(
    r"^(?P<token>BREAKING[ -]CHANGE|[A-Za-z][A-Za-z0-9-]*)(?P<sep>: | #)(?P<value>.*)$"
)

_VERSION_RE = re.compile(r"^v?(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")

_SECTIONS = (
    ("breaking", "Breaking Changes"),
    ("feat", "Features"),
    ("fix", "Bug Fixes"),
    ("other", "Other Changes"),
)


@dataclass(frozen=True)
class Commit:
    """A parsed commit message."""

    raw: str
    subject: str
    conventional: bool = False
    type: Optional[str] = None
    scope: Optional[str] = None
    breaking: bool = False
    breaking_description: Optional[str] = None
    body: str = ""
    footers: tuple = field(default_factory=tuple)  # tuple of (token, value)


def _split_footers(paragraphs: Sequence[str]) -> tuple[list[str], list[tuple[str, str]]]:
    """Separate trailing footer paragraph(s) from the body paragraphs.

    ``paragraphs`` are the blocks following the header line.  Only the final
    one (separated by a blank line) can be a footer block, as the Conventional
    Commits spec requires.  Continuation lines of a footer value
    are folded into that value.
    """
    if not paragraphs:
        return [], []
    last = paragraphs[-1].split("\n")
    if not _FOOTER_RE.match(last[0]):
        return list(paragraphs), []
    footers: list[tuple[str, str]] = []
    for line in last:
        match = _FOOTER_RE.match(line)
        if match:
            footers.append((match.group("token").replace(" ", "-"), match.group("value")))
        elif footers:
            token, value = footers[-1]
            footers[-1] = (token, f"{value}\n{line}")
        else:  # pragma: no cover - guarded by the first-line check above
            return list(paragraphs), []
    return list(paragraphs[:-1]), footers


def parse_commit(message: str) -> Commit:
    """Parse one commit message.  Never raises for free-form text."""
    text = (message or "").replace("\r\n", "\n").replace("\r", "\n").strip("\n")
    text = text.strip()
    if not text:
        return Commit(raw=message or "", subject="")

    lines = text.split("\n")
    header = lines[0].strip()
    rest = "\n".join(lines[1:]).strip("\n")

    match = _HEADER_RE.match(header)
    if match:
        commit_type = match.group("type").lower()
        scope = match.group("scope")
        subject = match.group("subject").strip()
        marked_breaking = match.group("breaking") is not None
        conventional = True
    else:
        commit_type = None
        scope = None
        subject = header
        marked_breaking = False
        conventional = False

    paragraphs = [p.strip("\n") for p in re.split(r"\n\s*\n", rest)] if rest else []
    paragraphs = [p for p in paragraphs if p]
    body_paragraphs, footers = _split_footers(paragraphs)
    body = "\n\n".join(body_paragraphs)

    breaking_footers = [value for token, value in footers if token == "BREAKING-CHANGE"]
    breaking = marked_breaking or bool(breaking_footers)
    breaking_description: Optional[str] = None
    if breaking:
        if breaking_footers:
            breaking_description = breaking_footers[0].strip()
        else:
            breaking_description = subject

    return Commit(
        raw=message,
        subject=subject,
        conventional=conventional,
        type=commit_type,
        scope=scope,
        breaking=breaking,
        breaking_description=breaking_description,
        body=body,
        footers=tuple(footers),
    )


def parse_commits(messages: Iterable[str]) -> list[Commit]:
    """Parse a sequence of commit messages, preserving order."""
    return [parse_commit(message) for message in messages]


def parse_version(version: str) -> tuple[int, int, int]:
    """Return ``(major, minor, patch)`` for ``MAJOR.MINOR.PATCH`` (optional ``v``)."""
    match = _VERSION_RE.match((version or "").strip())
    if not match:
        raise ValueError(f"not a MAJOR.MINOR.PATCH version: {version!r}")
    major, minor, patch = (int(part) for part in match.groups())
    return major, minor, patch


def format_version(major: int, minor: int, patch: int) -> str:
    return f"{major}.{minor}.{patch}"


def bump_level(base: str, commits: Iterable[Commit]) -> Optional[str]:
    """Return ``"major"``, ``"minor"``, ``"patch"`` or ``None`` for the commits.

    Applies the pre-1.0 rules when the base major version is ``0``.
    """
    major, _, _ = parse_version(base)
    level: Optional[str] = None
    order = {None: 0, "patch": 1, "minor": 2, "major": 3}
    for commit in commits:
        if commit.breaking:
            candidate = "minor" if major == 0 else "major"
        elif commit.type == "feat":
            candidate = "minor"
        elif commit.type == "fix":
            candidate = "patch"
        else:
            candidate = None
        if order[candidate] > order[level]:
            level = candidate
    return level


def next_version(base: str, commits: Iterable[Commit]) -> str:
    """Return the next version for ``base`` given ``commits``.

    Commits may be :class:`Commit` objects or raw commit message strings.
    The result does not depend on commit order.
    """
    parsed = [c if isinstance(c, Commit) else parse_commit(c) for c in commits]
    major, minor, patch = parse_version(base)
    level = bump_level(base, parsed)
    if level == "major":
        return format_version(major + 1, 0, 0)
    if level == "minor":
        return format_version(major, minor + 1, 0)
    if level == "patch":
        return format_version(major, minor, patch + 1)
    return format_version(major, minor, patch)


def _entry(commit: Commit) -> str:
    text = commit.breaking_description if commit.breaking and commit.breaking_description else commit.subject
    if commit.scope:
        return f"- **{commit.scope}:** {text}"
    return f"- {text}"


def render_release_notes(
    version: str,
    commits: Iterable[Commit],
    date: Optional[str] = None,
) -> str:
    """Render Markdown release notes for ``version``.

    Each commit appears once: breaking commits under *Breaking Changes*,
    other ``feat`` commits under *Features*, ``fix`` commits under *Bug Fixes*
    and everything else (including non-conventional messages) under
    *Other Changes*.
    """
    parsed = [c if isinstance(c, Commit) else parse_commit(c) for c in commits]
    groups: dict[str, list[str]] = {key: [] for key, _ in _SECTIONS}
    for commit in parsed:
        if commit.breaking:
            key = "breaking"
        elif commit.type == "feat":
            key = "feat"
        elif commit.type == "fix":
            key = "fix"
        else:
            key = "other"
        groups[key].append(_entry(commit))

    heading = f"## [{version.strip().lstrip('v')}]"
    if date:
        heading += f" - {date}"
    out = [heading, ""]
    for key, title in _SECTIONS:
        if not groups[key]:
            continue
        out.append(f"### {title}")
        out.append("")
        out.extend(groups[key])
        out.append("")
    return "\n".join(out).rstrip("\n") + "\n"
