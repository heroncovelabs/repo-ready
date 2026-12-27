"""Conventional Commits parser and deterministic SemVer changelog builder.

- :func:`parse_commit` parses one commit message (header ``type(scope)!: subject``
  plus an optional body/footers, including ``BREAKING CHANGE:`` /
  ``BREAKING-CHANGE:`` footers).  Non-conventional messages are returned with
  ``conventional=False`` instead of raising.
- :func:`next_version` computes the next SemVer version from a base version and
  a list of commit messages, following 0.x pre-1.0 rules: while the major
  version is 0, breaking changes bump the minor version and features/fixes bump
  the patch version.
- :func:`render_release_notes` renders deterministic grouped Markdown with the
  groups ordered: Breaking Changes, Features, Fixes, Other Changes.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field

__all__ = [
    "ParsedCommit",
    "parse_commit",
    "parse_version",
    "next_version",
    "build_changelog",
    "render_release_notes",
]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9_-]*)"
    r"(?:\((?P<scope>[^()\r\n]*)\))?"
    r"(?P<bang>!)?"
    r":[ \t]+(?P<subject>\S.*)$"
)
_FOOTER_RE = re.compile(r"^(BREAKING[ -]CHANGE)(?::[ \t]?|[ \t]+#)(?P<text>.*)$")
_VERSION_RE = re.compile(
    r"^(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)$"
)

FEATURE_TYPES = frozenset({"feat"})
FIX_TYPES = frozenset({"fix"})
GROUP_ORDER = ("Breaking Changes", "Features", "Fixes", "Other Changes")


@dataclass(frozen=True)
class ParsedCommit:
    """A parsed commit message.

    ``type`` and ``scope`` are lower-cased/stripped (``scope`` is ``None`` when
    absent). ``breaking`` is true for a ``!`` marker or a BREAKING CHANGE footer.
    ``breaking_description`` holds the footer text (empty when only ``!`` is used).
    For non-conventional messages ``type`` is ``None`` and ``subject`` is the
    first line of the message.
    """

    conventional: bool
    type: str | None
    scope: str | None
    subject: str
    breaking: bool
    breaking_description: str = ""
    body: str = ""
    raw: str = ""
    footers: tuple[str, ...] = field(default_factory=tuple)

    @property
    def group(self) -> str:
        """Return the changelog group title for this commit."""
        if self.breaking:
            return "Breaking Changes"
        if self.type in FEATURE_TYPES:
            return "Features"
        if self.type in FIX_TYPES:
            return "Fixes"
        return "Other Changes"


def parse_commit(message: str) -> ParsedCommit:
    """Parse a single commit ``message``.

    Raises :class:`TypeError` for non-string input and :class:`ValueError` for an
    empty or whitespace-only message.
    """
    if not isinstance(message, str):
        raise TypeError("message must be a str")
    if not message.strip():
        raise ValueError("commit message must not be empty")

    text = message.replace("\r\n", "\n").strip("\n")
    lines = text.split("\n")
    header = lines[0].strip()
    rest = lines[1:]

    match = _HEADER_RE.match(header)
    if match is None:
        return ParsedCommit(
            conventional=False,
            type=None,
            scope=None,
            subject=header,
            breaking=False,
            raw=message,
        )

    scope_raw = match.group("scope")
    scope = scope_raw.strip() if scope_raw is not None else None
    if scope == "":
        scope = None

    footers: list[str] = []
    breaking_descriptions: list[str] = []
    body_lines: list[str] = []
    in_footer = False
    for line in rest:
        footer = _FOOTER_RE.match(line)
        if footer is not None:
            in_footer = True
            breaking_descriptions.append(footer.group("text").strip())
            footers.append(line)
            continue
        if in_footer and line.strip():
            footers.append(line)
            continue
        if not in_footer:
            body_lines.append(line)

    body = "\n".join(body_lines).strip("\n")
    breaking = bool(match.group("bang")) or bool(breaking_descriptions)
    breaking_description = " ".join(d for d in breaking_descriptions if d)

    return ParsedCommit(
        conventional=True,
        type=match.group("type").lower(),
        scope=scope,
        subject=match.group("subject").strip(),
        breaking=breaking,
        breaking_description=breaking_description,
        body=body,
        raw=message,
        footers=tuple(footers),
    )


def parse_version(version: str) -> tuple[int, int, int]:
    """Parse a strict ``MAJOR.MINOR.PATCH`` version (optional leading ``v`` allowed).

    Raises :class:`TypeError` for non-string input and :class:`ValueError` for
    anything else that is not a plain semantic version.
    """
    if not isinstance(version, str):
        raise TypeError("version must be a str")
    candidate = version.strip()
    if candidate[:1] in ("v", "V"):
        candidate = candidate[1:]
    match = _VERSION_RE.match(candidate)
    if match is None:
        raise ValueError(f"invalid semantic version: {version!r}")
    return int(match.group("major")), int(match.group("minor")), int(match.group("patch"))


def next_version(base_version: str, messages: Iterable[str]) -> str:
    """Return the next version after ``base_version`` given commit ``messages``.

    Rules (SemVer with 0.x pre-1.0 handling):

    - any breaking change: major bump, or a minor bump while major is ``0``;
    - otherwise any ``feat``: minor bump, or a patch bump while major is ``0``;
    - otherwise any ``fix`` (or other conventional type): patch bump;
    - no relevant commits (or only non-conventional messages): the base version
      is returned unchanged.

    Raises :class:`ValueError` for a malformed base version and :class:`TypeError`
    for a non-string message.
    """
    major, minor, patch = parse_version(base_version)
    commits = _collect(messages)

    if not commits:
        return _format(major, minor, patch)

    if any(c.breaking for c in commits):
        if major == 0:
            return _format(0, minor + 1, 0)
        return _format(major + 1, 0, 0)
    if any(c.type in FEATURE_TYPES for c in commits):
        if major == 0:
            return _format(0, minor, patch + 1)
        return _format(major, minor + 1, 0)
    if any(c.conventional for c in commits):
        return _format(major, minor, patch + 1)
    return _format(major, minor, patch)


def render_release_notes(version: str, messages: Iterable[str], date: str | None = None) -> str:
    """Render a Markdown release section for ``version`` from commit ``messages``.

    Groups appear in the order Breaking Changes, Features, Fixes, Other Changes;
    empty groups are omitted. Entries keep their input order within a group and
    the output is deterministic. ``date`` (``YYYY-MM-DD``) is optional.

    Raises :class:`ValueError` for a malformed version or date.
    """
    parse_version(version)
    if date is not None and not _is_iso_date(date):
        raise ValueError(f"invalid date: {date!r} (expected YYYY-MM-DD)")

    commits = _collect(messages)
    heading = f"## [{version.lstrip('vV')}]"
    if date is not None:
        heading += f" - {date}"
    lines = [heading, ""]

    for group in GROUP_ORDER:
        members = [c for c in commits if c.group == group]
        if not members:
            continue
        lines.append(f"### {group}")
        lines.append("")
        for commit in members:
            lines.append(_entry_line(commit))
        lines.append("")
    return "\n".join(lines).rstrip("\n") + "\n"


def build_changelog(
    base_version: str, messages: Iterable[str], date: str | None = None
) -> tuple[str, str]:
    """Return ``(next_version, release_notes_markdown)`` for ``messages``."""
    messages = list(messages)
    new_version = next_version(base_version, messages)
    return new_version, render_release_notes(new_version, messages, date)


def _collect(messages: Iterable[str]) -> list[ParsedCommit]:
    commits: list[ParsedCommit] = []
    if isinstance(messages, str):
        raise TypeError("messages must be an iterable of str, not a str")
    for message in messages:
        commits.append(parse_commit(message))
    return commits


def _entry_line(commit: ParsedCommit) -> str:
    if not commit.conventional:
        return f"- {commit.subject}"
    prefix = f"**{commit.scope}:** " if commit.scope else ""
    return f"- {prefix}{commit.subject}"


def _format(major: int, minor: int, patch: int) -> str:
    return f"{major}.{minor}.{patch}"


def _is_iso_date(value: str) -> bool:
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
        return False
    import datetime as _dt

    try:
        _dt.date.fromisoformat(value)
    except ValueError:
        return False
    return True
