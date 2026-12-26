"""Conventional Commits parser and deterministic SemVer release builder.

``parse_commit`` splits a commit message into its Conventional Commits parts:
``type``, optional ``scope``, the ``breaking`` flag (a ``!`` before the colon
or a ``BREAKING CHANGE``/``BREAKING-CHANGE`` footer), ``description`` and the
``body``/``footers``.  Messages that do not follow the convention are returned
with ``conventional=False`` and ``type=None``.

``next_version`` computes the next SemVer version from a base version and a
list of commit messages.  Breaking changes bump the major version; ``feat``
bumps the minor version and ``fix`` bumps the patch version.  While the major
version is ``0`` (pre-1.0) a breaking change bumps the minor version instead
and features/fixes bump the minor/patch versions as usual.  Commits that
trigger no bump leave the version unchanged.

``render_release_notes`` renders grouped Markdown release notes ordered as
breaking changes, features, fixes and other changes.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

__all__ = [
    "ParsedCommit",
    "parse_commit",
    "parse_version",
    "next_version",
    "render_release_notes",
]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z]+)"
    r"(?:\((?P<scope>[^()\r\n]*)\))?"
    r"(?P<breaking>!)?"
    r": (?P<description>\S.*)$"
)
_FOOTER_RE = re.compile(
    r"^(?P<token>BREAKING CHANGE|BREAKING-CHANGE|[A-Za-z][A-Za-z0-9-]*)"
    r"(?::[ \t]| #)(?P<value>.*)$"
)
_BREAKING_TOKENS = ("BREAKING CHANGE", "BREAKING-CHANGE")
_VERSION_RE = re.compile(r"^v?(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")

_SECTIONS: tuple[tuple[str, str], ...] = (
    ("breaking", "Breaking Changes"),
    ("feat", "Features"),
    ("fix", "Bug Fixes"),
    ("other", "Other Changes"),
)


@dataclass(frozen=True)
class ParsedCommit:
    """The parts of one commit message."""

    raw: str
    subject: str
    conventional: bool
    type: str | None
    scope: str | None
    description: str
    breaking: bool
    body: str = ""
    footers: tuple[tuple[str, str], ...] = field(default_factory=tuple)

    @property
    def breaking_footers(self) -> tuple[str, ...]:
        """Values of the ``BREAKING CHANGE`` footers, in message order."""
        return tuple(
            value for token, value in self.footers if token in _BREAKING_TOKENS
        )


def parse_commit(message: str) -> ParsedCommit:
    """Parse one commit ``message`` into a :class:`ParsedCommit`.

    Raises :class:`TypeError` for a non-string message and :class:`ValueError`
    for an empty or blank message.
    """
    if not isinstance(message, str):
        raise TypeError("commit message must be a str")
    text = message.strip("\r\n")
    if not text.strip():
        raise ValueError("commit message must not be empty")

    lines = text.splitlines()
    subject = lines[0].strip()
    rest = lines[1:]
    body_lines, footers = _split_body_footers(rest)
    body = "\n".join(body_lines).strip()

    header = _HEADER_RE.match(subject)
    if header is None:
        return ParsedCommit(
            raw=message,
            subject=subject,
            conventional=False,
            type=None,
            scope=None,
            description=subject,
            breaking=any(token in _BREAKING_TOKENS for token, _ in footers),
            body=body,
            footers=tuple(footers),
        )

    footer_breaking = any(token in _BREAKING_TOKENS for token, _ in footers)
    scope = header.group("scope")
    if scope is not None:
        scope = scope.strip() or None
    return ParsedCommit(
        raw=message,
        subject=subject,
        conventional=True,
        type=header.group("type").lower(),
        scope=scope,
        description=header.group("description").strip(),
        breaking=header.group("breaking") is not None or footer_breaking,
        body=body,
        footers=tuple(footers),
    )


def _split_body_footers(
    lines: list[str],
) -> tuple[list[str], list[tuple[str, str]]]:
    """Split the lines after the subject into body lines and footers.

    A footer starts at a line that looks like ``Token: value`` (or
    ``Token #value``) and continues over following indented or
    non-footer lines.  Footers are only recognised after a blank line.
    """
    body: list[str] = []
    footers: list[tuple[str, str]] = []
    in_footers = False
    seen_blank = False
    for line in lines:
        stripped = line.rstrip()
        if not stripped.strip():
            seen_blank = True
            if not in_footers:
                body.append("")
            continue
        footer = _FOOTER_RE.match(stripped)
        if seen_blank and footer is not None:
            in_footers = True
            footers.append((footer.group("token"), footer.group("value").strip()))
            continue
        if in_footers and footers:
            token, value = footers[-1]
            footers[-1] = (token, f"{value}\n{stripped.strip()}".strip())
            continue
        body.append(stripped)
    return body, footers


def parse_version(version: str) -> tuple[int, int, int]:
    """Parse ``MAJOR.MINOR.PATCH`` (optionally ``v``-prefixed) into integers.

    Raises :class:`TypeError` for a non-string and :class:`ValueError` for
    anything else that is not a plain release version.
    """
    if not isinstance(version, str):
        raise TypeError("version must be a str")
    match = _VERSION_RE.match(version.strip())
    if match is None:
        raise ValueError(f"invalid semantic version: {version!r}")
    major, minor, patch = (int(part) for part in match.groups())
    return major, minor, patch


def _bump_level(commit: ParsedCommit) -> int:
    """Return 3 for breaking, 2 for feat, 1 for fix, 0 for no bump."""
    if commit.breaking:
        return 3
    if commit.conventional and commit.type == "feat":
        return 2
    if commit.conventional and commit.type == "fix":
        return 1
    return 0


def next_version(base_version: str, messages: list[str]) -> str:
    """Return the next version after ``base_version`` for commit ``messages``.

    Rules: breaking change -> major bump (minor bump while major is ``0``);
    ``feat`` -> minor bump; ``fix`` -> patch bump; anything else leaves the
    version unchanged.  The highest bump wins.  The result is ``MAJOR.MINOR.PATCH``
    without a ``v`` prefix.

    Raises :class:`TypeError` if ``messages`` is not a list of strings and
    :class:`ValueError` for an invalid base version or an empty/blank message.
    """
    major, minor, patch = parse_version(base_version)
    if not isinstance(messages, (list, tuple)):
        raise TypeError("messages must be a list of str")
    level = 0
    for message in messages:
        level = max(level, _bump_level(parse_commit(message)))

    if level == 3:
        if major == 0:
            return f"0.{minor + 1}.0"
        return f"{major + 1}.0.0"
    if level == 2:
        return f"{major}.{minor + 1}.0"
    if level == 1:
        return f"{major}.{minor}.{patch + 1}"
    return f"{major}.{minor}.{patch}"


def render_release_notes(messages: list[str], version: str | None = None) -> str:
    """Render deterministic grouped Markdown release notes.

    Sections appear in the order Breaking Changes, Features, Bug Fixes and
    Other Changes; empty sections are omitted.  Within a section, entries keep
    their input order.  Each entry reads ``- **scope:** description`` (scope
    optional).  A commit that is both breaking and feat/fix is listed under
    Breaking Changes only.  When ``version`` is given it is used as the
    heading ``## <version>``; otherwise the heading is ``## Unreleased``.

    Raises :class:`TypeError` if ``messages`` is not a list of strings and
    :class:`ValueError` for an empty/blank message.
    """
    if not isinstance(messages, (list, tuple)):
        raise TypeError("messages must be a list of str")
    if version is not None and (not isinstance(version, str) or not version.strip()):
        raise ValueError("version must be a non-empty str")

    groups: dict[str, list[str]] = {key: [] for key, _ in _SECTIONS}
    for message in messages:
        commit = parse_commit(message)
        if commit.breaking:
            key = "breaking"
        elif commit.conventional and commit.type == "feat":
            key = "feat"
        elif commit.conventional and commit.type == "fix":
            key = "fix"
        else:
            key = "other"
        groups[key].append(_format_entry(commit))

    heading = f"## {version.strip()}" if version is not None else "## Unreleased"
    lines = [heading, ""]
    for key, title in _SECTIONS:
        if not groups[key]:
            continue
        lines.append(f"### {title}")
        lines.append("")
        lines.extend(groups[key])
        lines.append("")
    return "\n".join(lines).rstrip("\n") + "\n"


def _format_entry(commit: ParsedCommit) -> str:
    if commit.scope:
        return f"- **{commit.scope}:** {commit.description}"
    return f"- {commit.description}"
