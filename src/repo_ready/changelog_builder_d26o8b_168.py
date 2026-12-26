"""Conventional Commits parsing and deterministic SemVer release building.

``parse_commit`` splits a commit message into its Conventional Commits parts:
``type``, optional ``scope``, the breaking ``!`` marker, the ``subject``, the
body and the footers, and detects a ``BREAKING CHANGE:`` footer.  Messages that
do not follow the convention are returned with ``conventional`` set to
``False`` instead of raising.

``next_version`` computes the next SemVer version from a base version and a
list of commit messages.  Pre-1.0 (``0.x``) versions follow the usual rules:
breaking changes and features bump the minor version and fixes bump the patch
version; once the major version is ``>= 1`` breaking changes bump the major
version.

``render_release_notes`` renders deterministic grouped Markdown release notes
with the sections *Breaking changes*, *Features*, *Fixes* and *Other changes*
(in that order).  Empty sections are omitted and commits keep their input order
within a section.
"""

from __future__ import annotations

import re
from typing import Any

__all__ = [
    "parse_commit",
    "parse_version",
    "next_version",
    "render_release_notes",
]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9_-]*)"
    r"(?:\((?P<scope>[^()\n]+)\))?"
    r"(?P<breaking>!)?"
    r": (?P<subject>\S.*)$"
)
_FOOTER_RE = re.compile(
    r"^(?P<token>BREAKING CHANGE|BREAKING-CHANGE|[A-Za-z][A-Za-z0-9_-]*)"
    r"(?:: | #)(?P<value>.*)$"
)
_BREAKING_TOKENS = ("BREAKING CHANGE", "BREAKING-CHANGE")
_VERSION_RE = re.compile(
    r"^v?(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)$"
)

_SECTIONS: tuple[tuple[str, str], ...] = (
    ("breaking", "Breaking changes"),
    ("feat", "Features"),
    ("fix", "Fixes"),
    ("other", "Other changes"),
)


def _clean_message(message: object) -> str:
    """Validate ``message`` and return it with normalized line endings."""
    if not isinstance(message, str):
        raise TypeError("commit message must be a str")
    text = message.replace("\r\n", "\n").replace("\r", "\n").strip("\n")
    if not text.strip():
        raise ValueError("commit message must not be empty")
    return text


def _split_blocks(lines: list[str]) -> list[list[str]]:
    """Split ``lines`` into blocks of consecutive non-blank lines."""
    blocks: list[list[str]] = []
    current: list[str] = []
    for line in lines:
        if line.strip():
            current.append(line)
        elif current:
            blocks.append(current)
            current = []
    if current:
        blocks.append(current)
    return blocks


def _parse_footers(block: list[str]) -> list[tuple[str, str]]:
    """Parse a footer block; continuation lines extend the previous value."""
    footers: list[tuple[str, str]] = []
    for line in block:
        match = _FOOTER_RE.match(line)
        if match is not None:
            footers.append((match.group("token"), match.group("value").strip()))
        elif footers:
            token, value = footers[-1]
            footers[-1] = (token, f"{value}\n{line.strip()}")
        else:
            return []
    return footers


def parse_commit(message: str) -> dict[str, Any]:
    """Parse one commit ``message`` following the Conventional Commits spec.

    Returns a dict with the keys ``conventional`` (bool), ``type`` (lower
    case), ``scope`` (``None`` when absent), ``subject``, ``breaking`` (``True``
    for a ``!`` marker or a ``BREAKING CHANGE:`` footer),
    ``breaking_description`` (the footer text or ``None``), ``body`` (``None``
    when empty) and ``footers`` (list of ``(token, value)`` pairs).

    Footers form a final paragraph (separated from the body by a blank line)
    whose lines look like ``Token: value`` or ``Token #value``.

    A message whose first line does not match ``type(scope)!: subject`` is
    returned with ``conventional=False``, ``type``/``scope`` set to ``None``,
    ``breaking=False`` and the first line as ``subject``.

    Raises :class:`TypeError` for non-string input and :class:`ValueError`
    for an empty or whitespace-only message.
    """
    text = _clean_message(message)
    lines = text.split("\n")
    header = _HEADER_RE.match(lines[0].strip())
    if header is None:
        return {
            "conventional": False,
            "type": None,
            "scope": None,
            "subject": lines[0].strip(),
            "breaking": False,
            "breaking_description": None,
            "body": None,
            "footers": [],
        }

    blocks = _split_blocks(lines[1:])
    footers: list[tuple[str, str]] = []
    if blocks and _FOOTER_RE.match(blocks[-1][0]) is not None:
        footers = _parse_footers(blocks.pop())
    body = "\n\n".join("\n".join(block) for block in blocks).strip() or None

    breaking_description: str | None = None
    for token, value in footers:
        if token in _BREAKING_TOKENS:
            breaking_description = value
            break

    return {
        "conventional": True,
        "type": header.group("type").lower(),
        "scope": header.group("scope"),
        "subject": header.group("subject").strip(),
        "breaking": bool(header.group("breaking")) or breaking_description is not None,
        "breaking_description": breaking_description,
        "body": body,
        "footers": footers,
    }


def parse_version(version: str) -> tuple[int, int, int]:
    """Parse a plain ``MAJOR.MINOR.PATCH`` version (optional ``v`` prefix).

    Raises :class:`TypeError` for non-string input and :class:`ValueError`
    for anything else that is not a valid release version.
    """
    if not isinstance(version, str):
        raise TypeError("version must be a str")
    match = _VERSION_RE.match(version.strip())
    if match is None:
        raise ValueError(f"invalid semantic version: {version!r}")
    return (
        int(match.group("major")),
        int(match.group("minor")),
        int(match.group("patch")),
    )


def _bump_level(parsed: dict[str, Any]) -> int:
    """Return 3 (major), 2 (minor), 1 (patch) or 0 (no release) for a commit."""
    if not parsed["conventional"]:
        return 0
    if parsed["breaking"]:
        return 3
    if parsed["type"] == "feat":
        return 2
    if parsed["type"] == "fix":
        return 1
    return 0


def next_version(base_version: str, commits: list[str]) -> str:
    """Return the next SemVer version after ``base_version`` for ``commits``.

    ``commits`` is a list of raw commit messages.  The highest bump required
    by any commit wins:

    - a breaking change (``!`` or ``BREAKING CHANGE:`` footer) bumps the major
      version when the base is ``>= 1.0.0``; while the base is ``0.x`` it bumps
      the minor version instead (``0.2.3`` -> ``0.3.0``);
    - a ``feat`` bumps the minor version (``1.2.3`` -> ``1.3.0``; ``0.2.3`` ->
      ``0.3.0``);
    - a ``fix`` bumps the patch version (``1.2.3`` -> ``1.2.4``; ``0.2.3`` ->
      ``0.2.4``).

    Other types and non-conventional commits do not trigger a release.  When
    no commit triggers a release the base version is returned unchanged.  The
    result is always a plain ``MAJOR.MINOR.PATCH`` string.

    Raises :class:`TypeError` for a non-string version or a non-list
    ``commits``, and :class:`ValueError` for an invalid version or an empty or
    blank commit message.
    """
    major, minor, patch = parse_version(base_version)
    if not isinstance(commits, list):
        raise TypeError("commits must be a list of str")
    level = 0
    for message in commits:
        level = max(level, _bump_level(parse_commit(message)))

    if level == 0:
        return f"{major}.{minor}.{patch}"
    if level == 3:
        if major == 0:
            return f"0.{minor + 1}.0"
        return f"{major + 1}.0.0"
    if level == 2:
        return f"{major}.{minor + 1}.0"
    return f"{major}.{minor}.{patch + 1}"


def _entry_line(parsed: dict[str, Any]) -> str:
    """Render one Markdown bullet for a parsed commit."""
    if parsed["scope"]:
        return f"- **{parsed['scope']}:** {parsed['subject']}"
    return f"- {parsed['subject']}"


def render_release_notes(version: str, commits: list[str]) -> str:
    """Render deterministic Markdown release notes for ``version``.

    The output starts with ``## [version]`` and then contains the sections
    ``### Breaking changes``, ``### Features``, ``### Fixes`` and
    ``### Other changes`` in that order.  A breaking commit is listed only
    under *Breaking changes*.  Non-conventional commits and commits of other
    types are listed under *Other changes* using their first line.  Empty
    sections are omitted and entries keep their input order.  The text ends
    with a single newline.

    Raises :class:`TypeError` for a non-string version or a non-list
    ``commits``, and :class:`ValueError` for an invalid version or an empty
    or blank commit message.
    """
    parse_version(version)
    if not isinstance(commits, list):
        raise TypeError("commits must be a list of str")
    groups: dict[str, list[str]] = {key: [] for key, _ in _SECTIONS}
    for message in commits:
        parsed = parse_commit(message)
        if parsed["breaking"]:
            groups["breaking"].append(_entry_line(parsed))
        elif parsed["type"] == "feat":
            groups["feat"].append(_entry_line(parsed))
        elif parsed["type"] == "fix":
            groups["fix"].append(_entry_line(parsed))
        else:
            groups["other"].append(_entry_line(parsed))

    lines = [f"## [{version.strip().lstrip('v')}]", ""]
    for key, title in _SECTIONS:
        if not groups[key]:
            continue
        lines.append(f"### {title}")
        lines.append("")
        lines.extend(groups[key])
        lines.append("")
    return "\n".join(lines).rstrip("\n") + "\n"
