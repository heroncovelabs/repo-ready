"""Conventional Commits parsing and deterministic SemVer release notes.

- :func:`parse_commit` splits one commit message into its Conventional Commits
  parts: ``type``, optional ``scope``, the ``!`` breaking marker, the
  ``subject`` and ``BREAKING CHANGE`` footers.  Messages that do not follow the
  ``type(scope)!: subject`` header are reported as non-conventional instead of
  being rejected.
- :func:`next_version` computes the next SemVer version from a base
  ``MAJOR.MINOR.PATCH`` version and a list of commit messages.  Breaking changes
  bump the major version, or the minor version while the major version is
  ``0`` (pre-1.0 rules); ``feat`` bumps the minor version and ``fix`` the patch
  version.  Otherwise the base version is returned unchanged.
- :func:`build_release_notes` renders grouped Markdown release notes in the
  fixed order: breaking changes, features, fixes, other changes.

All functions are pure and deterministic.  Wrong argument types raise
:class:`TypeError`; malformed or empty values raise :class:`ValueError`.
"""

from __future__ import annotations

import re
from typing import Any, Iterable

__all__ = ["parse_commit", "next_version", "build_release_notes"]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()\r\n]+)\))?"
    r"(?P<breaking>!)?"
    r":[ \t]+(?P<subject>\S.*?)[ \t]*$"
)
_FOOTER_RE = re.compile(
    r"^(?P<token>BREAKING[ -]CHANGE|[A-Za-z][A-Za-z0-9-]*)"
    r"(?::[ \t]*|[ \t]#)(?P<value>.*?)[ \t]*$"
)
_BREAKING_TOKENS = ("BREAKING CHANGE", "BREAKING-CHANGE")
_SEMVER_RE = re.compile(r"^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")

_SECTION_BREAKING = "Breaking Changes"
_SECTION_FEATURES = "Features"
_SECTION_FIXES = "Fixes"
_SECTION_OTHER = "Other Changes"


def parse_commit(message: str) -> dict[str, Any]:
    """Parse one commit ``message`` into its Conventional Commits parts.

    Returns a dict with:

    - ``conventional``: ``True`` when the first line is ``type(scope)!: subject``.
    - ``type``: the lower-cased type, or ``None`` if not conventional.
    - ``scope``: the scope text, or ``None`` when absent or not conventional.
    - ``breaking``: ``True`` when the header has ``!`` or a ``BREAKING CHANGE``
      footer.  Always ``False`` for non-conventional messages.
    - ``subject``: the description after the colon, or the whole first line
      stripped when the message is not conventional.
    - ``header``: the first line stripped of surrounding whitespace.
    - ``breaking_description``: text of the first ``BREAKING CHANGE`` footer,
      or ``None``.
    - ``footers``: list of ``{"token", "value"}`` dicts for every footer-like
      line after the header.

    Raises :class:`TypeError` if ``message`` is not a string and
    :class:`ValueError` if it is empty or whitespace only.
    """
    if not isinstance(message, str):
        raise TypeError("commit message must be a str")
    lines = message.replace("\r\n", "\n").split("\n")
    header = lines[0].strip()
    if not header:
        raise ValueError("commit message must not be empty")

    footers: list[dict[str, str]] = []
    for raw in lines[1:]:
        footer = _FOOTER_RE.match(raw.strip())
        if footer is not None:
            footers.append(
                {"token": footer.group("token"), "value": footer.group("value")}
            )

    breaking_description: str | None = None
    for footer_item in footers:
        if footer_item["token"].upper() in _BREAKING_TOKENS:
            breaking_description = footer_item["value"]
            break

    match = _HEADER_RE.match(header)
    if match is None:
        return {
            "conventional": False,
            "type": None,
            "scope": None,
            "breaking": False,
            "subject": header,
            "header": header,
            "breaking_description": None,
            "footers": footers,
        }

    breaking = bool(match.group("breaking")) or breaking_description is not None
    return {
        "conventional": True,
        "type": match.group("type").lower(),
        "scope": match.group("scope"),
        "breaking": breaking,
        "subject": match.group("subject"),
        "header": header,
        "breaking_description": breaking_description,
        "footers": footers,
    }


def _parse_semver(version: object, name: str) -> tuple[int, int, int]:
    if not isinstance(version, str):
        raise TypeError(f"{name} must be a str")
    match = _SEMVER_RE.match(version)
    if match is None:
        raise ValueError(
            f"{name} must be a MAJOR.MINOR.PATCH semantic version, got {version!r}"
        )
    return int(match.group(1)), int(match.group(2)), int(match.group(3))


def _as_message_list(commit_messages: Iterable[str]) -> list[str]:
    if isinstance(commit_messages, (str, bytes)):
        raise TypeError("commit_messages must be an iterable of str, not a str")
    try:
        messages = list(commit_messages)
    except TypeError as exc:
        raise TypeError("commit_messages must be an iterable of str") from exc
    for message in messages:
        if not isinstance(message, str):
            raise TypeError("every commit message must be a str")
    return messages


def next_version(base_version: str, commit_messages: Iterable[str]) -> str:
    """Return the next SemVer version after ``base_version``.

    ``base_version`` must be ``MAJOR.MINOR.PATCH`` (no pre-release or build
    metadata).  Rules, highest impact first:

    - a breaking commit bumps the major version and resets minor and patch;
      while the major version is ``0`` it bumps the minor version instead
      (``0.x`` pre-1.0 rule) and resets patch;
    - otherwise a ``feat`` commit bumps the minor version and resets patch;
    - otherwise a ``fix`` commit bumps the patch version;
    - otherwise (no commits, or only other or non-conventional commits) the
      base version is returned unchanged.

    Raises :class:`TypeError` for wrong argument types and :class:`ValueError`
    for a malformed base version or an empty/whitespace commit message.
    """
    major, minor, patch = _parse_semver(base_version, "base_version")
    messages = _as_message_list(commit_messages)
    parsed = [parse_commit(message) for message in messages]

    if any(item["breaking"] for item in parsed):
        if major == 0:
            return f"0.{minor + 1}.0"
        return f"{major + 1}.0.0"
    if any(item["conventional"] and item["type"] == "feat" for item in parsed):
        return f"{major}.{minor + 1}.0"
    if any(item["conventional"] and item["type"] == "fix" for item in parsed):
        return f"{major}.{minor}.{patch + 1}"
    return f"{major}.{minor}.{patch}"


def build_release_notes(
    commit_messages: Iterable[str], version: str | None = None
) -> str:
    """Render deterministic Markdown release notes for ``commit_messages``.

    The heading is ``## [version]`` when ``version`` (``MAJOR.MINOR.PATCH``) is
    given and ``## Unreleased`` otherwise.  Non-empty groups follow in this
    order, each as a ``###`` section with one bullet per commit in input order:

    1. ``Breaking Changes`` - every breaking commit (listed only here);
    2. ``Features`` - ``feat`` commits;
    3. ``Fixes`` - ``fix`` commits;
    4. ``Other Changes`` - every remaining commit, including non-conventional
       ones, shown as its header line.

    Scoped commits are shown as ``- **scope:** subject``.  Returns a string
    ending with a single newline.

    Raises :class:`TypeError` for wrong argument types and :class:`ValueError`
    for a malformed version or an empty/whitespace commit message.
    """
    if version is None:
        heading = "## Unreleased"
    else:
        _parse_semver(version, "version")
        heading = f"## [{version}]"
    messages = _as_message_list(commit_messages)

    groups: dict[str, list[str]] = {
        _SECTION_BREAKING: [],
        _SECTION_FEATURES: [],
        _SECTION_FIXES: [],
        _SECTION_OTHER: [],
    }
    for message in messages:
        item = parse_commit(message)
        if item["breaking"]:
            groups[_SECTION_BREAKING].append(_scoped_bullet(item))
        elif item["conventional"] and item["type"] == "feat":
            groups[_SECTION_FEATURES].append(_scoped_bullet(item))
        elif item["conventional"] and item["type"] == "fix":
            groups[_SECTION_FIXES].append(_scoped_bullet(item))
        else:
            groups[_SECTION_OTHER].append(f"- {item['header']}")

    lines = [heading, ""]
    for title, bullets in groups.items():
        if not bullets:
            continue
        lines.append(f"### {title}")
        lines.append("")
        lines.extend(bullets)
        lines.append("")
    return "\n".join(lines).rstrip("\n") + "\n"


def _scoped_bullet(item: dict[str, Any]) -> str:
    if item["scope"] is not None:
        return f"- **{item['scope']}:** {item['subject']}"
    return f"- {item['subject']}"
