"""Conventional Commits parser and deterministic SemVer changelog builder.

``parse_commit`` splits a commit message into its Conventional Commits parts:
``type``, optional ``scope``, the ``!`` breaking marker, the ``subject`` and a
``BREAKING CHANGE`` / ``BREAKING-CHANGE`` footer.  Messages whose header does
not follow the ``type(scope)!: subject`` form are reported as non-conventional
(``conventional`` is ``False``) and are never treated as breaking.

``determine_bump`` maps a commit list to ``"major"``, ``"minor"``, ``"patch"``
or ``"none"``.  ``next_version`` applies it to a ``MAJOR.MINOR.PATCH`` base
version using the SemVer rules for 0.x versions: while the major version is
``0`` a breaking change bumps the minor version (and resets the patch) and a
feature bumps the patch version, because the public API is not yet stable.

``render_release_notes`` renders grouped Markdown release notes in the fixed
order breaking changes, features, fixes and other changes.  Entries keep the
order in which the commits were given, so the output is deterministic.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from typing import Any

__all__ = [
    "parse_commit",
    "parse_version",
    "determine_bump",
    "next_version",
    "render_release_notes",
]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z]+)(?:\((?P<scope>[^()\r\n]+)\))?(?P<bang>!)?: (?P<subject>\S.*)$"
)
_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE(?:: | #)(?P<value>.*)$")
_VERSION_RE = re.compile(r"^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")

_BUMP_ORDER = {"none": 0, "patch": 1, "minor": 2, "major": 3}

_SECTIONS: tuple[tuple[str, str], ...] = (
    ("breaking", "BREAKING CHANGES"),
    ("feat", "Features"),
    ("fix", "Bug Fixes"),
    ("other", "Other Changes"),
)


def parse_version(version: str) -> tuple[int, int, int]:
    """Parse a strict ``MAJOR.MINOR.PATCH`` version into integers.

    Leading zeros, pre-release/build suffixes and a ``v`` prefix are rejected.
    Raises :class:`TypeError` for non-string input and :class:`ValueError` for
    malformed text.
    """
    if not isinstance(version, str):
        raise TypeError("version must be a str")
    match = _VERSION_RE.match(version)
    if match is None:
        raise ValueError(
            f"invalid version {version!r} (expected MAJOR.MINOR.PATCH with no prefix)"
        )
    return int(match.group(1)), int(match.group(2)), int(match.group(3))


def parse_commit(message: str) -> dict[str, Any]:
    """Parse one commit ``message`` following the Conventional Commits spec.

    Returns a dict with keys:

    - ``conventional`` (bool): whether the header has the ``type(scope)!: subject``
      form;
    - ``type`` (lower-case str or ``None``), ``scope`` (str or ``None``);
    - ``breaking`` (bool): ``True`` for a ``!`` marker or a
      ``BREAKING CHANGE`` / ``BREAKING-CHANGE`` footer (never for
      non-conventional commits);
    - ``subject`` (str): the description after ``: ``, or the whole header for
      non-conventional commits;
    - ``body`` (str): the lines after the header, stripped of outer blank lines;
    - ``breaking_description`` (str or ``None``): the text of the first
      breaking footer.

    Raises :class:`TypeError` for non-string input and :class:`ValueError` for
    an empty or whitespace-only message.
    """
    if not isinstance(message, str):
        raise TypeError("message must be a str")
    text = message.strip()
    if not text:
        raise ValueError("commit message must not be empty")

    lines = [line.rstrip() for line in text.splitlines()]
    header = lines[0]
    body_lines = lines[1:]
    body = "\n".join(body_lines).strip("\n")

    match = _HEADER_RE.match(header)
    if match is None:
        return {
            "conventional": False,
            "type": None,
            "scope": None,
            "breaking": False,
            "subject": header,
            "body": body,
            "breaking_description": None,
        }

    breaking_description: str | None = None
    for line in body_lines:
        footer = _FOOTER_RE.match(line.strip())
        if footer is not None:
            breaking_description = footer.group("value").strip()
            break

    breaking = bool(match.group("bang")) or breaking_description is not None
    return {
        "conventional": True,
        "type": match.group("type").lower(),
        "scope": match.group("scope"),
        "breaking": breaking,
        "subject": match.group("subject").strip(),
        "body": body,
        "breaking_description": breaking_description,
    }


def _check_commits(commits: Iterable[str]) -> list[dict[str, Any]]:
    if isinstance(commits, str):
        raise TypeError("commits must be an iterable of messages, not a single str")
    return [parse_commit(message) for message in commits]


def determine_bump(commits: Iterable[str]) -> str:
    """Return the highest bump level required by ``commits``.

    ``"major"`` if any commit is breaking, otherwise ``"minor"`` if any commit
    is a ``feat``, otherwise ``"patch"`` if any commit is a ``fix``, otherwise
    ``"none"``.  An empty list gives ``"none"``.
    """
    level = "none"
    for parsed in _check_commits(commits):
        if parsed["breaking"]:
            candidate = "major"
        elif parsed["type"] == "feat":
            candidate = "minor"
        elif parsed["type"] == "fix":
            candidate = "patch"
        else:
            candidate = "none"
        if _BUMP_ORDER[candidate] > _BUMP_ORDER[level]:
            level = candidate
    return level


def next_version(base: str, commits: Iterable[str]) -> str:
    """Return the next ``MAJOR.MINOR.PATCH`` version after ``base``.

    ``base`` must be a strict ``MAJOR.MINOR.PATCH`` string.  When no commit
    requires a release the base is returned unchanged.  For versions ``>= 1.0.0``
    breaking changes bump the major, features the minor and fixes the patch.
    For ``0.x`` versions a breaking change bumps the minor, a feature or fix
    bumps the patch.
    """
    major, minor, patch = parse_version(base)
    level = determine_bump(commits)
    if level == "none":
        return f"{major}.{minor}.{patch}"
    if level == "major":
        if major == 0:
            return f"0.{minor + 1}.0"
        return f"{major + 1}.0.0"
    if level == "minor":
        if major == 0:
            return f"0.{minor}.{patch + 1}"
        return f"{major}.{minor + 1}.0"
    return f"{major}.{minor}.{patch + 1}"


def _entry(parsed: dict[str, Any]) -> str:
    if parsed["conventional"] and parsed["scope"]:
        return f"- **{parsed['scope']}:** {parsed['subject']}"
    return f"- {parsed['subject']}"


def render_release_notes(version: str, commits: Iterable[str]) -> str:
    """Render Markdown release notes for ``version`` from ``commits``.

    The output starts with ``## <version>`` and then one ``### <section>``
    block per non-empty group, in the order BREAKING CHANGES, Features, Bug
    Fixes, Other Changes.  A breaking commit is listed only under BREAKING
    CHANGES; non-conventional commits go under Other Changes.  When there are
    no commits the body is ``_No notable changes._``.  The result ends with a
    single newline.

    Raises :class:`TypeError`/:class:`ValueError` for a malformed ``version``
    (see :func:`parse_version`) and for malformed commit messages.
    """
    parse_version(version)
    parsed_commits = _check_commits(commits)

    groups: dict[str, list[str]] = {key: [] for key, _ in _SECTIONS}
    for parsed in parsed_commits:
        if parsed["breaking"]:
            key = "breaking"
        elif parsed["conventional"] and parsed["type"] == "feat":
            key = "feat"
        elif parsed["conventional"] and parsed["type"] == "fix":
            key = "fix"
        else:
            key = "other"
        groups[key].append(_entry(parsed))

    lines = [f"## {version}", ""]
    if not parsed_commits:
        lines.append("_No notable changes._")
        lines.append("")
    for key, title in _SECTIONS:
        if not groups[key]:
            continue
        lines.append(f"### {title}")
        lines.append("")
        lines.extend(groups[key])
        lines.append("")
    return "\n".join(lines).rstrip("\n") + "\n"
