"""Conventional Commits parser and deterministic SemVer release builder.

``parse_commit`` splits a Conventional Commit message into its ``type``,
optional ``scope``, breaking-change marker (``!`` after the type/scope or a
``BREAKING CHANGE:`` / ``BREAKING-CHANGE:`` footer) and ``subject``.  Messages
whose first line does not match ``type(scope)!: subject`` are reported as
non-conventional instead of being rejected.

``next_version`` computes the next SemVer version from a base ``MAJOR.MINOR.PATCH``
version and a list of commit messages:

- a breaking change bumps MAJOR (and resets MINOR and PATCH);
- a ``feat`` bumps MINOR (and resets PATCH);
- a ``fix`` bumps PATCH;
- any other commit (including non-conventional ones) does not bump.

Pre-1.0 rules (base major version ``0``): a breaking change bumps MINOR
instead of MAJOR, a ``feat`` bumps MINOR and a ``fix`` bumps PATCH.  When no
commit is releasable the base version is returned unchanged.

``render_release_notes`` renders deterministic Markdown with the sections
*Breaking Changes*, *Features*, *Bug Fixes* and *Other Changes* (in that
order); empty sections are omitted and commits keep their input order.
"""

from __future__ import annotations

import re
from typing import Any

__all__ = [
    "parse_commit",
    "next_version",
    "render_release_notes",
    "build_release",
]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z]+)(?:\((?P<scope>[^()\r\n]+)\))?(?P<bang>!)?:[ \t]+"
    r"(?P<subject>\S.*)$"
)
_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE:[ \t]*(?P<value>.*)$")
_VERSION_RE = re.compile(r"^v?(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)$")

_LEVEL_RANK = {"none": 0, "patch": 1, "minor": 2, "major": 3}
_SECTIONS = (
    ("breaking", "Breaking Changes"),
    ("feat", "Features"),
    ("fix", "Bug Fixes"),
    ("other", "Other Changes"),
)


def _check_message(message: object) -> str:
    if not isinstance(message, str):
        raise TypeError("commit message must be a str")
    if not message.strip():
        raise ValueError("commit message must not be empty")
    return message.replace("\r\n", "\n")


def parse_commit(message: str) -> dict[str, Any]:
    """Parse one commit ``message``.

    Returns a dict with keys ``conventional`` (bool), ``type`` (lower-cased
    string or ``None``), ``scope`` (string or ``None``), ``breaking`` (bool),
    ``subject`` (string), ``body`` (string) and ``breaking_notes`` (list of
    ``BREAKING CHANGE`` footer values).  Non-conventional messages get
    ``conventional=False``, ``type=None``, ``scope=None``, ``breaking=False``
    and their first line as ``subject``.

    Raises :class:`TypeError` for non-string input and :class:`ValueError`
    for empty or whitespace-only messages.
    """
    text = _check_message(message)
    lines = text.split("\n")
    header = lines[0].strip()
    header_match = _HEADER_RE.match(header)

    body_lines: list[str] = []
    notes: list[str] = []
    current: int | None = None
    in_footers = False
    for line in lines[1:]:
        footer = _FOOTER_RE.match(line.strip())
        if footer is not None and header_match is not None:
            notes.append(footer.group("value").strip())
            current = len(notes) - 1
            in_footers = True
        elif not line.strip():
            current = None
        elif in_footers and current is not None:
            notes[current] = (notes[current] + " " + line.strip()).strip()
        elif not in_footers:
            body_lines.append(line)
        else:
            current = None
            body_lines.append(line)
    body = "\n".join(body_lines).strip()

    if header_match is None:
        return {
            "conventional": False,
            "type": None,
            "scope": None,
            "breaking": False,
            "subject": header,
            "body": body,
            "breaking_notes": [],
        }
    return {
        "conventional": True,
        "type": header_match.group("type").lower(),
        "scope": header_match.group("scope"),
        "breaking": header_match.group("bang") is not None or bool(notes),
        "subject": header_match.group("subject").strip(),
        "body": body,
        "breaking_notes": notes,
    }


def _parse_version(version: object) -> tuple[int, int, int]:
    if not isinstance(version, str):
        raise TypeError("version must be a str")
    match = _VERSION_RE.match(version.strip())
    if match is None:
        raise ValueError(
            f"invalid version {version!r} (expected MAJOR.MINOR.PATCH)"
        )
    return (
        int(match.group("major")),
        int(match.group("minor")),
        int(match.group("patch")),
    )


def _check_commits(commits: object) -> list[dict[str, Any]]:
    if isinstance(commits, (str, bytes)) or not isinstance(commits, (list, tuple)):
        raise TypeError("commits must be a list of commit messages")
    return [parse_commit(message) for message in commits]


def _level_for(parsed: dict[str, Any], major_is_zero: bool) -> str:
    if not parsed["conventional"]:
        return "none"
    if parsed["breaking"]:
        return "minor" if major_is_zero else "major"
    if parsed["type"] == "feat":
        return "minor"
    if parsed["type"] == "fix":
        return "patch"
    return "none"


def _bump_level(base: tuple[int, int, int], parsed: list[dict[str, Any]]) -> str:
    major_is_zero = base[0] == 0
    level = "none"
    for item in parsed:
        candidate = _level_for(item, major_is_zero)
        if _LEVEL_RANK[candidate] > _LEVEL_RANK[level]:
            level = candidate
    return level


def _apply_bump(base: tuple[int, int, int], level: str) -> tuple[int, int, int]:
    major, minor, patch = base
    if level == "major":
        return (major + 1, 0, 0)
    if level == "minor":
        return (major, minor + 1, 0)
    if level == "patch":
        return (major, minor, patch + 1)
    return base


def _format(version: tuple[int, int, int]) -> str:
    return f"{version[0]}.{version[1]}.{version[2]}"


def next_version(base_version: str, commits: list[str]) -> str:
    """Return the next ``MAJOR.MINOR.PATCH`` version for ``commits``.

    ``base_version`` may carry a leading ``v``; the result never does.  When no
    commit is releasable the normalized base version is returned.

    Raises :class:`TypeError` / :class:`ValueError` for malformed input.
    """
    base = _parse_version(base_version)
    parsed = _check_commits(commits)
    return _format(_apply_bump(base, _bump_level(base, parsed)))


def _entry(parsed: dict[str, Any]) -> str:
    if parsed["conventional"] and parsed["scope"] is not None:
        return f"- **{parsed['scope']}:** {parsed['subject']}"
    return f"- {parsed['subject']}"


def render_release_notes(version: str, commits: list[str]) -> str:
    """Render grouped Markdown release notes for ``version``.

    The output starts with ``## <version>`` (normalized, no leading ``v``),
    followed by one ``###`` section per non-empty group in the order Breaking
    Changes, Features, Bug Fixes, Other Changes.  A commit that is breaking
    appears only under Breaking Changes.  When there are no commits the body
    is ``_No notable changes._``.
    """
    normalized = _format(_parse_version(version))
    parsed = _check_commits(commits)
    groups: dict[str, list[str]] = {key: [] for key, _ in _SECTIONS}
    for item in parsed:
        if item["breaking"]:
            key = "breaking"
        elif item["conventional"] and item["type"] == "feat":
            key = "feat"
        elif item["conventional"] and item["type"] == "fix":
            key = "fix"
        else:
            key = "other"
        groups[key].append(_entry(item))

    lines = [f"## {normalized}", ""]
    rendered = False
    for key, title in _SECTIONS:
        if not groups[key]:
            continue
        rendered = True
        lines.extend([f"### {title}", ""])
        lines.extend(groups[key])
        lines.append("")
    if not rendered:
        lines.extend(["_No notable changes._", ""])
    return "\n".join(lines).rstrip("\n") + "\n"


def build_release(base_version: str, commits: list[str]) -> dict[str, Any]:
    """Compute the release for ``commits`` on top of ``base_version``.

    Returns a dict with ``version`` (next version), ``bump`` (``major``,
    ``minor``, ``patch`` or ``none``) and ``markdown`` (release notes rendered
    for the next version).
    """
    base = _parse_version(base_version)
    parsed = _check_commits(commits)
    level = _bump_level(base, parsed)
    version = _format(_apply_bump(base, level))
    return {
        "version": version,
        "bump": level,
        "markdown": render_release_notes(version, commits),
    }
