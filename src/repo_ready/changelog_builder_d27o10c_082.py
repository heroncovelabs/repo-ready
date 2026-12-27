"""Conventional Commits parsing and deterministic SemVer release builder.

- :func:`parse_commit` parses one commit message into its Conventional Commits
  parts (``type``, optional ``scope``, breaking ``!`` marker, ``BREAKING CHANGE``
  footer, ``subject``).  Messages that do not follow the convention are returned
  with ``conventional=False`` instead of raising.
- :func:`next_version` computes the next semantic version from a base version
  and a list of commit messages, honouring the pre-1.0 (``0.x``) rules.
- :func:`render_release_notes` renders grouped Markdown release notes ordered as
  breaking changes, features, fixes and other changes.
"""

from __future__ import annotations

import re
from typing import Any, Iterable

__all__ = ["parse_commit", "next_version", "render_release_notes", "build_release"]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9_-]*)"
    r"(?:\((?P<scope>[^()\r\n]*)\))?"
    r"(?P<breaking>!)?"
    r": ?(?P<subject>.*)$"
)
_FOOTER_RE = re.compile(
    r"^(?P<token>BREAKING[ -]CHANGE|[A-Za-z][A-Za-z0-9_-]*)(?::[ \t]*| #)(?P<value>.*)$"
)
_SEMVER_RE = re.compile(
    r"^(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)$"
)

_SECTIONS: tuple[tuple[str, str], ...] = (
    ("feat", "Features"),
    ("fix", "Fixes"),
)
_PATCH_TYPES = frozenset({"fix", "perf", "revert"})


def _parse_semver(version: str) -> tuple[int, int, int]:
    if not isinstance(version, str):
        raise TypeError("version must be a str")
    match = _SEMVER_RE.match(version.strip())
    if match is None:
        raise ValueError(f"invalid semantic version: {version!r}")
    return (int(match.group("major")), int(match.group("minor")), int(match.group("patch")))


def parse_commit(message: str) -> dict[str, Any]:
    """Parse a commit ``message`` following the Conventional Commits spec.

    Returns a dict with keys ``type``, ``scope``, ``breaking`` (bool, true for a
    ``!`` marker or a ``BREAKING CHANGE`` footer), ``subject``, ``body``,
    ``footers`` (list of ``(token, value)`` pairs) and ``conventional`` (bool).
    Non-conventional messages get ``type``/``scope`` set to ``None``,
    ``breaking`` False and ``subject`` set to the first line.

    Raises :class:`TypeError` for non-string input and :class:`ValueError` for
    an empty or whitespace-only message.
    """
    if not isinstance(message, str):
        raise TypeError("message must be a str")
    text = message.replace("\r\n", "\n").strip("\n")
    if not text.strip():
        raise ValueError("commit message must not be empty")

    lines = text.split("\n")
    header = lines[0].strip()
    rest = lines[1:]

    body_lines = [line for line in rest]
    # Trim leading/trailing blank lines of the remainder.
    while body_lines and not body_lines[0].strip():
        body_lines.pop(0)
    while body_lines and not body_lines[-1].strip():
        body_lines.pop()

    footers: list[tuple[str, str]] = []
    body_paragraph: list[str] = []
    current: tuple[str, str] | None = None
    in_footers = False
    for raw in body_lines:
        line = raw.rstrip()
        if not line.strip() and not in_footers:
            body_paragraph.append("")
            current = None
            continue
        footer = _FOOTER_RE.match(line)
        if footer is not None and (not line[:1].isspace()) and (
            in_footers or not body_paragraph or body_paragraph[-1] == ""
        ):
            in_footers = True
            current = (footer.group("token").replace(" ", "-"), footer.group("value").strip())
            footers.append(current)
            continue
        if in_footers and current is not None and line[:1].isspace():
            current = (current[0], (current[1] + "\n" + line.strip()).strip())
            footers[-1] = current
            continue
        if in_footers:
            # Continuation text that is not a footer: treat as part of body.
            in_footers = False
            current = None
        body_paragraph.append(line)

    body = "\n".join(body_paragraph).strip()

    header_match = _HEADER_RE.match(header)
    if header_match is None:
        return {
            "type": None,
            "scope": None,
            "breaking": False,
            "subject": header,
            "body": body,
            "footers": footers,
            "conventional": False,
        }

    breaking = header_match.group("breaking") is not None or any(
        token in ("BREAKING-CHANGE", "BREAKING CHANGE") for token, _ in footers
    )
    scope = header_match.group("scope")
    return {
        "type": header_match.group("type").lower(),
        "scope": scope.strip() if scope is not None else None,
        "breaking": breaking,
        "subject": header_match.group("subject").strip(),
        "body": body,
        "footers": footers,
        "conventional": True,
    }


def _bump_kind(parsed: dict[str, Any], version: tuple[int, int, int]) -> str | None:
    """Return the bump level (``major``/``minor``/``patch``) a commit requires."""
    if parsed["breaking"]:
        return "major"
    if not parsed["conventional"]:
        return None
    if parsed["type"] == "feat":
        return "minor"
    if parsed["type"] in _PATCH_TYPES:
        return "patch"
    return None


def next_version(base_version: str, commits: Iterable[str]) -> str:
    """Compute the next SemVer version after ``base_version`` given ``commits``.

    Rules:

    - a breaking change bumps major, or minor while the major version is ``0``
      (pre-1.0 breaking changes are minor bumps, per SemVer section 4);
    - a ``feat`` bumps minor, or patch while the major version is ``0``;
    - a ``fix``/``perf``/``revert`` bumps patch;
    - non-conventional commits and other types do not bump anything.

    When nothing bumps, ``base_version`` is returned unchanged.  Lower-level
    bumps are reset as higher ones apply (``1.2.3`` + major -> ``2.0.0``).

    Raises :class:`TypeError` / :class:`ValueError` for a malformed base
    version or non-string commit messages, and propagates
    :func:`parse_commit` errors for empty messages.
    """
    version = _parse_semver(base_version)
    major, minor, patch = version
    level = None
    order = {"major": 3, "minor": 2, "patch": 1}
    for message in commits:
        parsed = parse_commit(message)
        kind = _bump_kind(parsed, version)
        if kind is None:
            continue
        if kind == "major" and major == 0:
            kind = "minor"
        elif kind == "minor" and major == 0:
            kind = "patch"
        if level is None or order[kind] > order[level]:
            level = kind

    if level is None:
        return base_version.strip()
    if level == "major":
        return f"{major + 1}.0.0"
    if level == "minor":
        return f"{major}.{minor + 1}.0"
    return f"{major}.{minor}.{patch + 1}"


def _describe(parsed: dict[str, Any]) -> str:
    scope = f"**{parsed['scope']}:** " if parsed["scope"] else ""
    return f"- {scope}{parsed['subject']}"


def render_release_notes(version: str, commits: Iterable[str]) -> str:
    """Render deterministic Markdown release notes for ``version``.

    Sections, in order: ``Breaking Changes``, ``Features``, ``Fixes``,
    ``Other Changes``.  Within each section entries keep the input order.
    Empty sections are omitted.  Non-conventional commits go under
    ``Other Changes``.  The output always starts with ``## <version>``.

    Raises :class:`TypeError`/:class:`ValueError` for a malformed version.
    """
    _parse_semver(version)
    breaking: list[str] = []
    features: list[str] = []
    fixes: list[str] = []
    other: list[str] = []
    for message in commits:
        parsed = parse_commit(message)
        if parsed["breaking"]:
            breaking.append(_describe(parsed))
            continue
        if parsed["type"] == "feat":
            features.append(_describe(parsed))
        elif parsed["type"] == "fix":
            fixes.append(_describe(parsed))
        else:
            other.append(_describe(parsed))

    lines = [f"## {version.strip()}"]
    for title, entries in (
        ("Breaking Changes", breaking),
        ("Features", features),
        ("Fixes", fixes),
        ("Other Changes", other),
    ):
        if entries:
            lines.append("")
            lines.append(f"### {title}")
            lines.append("")
            lines.extend(entries)
    return "\n".join(lines) + "\n"


def build_release(base_version: str, commits: Iterable[str]) -> dict[str, Any]:
    """Return ``{"version", "previous", "bump", "notes"}`` for a release.

    ``bump`` is ``"none"`` when no commit requires a release, in which case
    ``version`` equals ``previous``.
    """
    commit_list = list(commits)
    new_version = next_version(base_version, commit_list)
    previous = base_version.strip()
    if new_version == previous:
        bump = "none"
    else:
        old = _parse_semver(previous)
        new = _parse_semver(new_version)
        if new[0] != old[0]:
            bump = "major"
        elif new[1] != old[1]:
            bump = "minor"
        else:
            bump = "patch"
    return {
        "version": new_version,
        "previous": previous,
        "bump": bump,
        "notes": render_release_notes(new_version, commit_list),
    }
