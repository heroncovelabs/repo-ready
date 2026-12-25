"""Conventional Commits parser and deterministic SemVer release builder.

- :func:`parse_commit` splits one commit message into ``type``, ``scope``,
  the ``!`` breaking marker, the ``BREAKING CHANGE`` footer(s) and the
  ``subject``.  Messages that do not follow the convention are returned with
  ``conventional`` set to ``False`` instead of raising.
- :func:`determine_bump` and :func:`next_version` compute the next
  ``MAJOR.MINOR.PATCH`` version from a base version and a list of commit
  messages.  Breaking changes bump the major version; features bump the minor
  version; fixes bump the patch version.  Before 1.0.0 (``0.x``) a breaking
  change bumps the minor version and a feature bumps the patch version, so
  the public API never jumps to ``1.0.0`` on its own.
- :func:`render_release_notes` renders grouped Markdown release notes in the
  fixed order: breaking changes, features, fixes, other changes.

Everything is pure and deterministic: no clock, no environment, and the
output depends only on the arguments.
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
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()\r\n]+)\))?"
    r"(?P<bang>!)?"
    r": (?P<subject>\S.*)$"
)
_FOOTER_RE = re.compile(r"^(?P<token>BREAKING[ -]CHANGE): ?(?P<text>.*)$")
_SEMVER_RE = re.compile(r"^(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)$")
_BUMP_ORDER = {"patch": 1, "minor": 2, "major": 3}
_GROUPS = (
    ("breaking", "Breaking Changes"),
    ("feat", "Features"),
    ("fix", "Fixes"),
    ("other", "Other Changes"),
)


def _check_message(message: Any) -> str:
    if not isinstance(message, str):
        raise TypeError("commit message must be a str")
    text = message.replace("\r\n", "\n").strip("\n")
    if not text.strip():
        raise ValueError("commit message must not be empty")
    return text


def parse_commit(message: str) -> dict[str, Any]:
    """Parse one commit ``message`` following the Conventional Commits format.

    Returns a dict with keys:

    - ``conventional``: ``True`` when the header matches ``type(scope)!: subject``.
    - ``type``: lowercased commit type, or ``None`` when not conventional.
    - ``scope``: scope text, or ``None`` when absent or not conventional.
    - ``breaking``: ``True`` for a ``!`` marker or a ``BREAKING CHANGE`` footer.
    - ``breaking_notes``: list of ``BREAKING CHANGE`` footer descriptions.
    - ``subject``: the header description (for non-conventional messages, the
      whole first line, stripped).
    - ``body``: the text between the header and the footers, stripped
      (empty string when absent).

    Raises :class:`TypeError` for a non-string message and :class:`ValueError`
    for an empty or whitespace-only message.
    """
    text = _check_message(message)
    lines = text.split("\n")
    header = lines[0].strip()
    match = _HEADER_RE.match(header)
    if match is None or not match.group("subject").strip():
        return {
            "conventional": False,
            "type": None,
            "scope": None,
            "breaking": False,
            "breaking_notes": [],
            "subject": header,
            "body": "\n".join(lines[1:]).strip(),
        }

    body_lines: list[str] = []
    breaking_notes: list[str] = []
    in_footer = False
    for raw in lines[1:]:
        footer = _FOOTER_RE.match(raw)
        if footer is not None:
            breaking_notes.append(footer.group("text").strip())
            in_footer = True
            continue
        if in_footer and raw.strip():
            # A non-blank line right after a BREAKING CHANGE footer continues it.
            breaking_notes[-1] = f"{breaking_notes[-1]} {raw.strip()}".strip()
            continue
        in_footer = False
        body_lines.append(raw)

    scope = match.group("scope")
    return {
        "conventional": True,
        "type": match.group("type").lower(),
        "scope": scope.strip() if scope is not None else None,
        "breaking": match.group("bang") is not None or bool(breaking_notes),
        "breaking_notes": breaking_notes,
        "subject": match.group("subject").strip(),
        "body": "\n".join(body_lines).strip(),
    }


def parse_version(version: str) -> tuple[int, int, int]:
    """Parse ``MAJOR.MINOR.PATCH`` (optionally prefixed with ``v``).

    Raises :class:`TypeError` for a non-string and :class:`ValueError` for
    anything that is not a plain three-part numeric version without leading
    zeros.
    """
    if not isinstance(version, str):
        raise TypeError("version must be a str")
    text = version[1:] if version[:1] in ("v", "V") else version
    match = _SEMVER_RE.match(text)
    if match is None:
        raise ValueError(f"invalid semantic version: {version!r}")
    return (int(match.group("major")), int(match.group("minor")), int(match.group("patch")))


def _commit_bump(parsed: dict[str, Any]) -> str | None:
    if not parsed["conventional"]:
        return None
    if parsed["breaking"]:
        return "major"
    if parsed["type"] == "feat":
        return "minor"
    if parsed["type"] == "fix":
        return "patch"
    return None


def determine_bump(commits: Iterable[str], base_version: str) -> str | None:
    """Return the strongest bump ``"major"``, ``"minor"`` or ``"patch"``.

    ``base_version`` is validated with :func:`parse_version`.  Non-conventional
    commits and conventional types other than ``feat``/``fix`` (for example
    ``docs`` or ``chore``) do not trigger a release.  Returns ``None`` when no
    commit warrants a release.  Raises :class:`TypeError` if ``commits`` is
    not an iterable of strings (propagated from :func:`parse_commit`).
    """
    parse_version(base_version)
    if isinstance(commits, str):
        raise TypeError("commits must be an iterable of str, not a single str")
    strongest: str | None = None
    for message in commits:
        bump = _commit_bump(parse_commit(message))
        if bump is not None and (
            strongest is None or _BUMP_ORDER[bump] > _BUMP_ORDER[strongest]
        ):
            strongest = bump
    return strongest


def next_version(base_version: str, commits: Iterable[str]) -> str | None:
    """Return the next version string after ``base_version``, or ``None``.

    ``None`` means no commit warrants a release (see :func:`determine_bump`).
    Pre-1.0 rules apply while the major version is ``0``:

    - a breaking change bumps the minor version (``0.2.3`` -> ``0.3.0``);
    - a feature or fix bumps the patch version (``0.2.3`` -> ``0.2.4``).

    From ``1.0.0`` on: breaking -> major, feature -> minor, fix -> patch,
    each resetting the lower parts to zero.
    """
    bump = determine_bump(commits, base_version)
    if bump is None:
        return None
    major, minor, patch = parse_version(base_version)
    if major == 0:
        if bump == "major":
            return f"0.{minor + 1}.0"
        return f"0.{minor}.{patch + 1}"
    if bump == "major":
        return f"{major + 1}.0.0"
    if bump == "minor":
        return f"{major}.{minor + 1}.0"
    return f"{major}.{minor}.{patch + 1}"


def _entry(parsed: dict[str, Any]) -> str:
    if parsed["scope"]:
        return f"- **{parsed['scope']}**: {parsed['subject']}"
    return f"- {parsed['subject']}"


def render_release_notes(version: str, commits: Iterable[str]) -> str:
    """Render grouped Markdown release notes for ``version``.

    The heading is ``## [version]`` (``version`` is validated with
    :func:`parse_version`, a ``v`` prefix is dropped).  Sections appear in
    this order, and empty sections are omitted: ``### Breaking Changes``,
    ``### Features``, ``### Fixes``, ``### Other Changes``.  A breaking commit
    is listed only under breaking changes.  Non-conventional commits and other
    types go under other changes.  Entries keep the input order.  The output
    ends with a single newline.

    Raises :class:`TypeError` if ``commits`` is a single string or contains
    non-strings, and :class:`ValueError` for empty commit messages.
    """
    major, minor, patch = parse_version(version)
    if isinstance(commits, str):
        raise TypeError("commits must be an iterable of str, not a single str")
    groups: dict[str, list[str]] = {key: [] for key, _ in _GROUPS}
    for message in commits:
        parsed = parse_commit(message)
        if parsed["conventional"] and parsed["breaking"]:
            key = "breaking"
        elif parsed["type"] == "feat":
            key = "feat"
        elif parsed["type"] == "fix":
            key = "fix"
        else:
            key = "other"
        groups[key].append(_entry(parsed))

    lines = [f"## [{major}.{minor}.{patch}]", ""]
    if not any(groups.values()):
        lines.append("_No changes._")
        lines.append("")
    for key, title in _GROUPS:
        if not groups[key]:
            continue
        lines.append(f"### {title}")
        lines.append("")
        lines.extend(groups[key])
        lines.append("")
    return "\n".join(lines).rstrip("\n") + "\n"
