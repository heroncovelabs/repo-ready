"""Conventional Commits parsing, SemVer next-version and release notes.

Pure standard library, deterministic: the same inputs always produce the same
output.  The main entry points are:

- :func:`parse_commit` - parse one commit message into a :class:`ParsedCommit`
  (type, optional scope, ``!`` breaking marker, ``BREAKING CHANGE`` footer,
  subject).  Messages that do not follow the convention are returned with
  ``conventional=False`` and no type.
- :func:`next_version` / :func:`bump_level` - compute the next SemVer version
  from a base ``MAJOR.MINOR.PATCH`` version and a list of commits.
- :func:`render_release_notes` - render grouped Markdown release notes in the
  order: breaking changes, features, fixes, other changes.
- :func:`build_release` - combine the above into one result.

Bump rules
----------
* A breaking commit bumps MAJOR, or MINOR while the version is ``0.x``.
* A ``feat`` commit bumps MINOR (also in ``0.x``).
* A ``fix`` commit bumps PATCH.
* Any other commit does not bump the version.
* A bump resets the lower components (``1.2.3`` + minor -> ``1.3.0``).
* A ``0.x`` version never jumps to ``1.0.0`` on its own.  Going to ``1.0.0``
  requires a breaking change in the ``0.x`` series, which is what makes the
  pre-1.0 rule stable: ``0.2.3`` + breaking -> ``0.3.0``.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

__all__ = [
    "ParsedCommit",
    "build_release",
    "bump_level",
    "next_version",
    "parse_commit",
    "parse_version",
    "render_release_notes",
]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9_-]*)"
    r"(?:\((?P<scope>[^()\r\n]*)\))?"
    r"(?P<bang>!)?"
    r": (?P<description>\S.*)$"
)
_FOOTER_RE = re.compile(
    r"^(?P<token>[A-Za-z][A-Za-z0-9-]*|BREAKING[ -]CHANGE)(?::[ \t]+| #)(?P<value>.*)$"
)
_VERSION_RE = re.compile(r"^v?(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)$")

_BUMP_ORDER = {None: 0, "patch": 1, "minor": 2, "major": 3}

# Release-note sections, in output order.
_SECTIONS: tuple[tuple[str, str], ...] = (
    ("breaking", "Breaking Changes"),
    ("feat", "Features"),
    ("fix", "Fixes"),
    ("other", "Other Changes"),
)


@dataclass(frozen=True)
class ParsedCommit:
    """One parsed commit message.

    ``type`` and ``scope`` are lower-cased type / verbatim scope (``None`` when
    absent).  ``conventional`` is ``False`` for messages that do not follow the
    Conventional Commits header format; their ``type`` is ``None`` and
    ``description`` is the whole subject line.  ``breaking`` is true when the
    header has ``!`` or a ``BREAKING CHANGE`` / ``BREAKING-CHANGE`` footer.
    ``breaking_note`` holds the footer text, if any.
    """

    raw: str
    subject: str
    conventional: bool
    type: str | None = None
    scope: str | None = None
    description: str = ""
    breaking: bool = False
    breaking_note: str | None = None
    body: str = ""
    footers: tuple[tuple[str, str], ...] = field(default_factory=tuple)


def parse_commit(message: str) -> ParsedCommit:
    """Parse a commit message.  Never raises; unknown shapes are non-conventional."""
    text = (message or "").replace("\r\n", "\n").replace("\r", "\n").strip("\n")
    lines = text.split("\n") if text else [""]
    subject = lines[0].strip()
    rest = lines[1:]

    # Body is everything after the first blank line; footers are read from the
    # trailing block of the message (the part after the body paragraph).
    footers: list[tuple[str, str]] = []
    body_lines: list[str] = []
    in_body = False
    for line in rest:
        if not in_body and line.strip() == "":
            in_body = True
            continue
        if not in_body:
            continue
        match = _FOOTER_RE.match(line)
        if match:
            footers.append((match.group("token"), match.group("value").strip()))
        elif footers and line[:1] in (" ", "\t") and line.strip():
            # Continuation of the previous footer value.
            token, value = footers[-1]
            footers[-1] = (token, (value + " " + line.strip()).strip())
        else:
            body_lines.append(line)
    body = "\n".join(body_lines).strip()

    header = _HEADER_RE.match(subject)
    if header is None:
        return ParsedCommit(raw=message, subject=subject, conventional=False,
                            description=subject, body=body, footers=tuple(footers))

    breaking_note: str | None = None
    for token, value in footers:
        if re.fullmatch(r"BREAKING[ -]CHANGE", token):
            breaking_note = value
            break
    breaking = bool(header.group("bang")) or breaking_note is not None

    scope = header.group("scope")
    return ParsedCommit(
        raw=message,
        subject=subject,
        conventional=True,
        type=header.group("type").lower(),
        scope=scope.strip() if scope is not None else None,
        description=header.group("description").strip(),
        breaking=breaking,
        breaking_note=breaking_note,
        body=body,
        footers=tuple(footers),
    )


def parse_version(version: str) -> tuple[int, int, int]:
    """Parse ``MAJOR.MINOR.PATCH`` (optional ``v`` prefix) into integers."""
    match = _VERSION_RE.match((version or "").strip())
    if match is None:
        raise ValueError(f"not a MAJOR.MINOR.PATCH version: {version!r}")
    return int(match.group("major")), int(match.group("minor")), int(match.group("patch"))


def bump_level(commits: Iterable[ParsedCommit | str], base: str | None = None) -> str | None:
    """Return ``"major"``, ``"minor"``, ``"patch"`` or ``None`` for the commits.

    Plain strings are parsed with :func:`parse_commit` first.  ``base`` only
    matters for the pre-1.0 rule: a breaking change on ``0.x`` is a minor bump.
    """
    pre_1_0 = False
    if base is not None:
        pre_1_0 = parse_version(base)[0] == 0
    level: str | None = None
    for item in commits:
        commit = item if isinstance(item, ParsedCommit) else parse_commit(item)
        if commit.breaking:
            candidate = "minor" if pre_1_0 else "major"
        elif commit.conventional and commit.type == "feat":
            candidate = "minor"
        elif commit.conventional and commit.type == "fix":
            candidate = "patch"
        else:
            candidate = None
        if _BUMP_ORDER[candidate] > _BUMP_ORDER[level]:
            level = candidate
    return level


def next_version(base: str, commits: Iterable[ParsedCommit | str]) -> str | None:
    """Return the next ``MAJOR.MINOR.PATCH`` version, or ``None`` if nothing releasable.

    ``None`` means no commit calls for a release (for example only ``chore``
    or non-conventional commits), so the caller should not cut one.
    """
    major, minor, patch = parse_version(base)
    level = bump_level(commits, base=f"{major}.{minor}.{patch}")
    if level is None:
        return None
    if level == "major":
        return f"{major + 1}.0.0"
    if level == "minor":
        return f"{major}.{minor + 1}.0"
    return f"{major}.{minor}.{patch + 1}"


def _entry(commit: ParsedCommit) -> str:
    text = commit.description
    if commit.scope:
        text = f"**{commit.scope}**: {text}"
    if commit.breaking and commit.breaking_note:
        text = f"{text} (BREAKING CHANGE: {commit.breaking_note})"
    return f"- {text}"


def _section_of(commit: ParsedCommit) -> str:
    if commit.breaking:
        return "breaking"
    if commit.conventional and commit.type == "feat":
        return "feat"
    if commit.conventional and commit.type == "fix":
        return "fix"
    return "other"


def render_release_notes(
    commits: Iterable[ParsedCommit | str],
    version: str | None = None,
    release_date: str | None = None,
) -> str:
    """Render grouped Markdown release notes.

    Sections appear in the order breaking changes, features, fixes, other
    changes; empty sections are omitted.  Within a section commits keep their
    input order, so output is deterministic for a given input.  A breaking
    commit is listed once, under Breaking Changes.
    """
    groups: dict[str, list[str]] = {key: [] for key, _ in _SECTIONS}
    for item in commits:
        commit = item if isinstance(item, ParsedCommit) else parse_commit(item)
        groups[_section_of(commit)].append(_entry(commit))

    lines: list[str] = []
    if version is not None:
        heading = f"## {version}"
        if release_date is not None:
            heading += f" - {release_date}"
        lines.append(heading)
    for key, title in _SECTIONS:
        if not groups[key]:
            continue
        if lines:
            lines.append("")
        lines.append(f"### {title}")
        lines.append("")
        lines.extend(groups[key])
    return "\n".join(lines) + "\n" if lines else ""


def build_release(
    base_version: str,
    messages: Iterable[str],
    release_date: str | None = None,
) -> dict[str, Any]:
    """Compute the next version and its release notes for ``messages``.

    Returns a dict with ``bump`` (level or ``None``), ``version`` (next version
    or ``None``) and ``notes`` (Markdown).  When nothing is releasable,
    ``version`` is ``None`` and ``notes`` is an empty string.
    """
    commits = [parse_commit(message) for message in messages]
    bump = bump_level(commits, base=base_version)
    version = next_version(base_version, commits)
    notes = render_release_notes(commits, version=version, release_date=release_date) if version else ""
    return {"bump": bump, "version": version, "notes": notes}
