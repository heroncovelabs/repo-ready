"""Parse Conventional Commits and build SemVer release notes from them.

Pure standard library.  :func:`parse_commit` turns one commit message into a
:class:`ConventionalCommit`; messages whose header is not of the form
``type(scope)!: subject`` are kept with ``conventional=False`` so they still
show up under "Other Changes".

:func:`next_version` bumps a ``MAJOR.MINOR.PATCH`` base version from a list of
commit messages:

- any breaking change (``!`` after the type/scope, or a ``BREAKING CHANGE:`` /
  ``BREAKING-CHANGE:`` footer) bumps the major version;
- otherwise any ``feat`` bumps the minor version;
- otherwise any ``fix`` bumps the patch version;
- otherwise the version is unchanged.

Before 1.0.0 the public API is unstable, so a breaking change on ``0.y.z``
bumps the minor version instead of the major one; ``feat`` and ``fix`` keep
their usual minor and patch bumps.

:func:`render_release_notes` renders Markdown grouped into Breaking Changes,
Features, Bug Fixes and Other Changes, in that order.  Entries in each group
are sorted by scope and text so identical commit sets always render
identically regardless of their order.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

__all__ = [
    "MAJOR",
    "MINOR",
    "PATCH",
    "ConventionalCommit",
    "bump_level",
    "next_version",
    "parse_commit",
    "render_release_notes",
]

#: Bump levels, from most to least significant.
MAJOR = "major"
MINOR = "minor"
PATCH = "patch"

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()\s][^()]*)\))?"
    r"(?P<bang>!)?: (?P<subject>\S.*)$"
)
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE: (?P<value>.*)$")
_FOOTER_RE = re.compile(r"^(?:[A-Za-z0-9-]+: |[A-Za-z0-9-]+ #|BREAKING CHANGE: )")
_VERSION_RE = re.compile(r"^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")

_SECTIONS: tuple[str, ...] = ("Breaking Changes", "Features", "Bug Fixes", "Other Changes")


@dataclass(frozen=True)
class ConventionalCommit:
    """One parsed commit message.

    ``type`` is lower-cased and ``None`` for non-conventional messages, whose
    ``subject`` is their first line.  ``breaking_description`` holds the
    ``BREAKING CHANGE`` footer text, if any.
    """

    type: str | None
    scope: str | None
    subject: str
    breaking: bool = False
    breaking_description: str | None = None
    conventional: bool = True


def parse_commit(message: str) -> ConventionalCommit:
    """Parse ``message`` as a Conventional Commit."""
    lines = message.strip().splitlines()
    header = lines[0].strip() if lines else ""
    match = _HEADER_RE.match(header)
    if match is None:
        return ConventionalCommit(type=None, scope=None, subject=header, conventional=False)

    breaking_description = _breaking_footer(lines[1:])
    scope = match.group("scope")
    return ConventionalCommit(
        type=match.group("type").lower(),
        scope=scope.strip() if scope else None,
        subject=match.group("subject").strip(),
        breaking=bool(match.group("bang")) or breaking_description is not None,
        breaking_description=breaking_description,
    )


def _breaking_footer(body: Sequence[str]) -> str | None:
    """Return the ``BREAKING CHANGE`` footer value in ``body``, or ``None``.

    The value continues over following lines until the next footer token.
    """
    for index, line in enumerate(body):
        match = _BREAKING_FOOTER_RE.match(line)
        if match is None:
            continue
        parts = [match.group("value").strip()]
        for continuation in body[index + 1 :]:
            if _FOOTER_RE.match(continuation):
                break
            parts.append(continuation.strip())
        return " ".join(part for part in parts if part)
    return None


def bump_level(messages: Sequence[str]) -> str | None:
    """Return the SemVer bump :data:`MAJOR`, :data:`MINOR`, :data:`PATCH` or ``None``."""
    commits = [parse_commit(message) for message in messages]
    if any(commit.breaking for commit in commits):
        return MAJOR
    if any(commit.type == "feat" for commit in commits):
        return MINOR
    if any(commit.type == "fix" for commit in commits):
        return PATCH
    return None


def next_version(base: str, messages: Sequence[str]) -> str:
    """Return the version following ``base`` once ``messages`` are released.

    Raises :class:`ValueError` if ``base`` is not ``MAJOR.MINOR.PATCH``.
    """
    match = _VERSION_RE.match(base)
    if match is None:
        raise ValueError(f"invalid base version: {base!r}")
    major, minor, patch = (int(part) for part in match.groups())

    level = bump_level(messages)
    if level == MAJOR and major == 0:
        level = MINOR
    if level == MAJOR:
        return f"{major + 1}.0.0"
    if level == MINOR:
        return f"{major}.{minor + 1}.0"
    if level == PATCH:
        return f"{major}.{minor}.{patch + 1}"
    return base


def render_release_notes(version: str, messages: Sequence[str]) -> str:
    """Render Markdown release notes for ``version`` from ``messages``."""
    groups: dict[str, list[tuple[str, str]]] = {section: [] for section in _SECTIONS}
    for message in messages:
        commit = parse_commit(message)
        if not commit.subject:
            continue
        if commit.breaking:
            groups["Breaking Changes"].append(
                (commit.scope or "", commit.breaking_description or commit.subject)
            )
        elif commit.type == "feat":
            groups["Features"].append((commit.scope or "", commit.subject))
        elif commit.type == "fix":
            groups["Bug Fixes"].append((commit.scope or "", commit.subject))
        elif commit.conventional:
            groups["Other Changes"].append((commit.scope or "", f"{commit.type}: {commit.subject}"))
        else:
            groups["Other Changes"].append(("", commit.subject))

    lines = [f"## {version}"]
    for section in _SECTIONS:
        entries = sorted(groups[section])
        if not entries:
            continue
        lines += ["", f"### {section}", ""]
        lines += [f"- **{scope}:** {text}" if scope else f"- {text}" for scope, text in entries]
    if len(lines) == 1:
        lines += ["", "No notable changes."]
    return "\n".join(lines) + "\n"
