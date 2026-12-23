"""Conventional Commits parser and SemVer changelog / next-version builder.

Unlike :mod:`repo_ready.release_notes`, which reads subject lines only, this
module reads whole commit messages (for example the NUL-separated output of
``git log -z --format=%B``), so ``BREAKING CHANGE`` footers are honoured and
commits that do not follow the convention are kept as "other" changes.

Version bump rules:

========================  ==============  ===============
Highest change            ``1.0.0`` on    ``0.x``
========================  ==============  ===============
breaking (``!``/footer)   major           minor
``feat``                  minor           minor
anything else             patch           patch
no commits                unchanged       unchanged
========================  ==============  ===============

A ``0.x`` version is never promoted to ``1.0.0`` automatically.

Everything here is pure and deterministic: no clock, environment, filesystem
or subprocess access.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "Commit",
    "Release",
    "build_release",
    "next_version",
    "parse_commit",
    "render_release_notes",
]

_HEADER_RE = re.compile(
    r"(?P<type>[A-Za-z][A-Za-z0-9_-]*)"
    r"(?:\((?P<scope>[^()]*)\))?"
    r"(?P<bang>!)?"
    r":[ \t]+(?P<subject>\S.*)"
)
# A footer is ``Token: value`` or ``Token #value``; ``BREAKING CHANGE`` is the
# only token that may contain a space.
_FOOTER_RE = re.compile(
    r"(?P<token>BREAKING CHANGE|[A-Za-z][A-Za-z0-9-]*)"
    r"(?::(?=\s|$)| #)[ \t]*(?P<value>.*)"
)
_BREAKING_TOKENS = frozenset({"BREAKING CHANGE", "BREAKING-CHANGE"})

# Official grammar from https://semver.org/, plus an optional leading ``v``.
_NUMBER = r"(?:0|[1-9][0-9]*)"
_PRERELEASE_ID = rf"(?:{_NUMBER}|[0-9]*[A-Za-z-][0-9A-Za-z-]*)"
_SEMVER_RE = re.compile(
    rf"v?(?P<major>{_NUMBER})\.(?P<minor>{_NUMBER})\.(?P<patch>{_NUMBER})"
    rf"(?:-(?P<prerelease>{_PRERELEASE_ID}(?:\.{_PRERELEASE_ID})*))?"
    r"(?:\+[0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*)?"
)

_SECTIONS = ("Breaking Changes", "Features", "Fixes", "Other Changes")


@dataclass(frozen=True)
class Commit:
    """One parsed commit message.

    ``type`` is lower-cased, and is ``None`` for a non-conventional commit, in
    which case ``subject`` is the whole first line.  ``breaking_description``
    is the text of the ``BREAKING CHANGE`` footer(s), or ``None`` if there is
    no footer with text.
    """

    subject: str
    type: str | None = None
    scope: str | None = None
    breaking: bool = False
    breaking_description: str | None = None

    @property
    def section(self) -> str:
        """Return the release notes section this commit belongs to."""
        if self.breaking:
            return "Breaking Changes"
        if self.type == "feat":
            return "Features"
        if self.type == "fix":
            return "Fixes"
        return "Other Changes"


@dataclass(frozen=True)
class Release:
    """The result of :func:`build_release`."""

    version: str
    commits: tuple[Commit, ...]
    notes: str


def parse_commit(message: str) -> Commit | None:
    """Parse one full commit ``message``; return ``None`` if it is blank.

    Footers must be separated from the header by a blank line, as the
    specification requires.  A footer value runs until the next footer.

    Raises ``TypeError`` if ``message`` is not a string.
    """
    if not isinstance(message, str):
        raise TypeError(f"expected str, got {type(message).__name__}")
    lines = message.strip().replace("\r\n", "\n").split("\n")
    header = lines[0].strip()
    if not header:
        return None

    has_footer, description = _breaking_footer(lines[1:])
    match = _HEADER_RE.fullmatch(header)
    if match is None:
        return Commit(
            subject=header,
            breaking=has_footer,
            breaking_description=description,
        )
    return Commit(
        subject=match["subject"].strip(),
        type=match["type"].lower(),
        scope=(match["scope"] or "").strip() or None,
        breaking=has_footer or match["bang"] is not None,
        breaking_description=description,
    )


def next_version(base_version: str, commits: Iterable[Commit]) -> str:
    """Return the version that follows ``base_version`` given ``commits``.

    See the module docstring for the bump rules.  With no commits the base is
    returned without its ``v`` prefix and build metadata.  A pre-release base
    that already covers the required bump is finalised rather than bumped
    again (``1.3.0-rc.1`` plus a feature gives ``1.3.0``).

    Raises ``ValueError`` if ``base_version`` is not a semantic version.
    """
    match = (
        _SEMVER_RE.fullmatch(base_version.strip())
        if isinstance(base_version, str)
        else None
    )
    if match is None:
        raise ValueError(f"not a semantic version: {base_version!r}")
    major, minor, patch = (int(match[part]) for part in ("major", "minor", "patch"))
    core = f"{major}.{minor}.{patch}"
    prerelease = match["prerelease"]

    sections = {commit.section for commit in commits}
    if not sections:
        return f"{core}-{prerelease}" if prerelease else core

    if "Breaking Changes" in sections and major > 0:
        if prerelease and minor == patch == 0:
            return core
        return f"{major + 1}.0.0"
    if sections & {"Breaking Changes", "Features"}:
        if prerelease and patch == 0:
            return core
        return f"{major}.{minor + 1}.0"
    return core if prerelease else f"{major}.{minor}.{patch + 1}"


def render_release_notes(version: str, commits: Iterable[Commit]) -> str:
    """Render Markdown release notes for ``version``.

    Sections appear in the order Breaking Changes, Features, Fixes, Other
    Changes; empty ones are omitted.  Commits keep their input order within a
    section, and each commit is listed exactly once.
    """
    grouped: dict[str, list[str]] = {title: [] for title in _SECTIONS}
    for commit in commits:
        grouped[commit.section].append(_render_commit(commit))

    blocks = [f"## {version}"]
    for title, entries in grouped.items():
        if entries:
            blocks.append(f"### {title}\n\n" + "\n".join(entries))
    if len(blocks) == 1:
        blocks.append("_No notable changes._")
    return "\n\n".join(blocks) + "\n"


def build_release(base_version: str, messages: Iterable[str]) -> Release:
    """Parse ``messages`` and build the next version and its release notes.

    Blank messages are ignored.  Raises ``TypeError`` if ``messages`` is a
    single string or contains a non-string, and ``ValueError`` if
    ``base_version`` is not a semantic version.
    """
    if isinstance(messages, str):
        raise TypeError("messages must be an iterable of strings, not a string")
    parsed = (parse_commit(message) for message in messages)
    commits = tuple(commit for commit in parsed if commit is not None)
    version = next_version(base_version, commits)
    return Release(version, commits, render_release_notes(version, commits))


def _breaking_footer(lines: list[str]) -> tuple[bool, str | None]:
    """Return whether ``lines`` hold a breaking footer, and its joined text."""
    values: list[list[str]] = []
    current: list[str] | None = None
    in_footers = False
    previous_blank = False
    for line in lines:
        match = _FOOTER_RE.fullmatch(line.rstrip())
        if match is not None and (in_footers or previous_blank):
            in_footers = True
            current = None
            if match["token"] in _BREAKING_TOKENS:
                current = [match["value"]]
                values.append(current)
        elif current is not None:
            current.append(line)
        previous_blank = not line.strip()

    texts = (" ".join(" ".join(value).split()) for value in values)
    return bool(values), "; ".join(text for text in texts if text) or None


def _render_commit(commit: Commit) -> str:
    text = commit.subject
    if commit.scope:
        text = f"**{commit.scope}:** {text}"
    if commit.breaking_description:
        text = f"{text} — {commit.breaking_description}"
    return f"- {text}"
