"""Conventional Commits parsing and deterministic SemVer release notes.

``parse_commit`` splits a commit message into its `Conventional Commits
<https://www.conventionalcommits.org/>`_ parts: type, optional scope, the
``!`` breaking marker, subject, body and a ``BREAKING CHANGE`` (or
``BREAKING-CHANGE``) footer.  Messages that do not follow the convention are
still returned, flagged with ``conventional=False``.

``next_version`` derives the next semantic version from a base version and
a list of commits:

- a breaking change bumps the major version (the minor version while the
  major version is ``0``);
- a ``feat`` commit bumps the minor version (the patch version while the
  major version is ``0``);
- a ``fix`` or ``perf`` commit bumps the patch version;
- anything else leaves the version unchanged.

``render_release_notes`` renders grouped Markdown with sections in a fixed
order (Breaking Changes, Features, Bug Fixes, Other Changes).  Entries within
a section are sorted by scope and subject, so the output does not depend on
the order of the input commits.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = ["Commit", "parse_commit", "next_version", "render_release_notes"]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()\s][^()]*)\))?"
    r"(?P<bang>!)?: (?P<subject>\S.*)$"
)
_FOOTER_RE = re.compile(
    r"^(?P<token>BREAKING[ -]CHANGE|[A-Za-z][A-Za-z0-9-]*)(?:: | #)(?P<value>.*)$"
)
_BREAKING_TOKENS = frozenset({"BREAKING CHANGE", "BREAKING-CHANGE"})
_VERSION_RE = re.compile(
    r"^v?(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)$"
)
_PATCH_TYPES = frozenset({"fix", "perf"})

_BREAKING_SECTION = "Breaking Changes"
_FEATURES_SECTION = "Features"
_FIXES_SECTION = "Bug Fixes"
_OTHER_SECTION = "Other Changes"
_SECTION_ORDER = (_BREAKING_SECTION, _FEATURES_SECTION, _FIXES_SECTION, _OTHER_SECTION)


@dataclass(frozen=True)
class Commit:
    """A parsed commit message.

    ``type`` and ``scope`` are ``None`` for non-conventional messages, whose
    ``subject`` is simply the first line of the message.
    """

    subject: str
    type: str | None = None
    scope: str | None = None
    breaking: bool = False
    breaking_description: str | None = None
    body: str = ""
    conventional: bool = False


def parse_commit(message: str) -> Commit:
    """Parse a single commit message into a :class:`Commit`."""
    lines = message.strip().splitlines()
    if not lines:
        return Commit(subject="")
    header = lines[0].strip()
    rest = lines[1:]
    match = _HEADER_RE.match(header)
    if match is None:
        return Commit(subject=header, body="\n".join(rest).strip())

    body, footers = _split_footers(rest)
    breaking_description = next(
        (value for token, value in footers if token in _BREAKING_TOKENS), None
    )
    scope = match.group("scope")
    return Commit(
        subject=match.group("subject").strip(),
        type=match.group("type").lower(),
        scope=scope.strip() if scope else None,
        breaking=bool(match.group("bang")) or breaking_description is not None,
        breaking_description=breaking_description,
        body=body,
        conventional=True,
    )


def _split_footers(lines: list[str]) -> tuple[str, list[tuple[str, str]]]:
    """Split the lines after the header into body text and footers.

    Footers live in the last paragraph, which must start with a footer
    token; following lines that are not themselves footers continue the
    previous footer's value.
    """
    paragraph_start = len(lines)
    while paragraph_start > 0 and lines[paragraph_start - 1].strip():
        paragraph_start -= 1
    paragraph = lines[paragraph_start:]
    if not paragraph or not _FOOTER_RE.match(paragraph[0]):
        return "\n".join(lines).strip(), []

    footers: list[tuple[str, list[str]]] = []
    for line in paragraph:
        match = _FOOTER_RE.match(line)
        if match:
            footers.append((match.group("token"), [match.group("value").strip()]))
        else:
            footers[-1][1].append(line.strip())
    body = "\n".join(lines[:paragraph_start]).strip()
    return body, [(token, "\n".join(value).strip()) for token, value in footers]


def next_version(base: str, commits: Iterable[Commit]) -> str:
    """Return the next version after ``base`` implied by ``commits``.

    ``base`` must be ``MAJOR.MINOR.PATCH`` with an optional ``v`` prefix,
    which is preserved in the result.  Raises :class:`ValueError` for any
    other format.
    """
    match = _VERSION_RE.match(base.strip())
    if match is None:
        raise ValueError(f"invalid base version: {base!r}")
    major, minor, patch = (int(match.group(name)) for name in ("major", "minor", "patch"))
    prefix = "v" if base.strip().startswith("v") else ""

    commits = list(commits)
    if any(commit.breaking for commit in commits):
        bump = "minor" if major == 0 else "major"
    elif any(commit.type == "feat" for commit in commits):
        bump = "patch" if major == 0 else "minor"
    elif any(commit.type in _PATCH_TYPES for commit in commits):
        bump = "patch"
    else:
        return f"{prefix}{major}.{minor}.{patch}"

    if bump == "major":
        major, minor, patch = major + 1, 0, 0
    elif bump == "minor":
        minor, patch = minor + 1, 0
    else:
        patch += 1
    return f"{prefix}{major}.{minor}.{patch}"


def render_release_notes(
    version: str, commits: Iterable[Commit], date: str | None = None
) -> str:
    """Render grouped Markdown release notes for ``version``.

    Breaking commits are listed only under Breaking Changes, using their
    ``BREAKING CHANGE`` footer text when present.  Non-conventional commits
    and conventional types other than ``feat``/``fix`` go under Other
    Changes.  Empty sections are omitted.
    """
    sections: dict[str, list[tuple[str, str]]] = {name: [] for name in _SECTION_ORDER}
    for commit in commits:
        if commit.breaking:
            section = _BREAKING_SECTION
            text = commit.breaking_description or commit.subject
        else:
            if commit.type == "feat":
                section = _FEATURES_SECTION
            elif commit.type == "fix":
                section = _FIXES_SECTION
            else:
                section = _OTHER_SECTION
            text = commit.subject
        sections[section].append((commit.scope or "", " ".join(text.split())))

    heading = f"## {version}" + (f" - {date}" if date else "")
    lines = [heading]
    for name in _SECTION_ORDER:
        entries = sorted(sections[name])
        if not entries:
            continue
        lines.extend(["", f"### {name}", ""])
        for scope, text in entries:
            lines.append(f"- **{scope}:** {text}" if scope else f"- {text}")
    if len(lines) == 1:
        lines.extend(["", "No changes."])
    return "\n".join(lines) + "\n"
