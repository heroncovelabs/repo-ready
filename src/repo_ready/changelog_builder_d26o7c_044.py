"""Conventional Commits parser with a deterministic SemVer release builder.

``parse_commit`` splits a commit message following the `Conventional
Commits <https://www.conventionalcommits.org/>`_ specification into its
type, optional scope, subject and breaking-change information (either the
``!`` marker in the header or a ``BREAKING CHANGE:`` / ``BREAKING-CHANGE:``
footer).  Messages whose header does not match the specification are kept
as non-conventional commits rather than rejected.

``next_version`` derives the next ``MAJOR.MINOR.PATCH`` version from a base
version and a list of commit messages:

- a breaking change bumps the major version;
- a ``feat`` commit bumps the minor version;
- a ``fix`` commit bumps the patch version;
- any other commit (including non-conventional ones) does not bump.

Before 1.0.0 the public API is not considered stable, so every bump shifts
down one level: a breaking change bumps the minor version and a ``feat`` or
``fix`` commit bumps the patch version.

``render_release_notes`` produces Markdown grouped into breaking changes,
features, fixes and other changes, in that order.  Entries within a group
are sorted, so the output does not depend on the order of the input.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = ["Commit", "next_version", "parse_commit", "render_release_notes"]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()\s][^()]*)\))?"
    r"(?P<bang>!)?: (?P<subject>\S.*)$"
)
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE: (?P<note>\S.*)$")
_VERSION_RE = re.compile(
    r"^v?(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)$"
)

_BUMP_NONE, _BUMP_PATCH, _BUMP_MINOR, _BUMP_MAJOR = range(4)


@dataclass(frozen=True)
class Commit:
    """A parsed commit message.

    For a non-conventional message ``conventional`` is ``False``, ``type``
    and ``scope`` are ``None`` and ``subject`` holds the first line.
    """

    type: str | None
    scope: str | None
    subject: str
    breaking: bool = False
    breaking_note: str | None = None
    conventional: bool = True


def parse_commit(message: str) -> Commit:
    """Parse a commit ``message`` into a :class:`Commit`."""
    lines = message.strip().splitlines()
    header = lines[0].strip() if lines else ""
    match = _HEADER_RE.match(header)
    if match is None:
        return Commit(type=None, scope=None, subject=header, conventional=False)

    breaking_note = None
    for line in lines[1:]:
        footer = _BREAKING_FOOTER_RE.match(line.strip())
        if footer is not None:
            breaking_note = footer.group("note").strip()
            break

    scope = match.group("scope")
    return Commit(
        type=match.group("type").lower(),
        scope=scope.strip() if scope is not None else None,
        subject=match.group("subject").strip(),
        breaking=match.group("bang") is not None or breaking_note is not None,
        breaking_note=breaking_note,
    )


def _bump_level(commit: Commit) -> int:
    if commit.breaking:
        return _BUMP_MAJOR
    if commit.type == "feat":
        return _BUMP_MINOR
    if commit.type == "fix":
        return _BUMP_PATCH
    return _BUMP_NONE


def next_version(base: str, messages: Iterable[str]) -> str:
    """Return the version following ``base`` after the given commits.

    ``base`` must be ``MAJOR.MINOR.PATCH`` (an optional leading ``v`` is
    accepted and dropped).  If no commit warrants a bump, ``base`` is
    returned normalized.  Raises :class:`ValueError` for an invalid base.
    """
    match = _VERSION_RE.match(base.strip())
    if match is None:
        raise ValueError(f"invalid base version: {base!r}")
    major, minor, patch = (int(match.group(p)) for p in ("major", "minor", "patch"))

    level = max((_bump_level(parse_commit(m)) for m in messages), default=_BUMP_NONE)
    if major == 0 and level != _BUMP_NONE:
        level = max(level - 1, _BUMP_PATCH)

    if level == _BUMP_MAJOR:
        return f"{major + 1}.0.0"
    if level == _BUMP_MINOR:
        return f"{major}.{minor + 1}.0"
    if level == _BUMP_PATCH:
        return f"{major}.{minor}.{patch + 1}"
    return f"{major}.{minor}.{patch}"


def _entry(commit: Commit, text: str) -> str:
    if commit.scope is not None:
        return f"- **{commit.scope}:** {text}"
    return f"- {text}"


def _sort_key(commit: Commit) -> tuple[str, str, str]:
    return (commit.scope or "", commit.subject.lower(), commit.subject)


def render_release_notes(version: str, messages: Iterable[str]) -> str:
    """Render Markdown release notes for ``version`` from commit messages.

    Each commit appears in exactly one group: breaking commits under
    "Breaking Changes" (described by their footer note when present),
    then ``feat`` under "Features", ``fix`` under "Bug Fixes" and all
    remaining commits under "Other Changes".  Empty groups are omitted.
    """
    groups: dict[str, list[Commit]] = {
        "Breaking Changes": [],
        "Features": [],
        "Bug Fixes": [],
        "Other Changes": [],
    }
    for message in messages:
        commit = parse_commit(message)
        if not commit.subject:
            continue
        if commit.breaking:
            groups["Breaking Changes"].append(commit)
        elif commit.type == "feat":
            groups["Features"].append(commit)
        elif commit.type == "fix":
            groups["Bug Fixes"].append(commit)
        else:
            groups["Other Changes"].append(commit)

    lines = [f"## {version}"]
    for title, commits in groups.items():
        if not commits:
            continue
        lines.extend(["", f"### {title}", ""])
        for commit in sorted(commits, key=_sort_key):
            text = commit.subject
            if commit.breaking_note:
                text = f"{commit.subject} ({commit.breaking_note})"
            elif commit.conventional and title == "Other Changes":
                text = f"{commit.type}: {commit.subject}"
            lines.append(_entry(commit, text))
    if len(lines) == 1:
        lines.extend(["", "_No changes._"])
    return "\n".join(lines) + "\n"
