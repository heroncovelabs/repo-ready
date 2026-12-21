"""Deterministic validation of Markdown changelogs.

Every level-2 ATX heading (``## ...``) is treated as a release heading and must
be either ``Unreleased`` or a Semantic Versioning 2.0.0 version followed by an
ISO ``YYYY-MM-DD`` date, for example::

    ## [Unreleased]
    ## [1.2.0] - 2024-03-01
    ## v1.1.0 (2024-02-01)
    ## [1.0.0](https://example.invalid/1.0.0) - 2024-01-01 [YANKED]

Releases must be listed newest first by SemVer precedence, with ``Unreleased``
above all of them.  Each release section needs at least one line of content;
blank lines, sub-headings, comments, rules, empty list items and link reference
definitions do not count.  An empty ``Unreleased`` section is allowed.  Text
inside fenced code blocks and HTML comments is never read as a heading.  Setext
headings are not recognised.

Issue codes are ``invalid-heading``, ``missing-date``, ``invalid-date``,
``duplicate-version``, ``version-order`` and ``empty-section``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date

# The pattern published at https://semver.org, with an optional "v" prefix.
_SEMVER_RE = re.compile(
    r"v?(?P<version>"
    r"(?P<major>0|[1-9][0-9]*)\.(?P<minor>0|[1-9][0-9]*)\.(?P<patch>0|[1-9][0-9]*)"
    r"(?:-(?P<pre>(?:0|[1-9][0-9]*|[0-9]*[a-zA-Z-][0-9a-zA-Z-]*)"
    r"(?:\.(?:0|[1-9][0-9]*|[0-9]*[a-zA-Z-][0-9a-zA-Z-]*))*))?"
    r"(?:\+[0-9a-zA-Z-]+(?:\.[0-9a-zA-Z-]+)*)?)"
)
_ISO_DATE_RE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")
_HEADING_RE = re.compile(r" {0,3}(?P<marks>#{1,6})(?:[ \t]+(?P<text>.*))?")
_FENCE_RE = re.compile(r" {0,3}(?P<fence>`{3,}|~{3,})(?P<info>.*)")
_COMMENT_RE = re.compile(r"<!--.*?-->")
_LINK_DEFINITION_RE = re.compile(
    r" {0,3}\[[^\]]+\]:[ \t]*[^ \t]+(?:[ \t]+[\"'(].*)?"
)
_EMPTY_MARKUP_RE = re.compile(
    r"[-+*]|[0-9]+[.)]|[-+*] \[[ xX]?\]|(?:-[ \t]*){3,}|(?:\*[ \t]*){3,}|(?:_[ \t]*){3,}"
)
_YANKED = "[yanked]"


@dataclass(frozen=True, order=True)
class ChangelogIssue:
    """One problem found in a changelog, located by its 1-based line number."""

    line: int
    code: str
    message: str


@dataclass
class _Release:
    """A level-2 heading and whether its section has any content."""

    line: int
    text: str
    has_content: bool = False


def validate_changelog(markdown_text: str) -> tuple[ChangelogIssue, ...]:
    """Return the issues in ``markdown_text``, sorted by line and then code.

    An empty tuple means no problems were found, which includes a document
    with no release headings at all.
    """
    if not isinstance(markdown_text, str):
        raise TypeError("markdown_text must be a string")

    issues: list[ChangelogIssue] = []
    seen: dict[str, int] = {}
    previous: tuple[str, tuple | None] | None = None

    for release in _parse_releases(markdown_text):
        label, rest = _split_heading(release.text)
        unreleased = label.casefold() == "unreleased"

        def report(code: str, message: str) -> None:
            issues.append(ChangelogIssue(release.line, code, message))

        if not unreleased and not release.has_content:
            report("empty-section", f"section {release.text!r} has no entries")

        if unreleased:
            version, precedence = "Unreleased", None
            if rest:
                report("invalid-heading", "Unreleased heading must not have a suffix")
        else:
            match = _SEMVER_RE.fullmatch(label)
            if match is None:
                report(
                    "invalid-heading",
                    f"heading {release.text!r} is not a semantic version or Unreleased",
                )
                continue
            version, precedence = match.group("version"), _precedence(match)
            _check_date(rest, version, report)

        if version in seen:
            report(
                "duplicate-version",
                f"version {version} already appears on line {seen[version]}",
            )
            continue
        seen[version] = release.line

        if previous is not None and _is_newer(precedence, previous[1]):
            report(
                "version-order",
                f"version {version} must be listed above {previous[0]}",
            )
        previous = (version, precedence)

    return tuple(sorted(issues))


def _parse_releases(markdown_text: str) -> list[_Release]:
    """Split the document into release sections, skipping code and comments."""
    text = markdown_text.removeprefix("\ufeff")
    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    releases: list[_Release] = []
    current: _Release | None = None
    fence = ""
    in_comment = False

    for number, line in enumerate(lines, start=1):
        if fence:
            stripped = line.strip()
            if stripped.startswith(fence) and not stripped.strip(fence[0]):
                fence = ""
            elif stripped and current is not None:
                current.has_content = True
            continue

        if in_comment or line.lstrip().startswith("<!--"):
            end = line.find("-->", 0 if in_comment else line.find("<!--") + 4)
            in_comment = end < 0
            if not in_comment and current is not None:
                if _is_content(_COMMENT_RE.sub("", line[end + 3 :])):
                    current.has_content = True
            continue

        opening = _FENCE_RE.fullmatch(line)
        if opening and not (
            opening.group("fence")[0] == "`" and "`" in opening.group("info")
        ):
            fence = opening.group("fence")
            continue

        visible = _COMMENT_RE.sub("", line)
        heading = _HEADING_RE.fullmatch(visible)
        if heading:
            level = len(heading.group("marks"))
            if level == 2:
                current = _Release(number, _heading_text(heading.group("text")))
                releases.append(current)
            elif level == 1:
                current = None
            continue

        if current is not None and _is_content(visible):
            current.has_content = True

    return releases


def _is_content(line: str) -> bool:
    stripped = line.strip()
    if not stripped or _LINK_DEFINITION_RE.fullmatch(line):
        return False
    return _EMPTY_MARKUP_RE.fullmatch(stripped) is None


def _heading_text(raw: str | None) -> str:
    """Trim a heading, including any optional closing ``#`` sequence."""
    text = (raw or "").strip()
    without_hashes = text.rstrip("#")
    if not without_hashes or without_hashes.endswith((" ", "\t")):
        return without_hashes.rstrip()
    return text


def _split_heading(text: str) -> tuple[str, str]:
    """Split heading text into its version label and the remainder."""
    if text.startswith("["):
        end = text.find("]")
        if end > 0:
            label, rest = text[1:end], text[end + 1 :]
            # Drop an inline link target or reference label after the version.
            for opener, closer in (("(", ")"), ("[", "]")):
                if rest.startswith(opener) and closer in rest:
                    rest = rest[rest.index(closer) + 1 :]
                    break
            return label.strip(), rest.strip()
    parts = text.split(maxsplit=1)
    if not parts:
        return "", ""
    return parts[0], parts[1] if len(parts) > 1 else ""


def _check_date(rest: str, version: str, report) -> None:
    value = rest
    if value.casefold().endswith(_YANKED):
        value = value[: -len(_YANKED)].rstrip()
    if not value:
        report("missing-date", f"version {version} has no release date")
        return

    if value.startswith(("-", "\u2013", "\u2014")):
        value = value[1:].strip()
    elif value.startswith("(") and value.endswith(")"):
        value = value[1:-1].strip()
    else:
        value = ""

    if _ISO_DATE_RE.fullmatch(value):
        try:
            date.fromisoformat(value)
            return
        except ValueError:
            pass
    report(
        "invalid-date",
        f"version {version} needs a valid YYYY-MM-DD date, got {rest!r}",
    )


def _numeric_key(digits: str) -> tuple[int, str]:
    """Order digit strings without leading zeros numerically, at any length."""
    return len(digits), digits


def _precedence(match: re.Match[str]) -> tuple:
    """Return a SemVer precedence key; build metadata is ignored."""
    core = tuple(_numeric_key(match.group(name)) for name in ("major", "minor", "patch"))
    pre = match.group("pre")
    if pre is None:
        return core, 1, ()
    identifiers = tuple(
        (0, _numeric_key(part)) if part.isdigit() else (1, part)
        for part in pre.split(".")
    )
    return core, 0, identifiers


def _is_newer(precedence: tuple | None, other: tuple | None) -> bool:
    """Compare precedence keys, where ``None`` (Unreleased) is newest of all."""
    if other is None:
        return False
    return precedence is None or precedence > other
