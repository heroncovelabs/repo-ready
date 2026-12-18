"""Deterministic lint for Keep-a-Changelog Markdown structure.

``lint_changelog`` checks the parts of the `Keep a Changelog
<https://keepachangelog.com/>`_ convention that can be verified from the
document text alone:

- an ``## [Unreleased]`` section exists and precedes every release;
- every release heading carries a semantic version (``MAJOR.MINOR.PATCH``
  with optional pre-release/build metadata) and a real ISO ``YYYY-MM-DD``
  calendar date;
- releases appear newest first, i.e. in monotonically descending semantic
  version precedence;
- no version is listed twice;
- every bullet entry has content (a bare ``-``, ``*`` or ``+`` is an error).

Headings and bullets inside fenced code blocks are ignored, as are headings
that do not look like releases (``# Changelog``, ``### Added``, ``## About``
and so on).  The result is a plain :class:`dict` so it can be serialized
directly to JSON.
"""

from __future__ import annotations

import datetime as _datetime
import re
from typing import Any

__all__ = ["lint_changelog"]

_BOM = "\ufeff"
_FENCE_RE = re.compile(r"^ {0,3}(`{3,}|~{3,})")
_ATX_HEADING_RE = re.compile(
    r"^ {0,3}(?P<hashes>#{1,6})[ \t]+(?P<title>.*?)(?:[ \t]+#+)?[ \t]*$"
)
_UNRELEASED_RE = re.compile(r"^\[?[ \t]*unreleased[ \t]*\]?$", re.IGNORECASE)
_VERSION_LIKE_RE = re.compile(r"^\[?[ \t]*v?\d", re.IGNORECASE)
_EMPTY_BULLET_RE = re.compile(r"^[ \t]*[-+*][ \t]*$")
_DATE_RE = re.compile(r"^(?P<date>\d{4}-\d{2}-\d{2})(?P<trailing>[ \t]+.*)?$")
_SEPARATOR_RE = re.compile(r"^[-–—][ \t]*(?P<rest>.*)$")
_SEMVER_RE = re.compile(
    r"^(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)"
    r"(?:-(?P<prerelease>(?:0|[1-9]\d*|\d*[A-Za-z-][0-9A-Za-z-]*)"
    r"(?:\.(?:0|[1-9]\d*|\d*[A-Za-z-][0-9A-Za-z-]*))*))?"
    r"(?:\+(?P<build>[0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*))?$"
)

# A parsed semantic version: (major, minor, patch, prerelease identifiers).
# ``prerelease`` is ``None`` for a final release, otherwise a tuple of ints
# (numeric identifiers) and strings (alphanumeric identifiers).
_Semver = tuple[int, int, int, tuple[int | str, ...] | None]


class _ErrorMessage(str):
    """A string error message that also offers ``line``/``rule`` access.

    It compares and serializes exactly like the plain message string, so
    callers can treat ``errors`` as a list of strings or inspect the
    structured details when they need them.
    """

    def __new__(cls, message: str, line: int, rule: str) -> _ErrorMessage:
        instance = super().__new__(cls, message)
        instance.line = line
        instance.rule = rule
        instance.message = message
        return instance

    def __getitem__(self, key: object) -> object:
        if isinstance(key, str):
            if key == "line":
                return self.line
            if key in ("rule", "rule_id", "code"):
                return self.rule
            if key == "message":
                return self.message
            raise KeyError(key)
        return super().__getitem__(key)

    def get(self, key: str, default: object = None) -> object:
        try:
            return self[key]
        except KeyError:
            return default

    def keys(self) -> tuple[str, str, str]:
        return ("line", "rule", "message")

    def to_dict(self) -> dict[str, object]:
        return {"line": self.line, "rule": self.rule, "message": self.message}


def lint_changelog(markdown_text: str) -> dict[str, Any]:
    """Lint Keep-a-Changelog ``markdown_text``.

    Returns a dict with ``ok`` (``True`` when there are no errors), ``errors``
    (human-readable messages), ``warnings``, ``unreleased`` (whether an
    Unreleased section is present), ``versions`` (normalized version strings
    in document order), ``sections`` (``version``/``date``/``line`` dicts) and
    ``findings`` (``line``/``rule``/``message`` dicts).  ``valid``,
    ``has_unreleased`` and ``problems`` mirror ``ok``, ``unreleased`` and
    ``errors`` respectively.

    Raises :class:`TypeError` if ``markdown_text`` is not a string.
    """
    if not isinstance(markdown_text, str):
        raise TypeError("markdown_text must be a str")

    text = markdown_text.removeprefix(_BOM)
    structural: list[tuple[int, str, str]] = []
    line_errors: list[tuple[int, str, str]] = []
    unreleased_lines: list[int] = []
    versions: list[str] = []
    sections: list[dict[str, Any]] = []
    entries: list[tuple[int, str, _Semver]] = []

    for lineno, line in _prose_lines(text):
        heading = _ATX_HEADING_RE.match(line)
        if heading is not None:
            title = heading.group("title").strip()
            if _UNRELEASED_RE.match(title):
                unreleased_lines.append(lineno)
                continue
            parsed = _parse_version_heading(title)
            if parsed is None:
                continue
            version, date_iso, problem, semver = parsed
            if version is not None:
                versions.append(version)
            if problem is not None:
                rule, message = problem
                line_errors.append((lineno, rule, f"line {lineno}: {message}"))
                continue
            assert version is not None and date_iso is not None and semver is not None
            sections.append({"version": version, "date": date_iso, "line": lineno})
            entries.append((lineno, version, semver))
            continue
        if _EMPTY_BULLET_RE.match(line):
            line_errors.append(
                (
                    lineno,
                    "empty-bullet",
                    f"line {lineno}: empty bullet entry (bullets must have content)",
                )
            )

    if not unreleased_lines:
        structural.append(
            (
                1,
                "missing-unreleased",
                "missing Unreleased section (expected a '## [Unreleased]' heading)",
            )
        )
    else:
        for extra in unreleased_lines[1:]:
            structural.append(
                (
                    extra,
                    "duplicate-unreleased",
                    f"line {extra}: duplicate Unreleased section "
                    f"(first on line {unreleased_lines[0]})",
                )
            )
        if entries and unreleased_lines[0] > min(line for line, _, _ in entries):
            structural.append(
                (
                    unreleased_lines[0],
                    "unreleased-order",
                    f"line {unreleased_lines[0]}: Unreleased section must come "
                    "before all version sections",
                )
            )

    seen: dict[str, int] = {}
    for lineno, version, _ in entries:
        if version in seen:
            line_errors.append(
                (
                    lineno,
                    "duplicate-version",
                    f"line {lineno}: duplicate version {version!r} "
                    f"(first on line {seen[version]})",
                )
            )
        else:
            seen[version] = lineno

    for (previous_line, _, previous), (lineno, version, current) in zip(
        entries, entries[1:]
    ):
        if _compare_precedence(current, previous) > 0:
            line_errors.append(
                (
                    lineno,
                    "version-order",
                    f"line {lineno}: version {version!r} is out of order "
                    f"(previous version on line {previous_line} is older; "
                    "versions must be monotonically descending)",
                )
            )

    line_errors.sort(key=lambda item: item[0])
    ordered = structural + line_errors
    errors = [
        _ErrorMessage(message, lineno, rule) for lineno, rule, message in ordered
    ]
    findings = [
        {"line": lineno, "rule": rule, "message": message}
        for lineno, rule, message in ordered
    ]

    return {
        "ok": not errors,
        "valid": not errors,
        "errors": errors,
        "problems": list(errors),
        "warnings": [],
        "unreleased": bool(unreleased_lines),
        "has_unreleased": bool(unreleased_lines),
        "versions": versions,
        "sections": sections,
        "findings": findings,
    }


def _prose_lines(text: str) -> list[tuple[int, str]]:
    """Return ``(line_number, line)`` pairs outside fenced code blocks."""
    prose: list[tuple[int, str]] = []
    fence_char = ""
    fence_length = 0
    for number, line in enumerate(text.splitlines(), start=1):
        match = _FENCE_RE.match(line)
        if fence_char:
            if (
                match is not None
                and match.group(1)[0] == fence_char
                and len(match.group(1)) >= fence_length
                and line.strip() == match.group(1)
            ):
                fence_char = ""
                fence_length = 0
            continue
        if match is not None:
            fence_char = match.group(1)[0]
            fence_length = len(match.group(1))
            continue
        prose.append((number, line))
    return prose


def _parse_version_heading(
    title: str,
) -> tuple[str | None, str | None, tuple[str, str] | None, _Semver | None] | None:
    """Parse a release heading ``title``.

    Returns ``None`` when the heading does not look like a release.  Otherwise
    returns ``(version, date, problem, semver)`` where ``problem`` is a
    ``(rule, message)`` pair when the heading is malformed.
    """
    if not _VERSION_LIKE_RE.match(title):
        return None

    if title.startswith("["):
        closing = title.find("]")
        if closing == -1:
            token = title[1:].strip()
            rest = ""
        else:
            token = title[1:closing].strip()
            rest = title[closing + 1 :].strip()
    else:
        parts = title.split(None, 1)
        token = parts[0]
        rest = parts[1].strip() if len(parts) > 1 else ""

    version = token[1:] if token[:1] in ("v", "V") else token
    match = _SEMVER_RE.match(version)
    if match is None:
        return (
            None,
            None,
            ("invalid-version", f"invalid semantic version in heading: {title!r}"),
            None,
        )
    semver = _semver_parts(match)

    if not rest:
        return (
            version,
            None,
            (
                "missing-date",
                f"version {version!r} has no ISO date (expected YYYY-MM-DD)",
            ),
            semver,
        )
    separator = _SEPARATOR_RE.match(rest)
    if separator is None:
        return (
            version,
            None,
            (
                "invalid-date",
                f"version {version!r} has no ISO date (expected YYYY-MM-DD)",
            ),
            semver,
        )
    date_match = _DATE_RE.match(separator.group("rest"))
    if date_match is None:
        return (
            version,
            None,
            (
                "invalid-date",
                f"version {version!r} has an invalid date "
                "(expected YYYY-MM-DD)",
            ),
            semver,
        )
    date_iso = date_match.group("date")
    try:
        _datetime.date.fromisoformat(date_iso)
    except ValueError:
        return (
            version,
            None,
            (
                "invalid-date",
                f"version {version!r} has an invalid date {date_iso!r} "
                "(expected YYYY-MM-DD)",
            ),
            semver,
        )
    return version, date_iso, None, semver


def _semver_parts(match: re.Match[str]) -> _Semver:
    prerelease = match.group("prerelease")
    identifiers: tuple[int | str, ...] | None = None
    if prerelease is not None:
        identifiers = tuple(
            int(part) if part.isdigit() else part for part in prerelease.split(".")
        )
    return (
        int(match.group("major")),
        int(match.group("minor")),
        int(match.group("patch")),
        identifiers,
    )


def _compare_precedence(left: _Semver, right: _Semver) -> int:
    """Compare two parsed semantic versions by SemVer 2.0.0 precedence."""
    if left[:3] != right[:3]:
        return -1 if left[:3] < right[:3] else 1
    left_pre, right_pre = left[3], right[3]
    if left_pre is None or right_pre is None:
        if left_pre is None and right_pre is None:
            return 0
        return 1 if left_pre is None else -1
    for left_id, right_id in zip(left_pre, right_pre):
        if left_id == right_id:
            continue
        left_numeric = isinstance(left_id, int)
        right_numeric = isinstance(right_id, int)
        if left_numeric and right_numeric:
            return -1 if left_id < right_id else 1
        if left_numeric != right_numeric:
            return -1 if left_numeric else 1
        return -1 if left_id < right_id else 1
    if len(left_pre) == len(right_pre):
        return 0
    return -1 if len(left_pre) < len(right_pre) else 1