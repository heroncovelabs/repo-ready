"""Check source files for the required license header.

Pure standard library and purely static: file text is read and compared as
plain text, never imported or executed.
:func:`checkLicenseHeaders` takes a collection of source ``files`` and the
``expectedHeader`` text every file should start with, and returns a list of
:class:`LicenseViolation` records, sorted deterministically, together with a
:class:`LicenseSummary` of the scan.

The expected header
-------------------
``expectedHeader`` is the license header text, from the first line of a file
through the last line of the header.  It may be given as a block of text
(``str``, ``bytes``, or a sequence of lines) and is split into lines the same
way file text is, so a trailing newline, trailing blank lines and
``CRLF``/``LF``/``CR`` differences do not change the header being matched.
Leading and trailing blank lines are dropped.  Lines are compared after
stripping surrounding whitespace, but interior spacing and letter case still
have to match.  An empty header (``""``, only blank lines) raises
``ValueError`` because a header must name some required text.

The header of a file
--------------------
Text before the first non-blank line (blank lines, and a UTF-8 byte order
mark) is ignored.  A file whose first non-blank line does not start with a
comment marker (see :data:`COMMENT_PREFIXES`) has no header: it is code from
the first line.  Otherwise the header of the file is the leading run of
comment lines -- the first comment line and every following comment line up
to (but not including) the first blank line or first non-comment line, or
the end of the file.  So in::

    # Copyright (c) 2026 The Ormas team
    # SPDX-License-Identifier: MIT
    import os

the header is the two comment lines and ``import os`` starts the body, just
as it does when a blank line separates them.  A shebang (``#!``) or another
comment placed above the license text is part of that leading comment run,
so it is compared along with the header; a comment after a blank line is
body text and does not affect the header.  The blank line ending a header is
never part of it, so ``found`` is always the comment lines involved.

Classification
--------------
Every file that is not entirely blank is compared with ``expectedHeader`` and
is one of:

- compliant -- the header is exactly the ``expectedHeader`` lines; no
  violation is reported;
- ``stale_header`` -- the header is a *shorter* version of the expected
  header: fewer than ``len(expectedHeader)`` lines that all equal the first
  lines of ``expectedHeader``.  This is an older, out-of-date copy of the
  header that has not been updated to the current template;
- ``mismatched_header`` -- the file has some other header: its comment lines
  differ from ``expectedHeader`` at some position, or they start with
  ``expectedHeader`` and continue with extra comment lines (an *extended*
  header);
- ``missing_header`` -- the file has no header: its first non-blank line is
  not a comment line.

Each file yields at most one violation, and a file made only of blank lines
is recorded in :attr:`LicenseSummary.skipped_files` without a violation.

Records and summary
-------------------
:class:`LicenseViolation` is frozen and holds ``path`` (the repository-
relative POSIX path), ``kind`` (one of :data:`VIOLATION_KINDS`), ``expected``
and ``found``.  ``found`` is the offending header, joined with newlines after
whitespace stripping: the header for ``stale_header`` and
``mismatched_header``, and ``""`` for ``missing_header``.  Its ``message``
property is a deterministic one-line description naming the path and the
kind.  Violations are sorted by ``kind`` in :data:`VIOLATION_KINDS` order,
then by ``path``, so identical inputs always yield identical results and the
result never depends on mapping or iteration order.

:class:`LicenseSummary` holds ``total_files`` (files that are not entirely
blank), ``compliant_files``, ``violations`` (the ordered list returned),
per-kind ``counts`` keyed by :data:`VIOLATION_KINDS`, ``skipped_files`` (the
sorted all-blank paths) and ``ok`` (true when there are no violations).  Both
records provide ``to_dict()`` and the summary is JSON-serialisable.

Files
-----
``files`` is a mapping of repository-relative path to file content: the file
text (``str``), ``bytes``, a sequence of lines (joined with ``"\\n"``), a
mapping with a ``text``/``content``/``source`` key, or ``None``/``"<file>"``
to read the file at the key's path on disk (missing, non-regular, symlinked
and unreadable files are skipped) -- or a directory path (``str`` or
``Path``) to walk, skipping ``.git``, ``.venv``, ``venv``, ``node_modules``
and ``__pycache__`` without following symlinks, or a single file path to
read.  Nothing is filtered by suffix: every file given is checked.  Keys are
reported as POSIX paths without a leading ``./``; an absolute key below the
current directory is reported relative to it, and any other absolute key by
its base name so no host absolute path is reported.  Duplicate reported paths
keep their first entry in input order.  File text is decoded as UTF-8 with
``errors="replace"``.  A key that is not a string raises :class:`TypeError`,
as does file content of an unsupported type.

Only the Python standard library is used; results are fully deterministic
and no file body is ever echoed into a message.
"""

from __future__ import annotations

import os
import stat
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

__all__ = [
    "COMMENT_PREFIXES",
    "MISMATCHED_HEADER",
    "MISSING_HEADER",
    "STALE_HEADER",
    "VIOLATION_KINDS",
    "LicenseSummary",
    "LicenseViolation",
    "checkLicenseHeaders",
    "check_license_headers",
]

#: The file has no header: its first non-blank line is not a comment line.
MISSING_HEADER = "missing_header"

#: The file has a different, or an extended, header.
MISMATCHED_HEADER = "mismatched_header"

#: The file has an older, shorter prefix of the expected header.
STALE_HEADER = "stale_header"

#: Violation kinds, in report order.
VIOLATION_KINDS: tuple[str, ...] = (MISSING_HEADER, MISMATCHED_HEADER, STALE_HEADER)
_KIND_ORDER: dict[str, int] = {kind: index for index, kind in enumerate(VIOLATION_KINDS)}

#: Line prefixes that mark a comment line in a source file: hash and shell
#: comments, C-family line and block comments (including a ``*`` continuation
#: line), HTML and XML comments, SQL ``--`` comments and ``%`` comments.
COMMENT_PREFIXES: tuple[str, ...] = (
    "#",
    "//",
    "/*",
    "*",
    "--",
    ";",
    "%",
    "<!--",
)

_SKIPPED_DIRS = frozenset({".git", ".venv", "venv", "node_modules", "__pycache__"})
_TEXT_MAPPING_KEYS = ("text", "content", "source")
_DISK_PLACEHOLDER = "<file>"


@dataclass(frozen=True)
class LicenseViolation:
    """One license header problem found in a file.

    ``path`` is the reported POSIX path, ``kind`` one of
    :data:`VIOLATION_KINDS`, ``expected`` the normalised expected header and
    ``found`` the offending header text (empty for :data:`MISSING_HEADER`).
    """

    path: str
    kind: str
    expected: str
    found: str

    def __post_init__(self) -> None:
        if self.kind not in _KIND_ORDER:
            raise ValueError(f"unknown violation kind: {self.kind!r}")

    @property
    def message(self) -> str:
        """A deterministic, human-readable description of the violation."""
        if self.kind == MISSING_HEADER:
            return f"{self.path}: missing license header"
        if self.kind == STALE_HEADER:
            return f"{self.path}: license header is an older copy of the expected header"
        return f"{self.path}: license header does not match the expected header"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class LicenseSummary:
    """Outcome of :func:`checkLicenseHeaders`.

    ``violations`` holds every :class:`LicenseViolation` in report order,
    ``counts`` counts violations per kind in :data:`VIOLATION_KINDS` order,
    ``skipped_files`` lists the sorted paths of files with no content, and
    ``ok`` is true when no violation was reported.
    """

    total_files: int
    compliant_files: int
    violations: tuple[LicenseViolation, ...]
    #: Excluded from the hash so summaries with equal fields hash alike.
    counts: dict[str, int] = field(hash=False)
    skipped_files: tuple[str, ...] = ()

    @property
    def ok(self) -> bool:
        """True when no violation was reported."""
        return not self.violations

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_files": self.total_files,
            "compliant_files": self.compliant_files,
            "violations": [violation.to_dict() for violation in self.violations],
            "counts": dict(self.counts),
            "skipped_files": list(self.skipped_files),
            "ok": self.ok,
        }


# --------------------------------------------------------------------------- #
# Header parsing


def _split_lines(text: str) -> list[str]:
    """Split ``text`` into lines on ``\\n``, ``\\r\\n`` or ``\\r`` and drop a ``\\ufeff`` BOM."""
    if text.startswith("\ufeff"):
        text = text[1:]
    lines: list[str] = []
    current: list[str] = []
    index = 0
    length = len(text)
    while index < length:
        char = text[index]
        if char == "\n":
            lines.append("".join(current))
            current = []
        elif char == "\r":
            lines.append("".join(current))
            current = []
            if index + 1 < length and text[index + 1] == "\n":
                index += 1
        else:
            current.append(char)
        index += 1
    if current:
        lines.append("".join(current))
    return lines


def _normalise_lines(raw: object, what: str) -> list[str]:
    """Return the stripped lines of a text, bytes or line-sequence value.

    Leading and trailing blank lines are dropped so line endings and
    surrounding blank lines never affect the comparison.  Other types raise
    ``TypeError``.
    """
    if isinstance(raw, str):
        lines = _split_lines(raw)
    elif isinstance(raw, (bytes, bytearray, memoryview)):
        lines = _split_lines(bytes(raw).decode("utf-8", errors="replace"))
    elif isinstance(raw, Sequence):
        lines = []
        for line in raw:
            if isinstance(line, (bytes, bytearray, memoryview)):
                lines.append(bytes(line).decode("utf-8", errors="replace"))
            elif isinstance(line, str):
                lines.append(line)
            else:
                raise TypeError(
                    f"{what} lines must be strings, got {type(line).__name__}"
                )
    else:
        raise TypeError(
            f"{what} must be text, bytes or a sequence of lines, got {type(raw).__name__}"
        )
    stripped = [line.strip() for line in lines]
    start = 0
    end = len(stripped)
    while start < end and not stripped[start]:
        start += 1
    while end > start and not stripped[end - 1]:
        end -= 1
    return stripped[start:end]


def _norm_expected(expected: object) -> list[str]:
    """Return the normalised expected header lines; raise when it is unusable."""
    if expected is None:
        raise ValueError("expectedHeader must name the required license header")
    lines = _normalise_lines(expected, "expectedHeader")
    if not lines:
        raise ValueError("expectedHeader must contain at least one non-empty line")
    return lines


def _is_comment_line(stripped: str) -> bool:
    """Whether a whitespace-stripped line starts with a comment marker."""
    return stripped.startswith(COMMENT_PREFIXES)


def _is_blank_text(text: str) -> bool:
    """Whether ``text`` holds no non-whitespace character other than a BOM."""
    return not text.lstrip("\ufeff").strip()


def _header_lines(text: str) -> list[str]:
    """Return the stripped leading comment lines of ``text``; ``[]`` when it has no header.

    Blank lines and a byte order mark before the first non-blank line are
    skipped.  When the first non-blank line is not a comment line the file has
    no header.  Otherwise the run continues through the following comment
    lines and ends at the first blank or non-comment line (or at end of file),
    so a blank line or the first line of code always ends the header.  A file
    made only of blank lines also yields an empty list.
    """
    lines = _split_lines(text)
    index = 0
    while index < len(lines) and not lines[index].strip():
        index += 1
    if index == len(lines) or not _is_comment_line(lines[index].strip()):
        return []
    header: list[str] = []
    while index < len(lines):
        stripped = lines[index].strip()
        if not stripped or not _is_comment_line(stripped):
            break
        header.append(stripped)
        index += 1
    return header


def _normalised_text(lines: Sequence[str]) -> str:
    """Return ``lines`` joined with newlines, the form reported in a violation."""
    return "\n".join(lines)


def _classify(header: list[str], expected: list[str]) -> str | None:
    """Return the violation kind for a file's ``header`` from :func:`_header_lines`.

    An empty header is missing.  The expected header itself is compliant, a
    shorter leading copy of it is stale and anything else -- another header,
    or the expected lines followed by extra comment lines -- is mismatched.
    """
    if not header:
        return MISSING_HEADER
    if header == expected:
        return None
    if len(header) < len(expected) and expected[: len(header)] == header:
        return STALE_HEADER
    return MISMATCHED_HEADER


# --------------------------------------------------------------------------- #
# Inputs


def _normalize_key(raw: str) -> str:
    """Return a mapping key in report form: POSIX separators, no leading ``./``."""
    path = raw.replace("\\", "/")
    while path.startswith("./"):
        path = path[2:]
    return path


def _report_path(raw: str) -> str:
    """Return the reported path for ``raw``.

    An absolute key below the current directory is reported relative to it;
    an absolute key that does not lie below it falls back to its base name so
    the report never contains a host absolute path or ``..`` components.
    """
    path = _normalize_key(raw)
    if os.path.isabs(path):
        try:
            rel = os.path.relpath(os.path.normpath(path), os.getcwd())
        except ValueError:
            return os.path.basename(path)
        rel = rel.replace("\\", "/")
        if rel == ".." or rel.startswith("../"):
            return os.path.basename(path)
        return rel
    return path


def _read_regular_file(path: str) -> str | None:
    """Read ``path`` as UTF-8 text if it is a regular file (not a symlink), else ``None``."""
    if not path:
        return None
    try:
        if not stat.S_ISREG(os.lstat(path).st_mode):
            return None
        with open(path, "rb") as handle:
            data = handle.read()
    except OSError:
        return None
    return data.decode("utf-8", errors="replace")


def _lines_text(lines: Sequence[object]) -> str:
    parts: list[str] = []
    for line in lines:
        if isinstance(line, (bytes, bytearray, memoryview)):
            parts.append(bytes(line).decode("utf-8", errors="replace"))
        elif isinstance(line, str):
            parts.append(line)
        else:
            raise TypeError(f"file lines must be strings, got {type(line).__name__}")
    return "\n".join(parts)


def _file_text(key: str, source: object) -> str | None:
    """Return the text for one ``files`` entry, or ``None`` when it has no readable text."""
    if source is None or (isinstance(source, str) and source == _DISK_PLACEHOLDER):
        return _read_regular_file(key)
    if isinstance(source, str):
        return source
    if isinstance(source, (bytes, bytearray, memoryview)):
        return bytes(source).decode("utf-8", errors="replace")
    if isinstance(source, Mapping):
        for field in _TEXT_MAPPING_KEYS:
            if field not in source:
                continue
            value = source[field]
            if value is None:
                return _read_regular_file(key)
            if isinstance(value, Mapping):
                break
            return _file_text(key, value)
        raise TypeError(
            "file mapping needs a text-bearing 'text', 'content' or 'source' key"
        )
    if isinstance(source, Sequence):
        return _lines_text(source)
    raise TypeError(
        f"file content must be text, bytes or a sequence of lines, got {type(source).__name__}"
    )


def _walk_directory(root: Path) -> list[tuple[str, str]]:
    """Return ``(relative posix path, text)`` for every regular file below ``root``."""
    entries: list[tuple[str, str]] = []
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        dirnames[:] = sorted(
            name
            for name in dirnames
            if name not in _SKIPPED_DIRS and not Path(dirpath, name).is_symlink()
        )
        for name in sorted(filenames):
            full = os.path.join(dirpath, name)
            text = _read_regular_file(full)
            if text is None:
                continue
            relative = os.path.relpath(full, str(root)).replace(os.sep, "/")
            entries.append((relative, text))
    return entries


def _iter_files(files: object) -> list[tuple[str, str]]:
    """Return ``(reported path, text)`` pairs for every file to check, without duplicates."""
    if isinstance(files, (str, os.PathLike)):
        raw = os.fspath(files)
        if isinstance(raw, bytes):
            raw = raw.decode("utf-8", errors="replace")
        root = Path(files)
        if root.is_dir() and not root.is_symlink():
            pairs = _walk_directory(root)
        else:
            text = _read_regular_file(raw)
            pairs = [(_report_path(raw), text)] if text is not None else []
    elif isinstance(files, Mapping):
        pairs = []
        for raw_key, source in files.items():
            if not isinstance(raw_key, str):
                raise TypeError(f"file paths must be strings, got {type(raw_key).__name__}")
            text = _file_text(raw_key, source)
            if text is not None:
                pairs.append((_report_path(raw_key), text))
    else:
        raise TypeError(
            f"files must be a mapping or a directory path, got {type(files).__name__}"
        )
    unique: dict[str, str] = {}
    for path, text in pairs:
        unique.setdefault(path, text)
    return list(unique.items())


# --------------------------------------------------------------------------- #
# Checking


def _sort_key(violation: LicenseViolation) -> tuple[object, ...]:
    return (_KIND_ORDER[violation.kind], violation.path, violation.found)


def checkLicenseHeaders(files: object, expectedHeader: object) -> LicenseSummary:
    """Check the leading header of every file in ``files`` against ``expectedHeader``.

    Args:
        files: A mapping of repository-relative path to file text (a string,
            bytes, a sequence of lines, a mapping with a ``text``/``content``/
            ``source`` key, or ``None``/``"<file>"`` to read the key's path on
            disk), a directory path to walk, or a single file path to read.
            See the module docstring for the accepted forms.
        expectedHeader: The required license header text (string, bytes or a
            sequence of lines).

    Returns:
        A :class:`LicenseSummary` whose ``violations`` are sorted by kind in
        :data:`VIOLATION_KINDS` order and then by path.

    Raises:
        TypeError: When ``files`` is not a mapping or path, a key is not a
            string, or file content has an unsupported type; or when
            ``expectedHeader`` has an unsupported type.
        ValueError: When ``expectedHeader`` is ``None`` or holds no non-empty
            line.
    """
    expected = _norm_expected(expectedHeader)
    expected_text = _normalised_text(expected)

    violations: list[LicenseViolation] = []
    skipped: list[str] = []
    total = 0
    compliant = 0
    for path, text in _iter_files(files):
        if _is_blank_text(text):
            skipped.append(path)
            continue
        total += 1
        header = _header_lines(text)
        kind = _classify(header, expected)
        if kind is None:
            compliant += 1
            continue
        found = "" if kind == MISSING_HEADER else _normalised_text(header)
        violations.append(LicenseViolation(path, kind, expected_text, found))

    violations.sort(key=_sort_key)
    counts = {kind: sum(v.kind == kind for v in violations) for kind in VIOLATION_KINDS}
    return LicenseSummary(
        total_files=total,
        compliant_files=compliant,
        violations=tuple(violations),
        counts=counts,
        skipped_files=tuple(sorted(skipped)),
    )


# Snake-case alias for call sites that do not use the advertised camelCase name.
check_license_headers = checkLicenseHeaders
