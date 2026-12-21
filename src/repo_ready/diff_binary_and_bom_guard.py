"""Patch cleanliness guard for unified diffs.

Before a patch is applied to a public repo or a private repo (for example as
part of a Graded delivery), :func:`scan_diff` inspects the lines it *adds* and
reports accidental artifacts that reviewers rarely want:

* ``bom`` - a UTF-8 byte order mark (U+FEFF) in an added line;
* ``crlf`` - an added line ending in a carriage return (CRLF line ending);
* ``conflict-marker`` - a leftover merge conflict marker
  (``<<<<<<<``, ``|||||||``, ``=======`` or ``>>>>>>>``);
* ``binary`` - a binary file in the diff (``Binary files ... differ`` or
  ``GIT binary patch``) or a NUL byte inside an added text line.

Only added lines are checked, so a patch that *removes* a BOM or converts
CRLF to LF is clean.  Hunk line counts are honoured, so an added line that
happens to start with ``++`` is never mistaken for a file header.  Malformed
input raises :class:`DiffGuardError`; results are sorted and independent of
anything but the diff text.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

BOM = "bom"
CRLF = "crlf"
CONFLICT_MARKER = "conflict-marker"
BINARY = "binary"

_BOM_CHAR = chr(0xFEFF)
_DEV_NULL = "/dev/null"
_HUNK_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")
_BINARY_FILES_RE = re.compile(r"^Binary files (.+) and (.+) differ$")
_DIFF_GIT_RE = re.compile(r"^diff --git (\S+) (\S+)$")
_CONFLICT_RE = re.compile(r"^(?:<{7}|\|{7}|={7}|>{7})(?: |$)")
_SIGNATURE = "The Ormas team"


class DiffGuardError(ValueError):
    """Raised for input that is not a well-formed unified diff."""


class PatchCleanlinessError(DiffGuardError):
    """Raised by :func:`assert_clean` when the diff has findings."""

    def __init__(self, findings: tuple[Finding, ...]) -> None:
        self.findings = findings
        lines = [f"{len(findings)} patch cleanliness finding(s):"]
        lines.extend(f"  {finding.describe()}" for finding in findings)
        super().__init__("\n".join(lines))


@dataclass(frozen=True, order=True)
class Finding:
    """One problem in a diff.

    ``line`` is the 1-based line number in the new file, or ``0`` for
    file-level findings such as a binary file.
    """

    path: str
    line: int
    kind: str
    message: str

    def describe(self) -> str:
        return f"{self.path}:{self.line}: {self.kind}: {self.message}"


def scan_diff(diff: str | bytes) -> tuple[Finding, ...]:
    """Return every finding in ``diff``, sorted; ``()`` means clean.

    ``bytes`` input must be valid UTF-8.  Raises :class:`DiffGuardError` for
    other types, undecodable bytes, malformed hunk headers and hunks that are
    truncated or contain unexpected lines.
    """
    text = _decode(diff)
    lines = text.split("\n")
    if text.endswith("\n"):
        lines.pop()

    findings: set[Finding] = set()
    path = ""
    old_left = new_left = 0
    new_line = 0
    for number, raw in enumerate(lines, start=1):
        if old_left > 0 or new_left > 0:
            marker = raw[:1]
            if marker == "\\":
                continue
            if marker == "+" and new_left > 0:
                findings.update(_check_added(path or "<unknown>", new_line, raw[1:]))
                new_line += 1
                new_left -= 1
            elif marker == "-" and old_left > 0:
                old_left -= 1
            elif marker in (" ", "") and old_left > 0 and new_left > 0:
                # Some tools strip the trailing space of empty context lines.
                new_line += 1
                old_left -= 1
                new_left -= 1
            else:
                raise DiffGuardError(
                    f"diff line {number}: unexpected line inside hunk: {raw!r}"
                )
            continue

        header = raw.rstrip("\r")
        if header.startswith("@@"):
            old_left, new_left, new_line = _parse_hunk(header, number)
        elif match := _DIFF_GIT_RE.match(header):
            path = _strip_prefix(match.group(2))
        elif header.startswith("--- "):
            old_path = _header_path(header[4:])
            if old_path != _DEV_NULL:
                path = _strip_prefix(old_path)
        elif header.startswith("+++ "):
            new_path = _header_path(header[4:])
            if new_path != _DEV_NULL:
                path = _strip_prefix(new_path)
        elif match := _BINARY_FILES_RE.match(header):
            old_path, new_path = match.group(1), match.group(2)
            binary_path = _strip_prefix(new_path if new_path != _DEV_NULL else old_path)
            findings.add(Finding(binary_path, 0, BINARY, "binary file in text diff"))
        elif header == "GIT binary patch":
            findings.add(
                Finding(path or "<unknown>", 0, BINARY, "binary file in text diff")
            )

    if old_left > 0 or new_left > 0:
        raise DiffGuardError(
            f"diff ends inside a hunk of {path or '<unknown>'!r}: "
            f"{old_left} old and {new_left} new line(s) missing"
        )
    return tuple(sorted(findings))


def assert_clean(diff: str | bytes) -> None:
    """Raise :class:`PatchCleanlinessError` unless ``diff`` has no findings."""
    findings = scan_diff(diff)
    if findings:
        raise PatchCleanlinessError(findings)


def format_report(findings: tuple[Finding, ...]) -> str:
    """Return a plain-text report of ``findings`` signed by the team."""
    if not findings:
        body = ["Patch is clean: no BOM, CRLF, conflict marker or binary findings."]
    else:
        body = [f"{len(findings)} patch cleanliness finding(s):"]
        body.extend(f"- {finding.describe()}" for finding in sorted(findings))
    return "\n".join([*body, "", f"-- {_SIGNATURE}"]) + "\n"


def _decode(diff: str | bytes) -> str:
    if isinstance(diff, bytes):
        try:
            return diff.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise DiffGuardError(f"diff is not valid UTF-8: {exc}") from None
    if isinstance(diff, str):
        return diff
    raise DiffGuardError(f"diff must be str or bytes, got {type(diff).__name__}")


def _parse_hunk(header: str, number: int) -> tuple[int, int, int]:
    match = _HUNK_RE.match(header)
    if match is None:
        raise DiffGuardError(f"diff line {number}: malformed hunk header: {header!r}")
    old_count = 1 if match.group(2) is None else int(match.group(2))
    new_start = int(match.group(3))
    new_count = 1 if match.group(4) is None else int(match.group(4))
    if old_count == 0 and new_count == 0:
        raise DiffGuardError(f"diff line {number}: empty hunk: {header!r}")
    return old_count, new_count, new_start


def _check_added(path: str, line: int, content: str) -> list[Finding]:
    findings = []
    if _BOM_CHAR in content:
        at_start = line == 1 and content.startswith(_BOM_CHAR)
        where = "at start of file" if at_start else "inside line"
        findings.append(Finding(path, line, BOM, f"UTF-8 byte order mark {where}"))
    if content.endswith("\r"):
        findings.append(Finding(path, line, CRLF, "CRLF line ending"))
    if _CONFLICT_RE.match(content.lstrip(_BOM_CHAR).rstrip("\r")):
        findings.append(Finding(path, line, CONFLICT_MARKER, "merge conflict marker"))
    if "\x00" in content:
        findings.append(Finding(path, line, BINARY, "NUL byte in added text line"))
    return findings


def _header_path(value: str) -> str:
    # Git appends a tab and timestamp in some modes; quoted paths keep quotes.
    return value.split("\t", 1)[0].strip().strip('"')


def _strip_prefix(path: str) -> str:
    path = path.strip('"')
    if path.startswith(("a/", "b/")):
        return path[2:]
    return path
