"""Lint JSON configuration files for strict syntax, duplicate keys and depth.

The linter walks a directory tree with :func:`os.walk` and checks every
regular file whose name ends in ``.json`` (case-insensitive).  Directory
symlinks are never followed, symbolic links and other non-regular files are
ignored, and directories that never hold tracked configuration (``.git``,
``.venv``, ``venv``, ``node_modules`` and ``__pycache__``) are skipped.
Traversal is deterministic: names are sorted and results use POSIX relative
paths.

Checks
------
``syntax``
    The file must be UTF-8 without a byte order mark and must parse as a
    single RFC 8259 JSON text.  Python's non-standard ``NaN``, ``Infinity``
    and ``-Infinity`` literals are rejected, as are raw control characters
    inside strings.
``duplicate_key``
    An object must not repeat a member name.  Names are compared after
    escape decoding, so ``"a"`` and ``"\\u0061"`` are duplicates.
``depth``
    Containers (objects and arrays) must not nest deeper than ``max_depth``.
    A bare scalar has depth ``0`` and ``{}`` or ``[]`` has depth ``1``.  The
    issue points at the first container that crosses the limit.

When a file has a syntax error, no duplicate-key or depth issues are reported
for it.  A document nested too deeply for :mod:`json` to parse at all is
reported as a ``depth`` issue even if ``max_depth`` would allow it.

Every issue is a dict with ``path``, ``kind``, 1-based ``line`` and
``column``, and ``message``; issues are sorted by path, position and kind.

Only the Python standard library is used; results are fully deterministic.
"""

import json
import os
import stat
from dataclasses import dataclass, field
from json.decoder import scanstring

__all__ = ["SKIPPED_DIRS", "lint_json_files"]

SKIPPED_DIRS = frozenset({".git", ".venv", "venv", "node_modules", "__pycache__"})


class _NonStandardConstant(ValueError):
    """Raised by the decoder when it meets ``NaN`` or ``Infinity``."""


def _reject_constant(name: str) -> None:
    raise _NonStandardConstant(name)


@dataclass
class _Scan:
    """Structural facts gathered by :func:`_scan` from a JSON text."""

    depth: int = 0
    too_deep_offset: int | None = None
    duplicates: list[tuple[int, str]] = field(default_factory=list)
    constant_offset: int | None = None


def _scan(text: str, max_depth: int) -> _Scan:
    """Walk ``text`` iteratively, tracking nesting and object member names.

    The scan is only meaningful for text that :mod:`json` accepts (or that is
    too deep for it to parse); it stops quietly at a malformed string.
    """
    result = _Scan()
    # One entry per open container: the set of member names for an object,
    # ``None`` for an array.
    stack: list[set[str] | None] = []
    expect_key = False
    index = 0
    length = len(text)
    while index < length:
        char = text[index]
        if char == '"':
            try:
                value, end = scanstring(text, index + 1, True)
            except ValueError:
                break
            if expect_key and stack and stack[-1] is not None:
                if value in stack[-1]:
                    result.duplicates.append((index, value))
                stack[-1].add(value)
                expect_key = False
            index = end
            continue
        if char in "{[":
            stack.append(set() if char == "{" else None)
            expect_key = char == "{"
            if len(stack) > result.depth:
                result.depth = len(stack)
            if len(stack) > max_depth and result.too_deep_offset is None:
                result.too_deep_offset = index
        elif char in "}]":
            if stack:
                stack.pop()
            expect_key = False
        elif char == ",":
            expect_key = bool(stack) and stack[-1] is not None
        elif char in "NI" and result.constant_offset is None:
            result.constant_offset = index - 1 if index and text[index - 1] == "-" else index
        index += 1
    return result


def _position(text: str, offset: int) -> tuple[int, int]:
    """Return the 1-based ``(line, column)`` of ``offset`` in ``text``."""
    line = text.count("\n", 0, offset) + 1
    column = offset - text.rfind("\n", 0, offset)
    return line, column


def _issue(path: str, kind: str, line: int, column: int, message: str) -> dict:
    return {"path": path, "kind": kind, "line": line, "column": column, "message": message}


def _lint_text(path: str, text: str, max_depth: int) -> list[dict]:
    """Return the issues found in one decoded JSON document."""
    try:
        json.loads(text, parse_constant=_reject_constant)
    except _NonStandardConstant as exc:
        offset = _scan(text, max_depth).constant_offset or 0
        line, column = _position(text, offset)
        return [_issue(path, "syntax", line, column, f"non-standard constant {exc.args[0]}")]
    except json.JSONDecodeError as exc:
        return [_issue(path, "syntax", exc.lineno, exc.colno, exc.msg)]
    except RecursionError:
        scan = _scan(text, max_depth)
        offset = scan.too_deep_offset if scan.too_deep_offset is not None else 0
        line, column = _position(text, offset)
        message = f"nesting depth {scan.depth} is too deep to parse (max_depth {max_depth})"
        return [_issue(path, "depth", line, column, message)]

    scan = _scan(text, max_depth)
    issues = []
    for offset, key in scan.duplicates:
        line, column = _position(text, offset)
        issues.append(_issue(path, "duplicate_key", line, column, f"duplicate key {json.dumps(key)}"))
    if scan.too_deep_offset is not None:
        line, column = _position(text, scan.too_deep_offset)
        message = f"nesting depth {scan.depth} exceeds max_depth {max_depth}"
        issues.append(_issue(path, "depth", line, column, message))
    return issues


def _lint_file(path: str, relative: str, max_depth: int) -> list[dict]:
    """Read ``path`` strictly as UTF-8 and lint its contents."""
    try:
        with open(path, "rb") as handle:
            data = handle.read()
    except OSError as exc:
        return [_issue(relative, "syntax", 1, 1, f"unreadable file: {exc.strerror or exc}")]
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as exc:
        line = data.count(b"\n", 0, exc.start) + 1
        column = exc.start - data.rfind(b"\n", 0, exc.start)
        return [_issue(relative, "syntax", line, column, "invalid UTF-8")]
    return _lint_text(relative, text, max_depth)


def lint_json_files(root, *, max_depth=32) -> dict:
    """Lint every ``.json`` file under ``root``.

    Args:
        root: Directory to scan recursively; may be a string or path-like
            object.  Raises ``NotADirectoryError`` when it is not an existing
            directory.
        max_depth: Maximum allowed container nesting depth.  Must be a
            positive ``int`` (``bool`` is rejected): other types raise
            ``TypeError`` and values below ``1`` raise ``ValueError``.

    Returns:
        A dict with ``files_checked`` (count), ``files`` (sorted POSIX
        relative paths that were checked), ``issues`` (sorted issue dicts as
        described in the module docstring) and ``ok`` (true when there are no
        issues).
    """
    if isinstance(max_depth, bool) or not isinstance(max_depth, int):
        raise TypeError(f"max_depth must be an int, got {type(max_depth).__name__}")
    if max_depth < 1:
        raise ValueError(f"max_depth must be at least 1, got {max_depth}")

    root = os.fsdecode(os.fspath(root))
    if not os.path.isdir(root):
        raise NotADirectoryError(f"not a directory: {root}")

    files: list[str] = []
    issues: list[dict] = []
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        dirnames[:] = sorted(name for name in dirnames if name not in SKIPPED_DIRS)
        for filename in sorted(filenames):
            if not filename.lower().endswith(".json"):
                continue
            path = os.path.join(dirpath, filename)
            try:
                mode = os.stat(path, follow_symlinks=False).st_mode
            except OSError:
                continue
            if not stat.S_ISREG(mode):
                continue

            relative = os.path.relpath(path, root).replace(os.sep, "/")
            files.append(relative)
            issues.extend(_lint_file(path, relative, max_depth))

    files.sort()
    issues.sort(key=lambda issue: (issue["path"], issue["line"], issue["column"], issue["kind"]))
    return {
        "files_checked": len(files),
        "files": files,
        "issues": issues,
        "ok": not issues,
    }
