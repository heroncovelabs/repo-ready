"""Audit a source tree for ``SPDX-License-Identifier`` headers.

The audit walks a directory tree with :func:`os.walk` and inspects regular
files whose suffix matches a configurable extension set.  Directory symlinks
are never followed, ``.git`` directories are skipped, and symbolic links or
other non-regular files (FIFOs, sockets, device nodes) are ignored.  Traversal
is deterministic: directory and file names are sorted, and the ``missing`` and
``mismatched`` results are sorted POSIX relative path strings.

Header detection and cleaning
-----------------------------
A file has a header when one of its lines contains a match for
``SPDX-License-Identifier\\s*:\\s*([^\\r\\n]+)``.  Only the first match in the
file is considered.  The captured identifier is cleaned by stripping
surrounding whitespace, removing a trailing ``*/`` or ``-->`` comment
terminator, and dropping a trailing line-comment segment introduced by
whitespace followed by ``#`` or ``//``.  If cleaning leaves an empty string,
the file is treated as having no header.

Files are read as UTF-8 with ``errors="replace"``; unreadable files are
treated as having no header.

Compliance and coverage
-----------------------
A header is compliant when its cleaned identifier exactly equals
``expected_spdx.strip()``.  ``coverage`` measures header presence only
(``files_with_header / total_files``), regardless of whether identifiers
match, and is ``1.0`` when the scan finds no files.  ``ok`` is true only when
no files are missing a header and no identifiers are mismatched.

Only the Python standard library is used; results are fully deterministic.
"""

import os
import re
import stat
from collections.abc import Iterable

__all__ = ["DEFAULT_EXTENSIONS", "audit_spdx_headers"]

DEFAULT_EXTENSIONS = (".py", ".ts", ".go")

_SPDX_RE = re.compile(r"SPDX-License-Identifier\s*:\s*([^\r\n]+)")
_LINE_COMMENT_RE = re.compile(r"\s+(?:#|//)")
_TERMINATORS = ("*/", "-->")


def _normalize_extensions(extensions: str | Iterable[str]) -> tuple[str, ...]:
    """Return sorted, deduplicated suffixes with leading dots.

    A single string is treated as one extension.  Entries are stripped, given
    a leading dot when missing, and empty entries are ignored.  Non-string
    entries raise ``TypeError``.
    """
    candidates = [extensions] if isinstance(extensions, str) else list(extensions)

    normalized: set[str] = set()
    for entry in candidates:
        if not isinstance(entry, str):
            raise TypeError(f"extensions must be strings, got {type(entry).__name__}")
        suffix = entry.strip()
        if not suffix:
            continue
        if not suffix.startswith("."):
            suffix = f".{suffix}"
        normalized.add(suffix)
    return tuple(sorted(normalized))


def _clean_identifier(raw: str) -> str:
    """Clean a captured SPDX identifier as described in the module docstring."""
    value = raw.strip()
    for terminator in _TERMINATORS:
        if value.endswith(terminator):
            value = value[: -len(terminator)].rstrip()
            break
    return _LINE_COMMENT_RE.split(value, maxsplit=1)[0].rstrip()


def _first_identifier(path: str) -> str | None:
    """Return the cleaned identifier from the first SPDX match in ``path``.

    Returns ``None`` when the file cannot be read or contains no match.  An
    empty string means the first match cleaned down to nothing, which callers
    treat as no header.
    """
    try:
        with open(path, encoding="utf-8", errors="replace") as handle:
            text = handle.read()
    except OSError:
        return None

    for line in text.splitlines():
        match = _SPDX_RE.search(line)
        if match is not None:
            return _clean_identifier(match.group(1))
    return None


def audit_spdx_headers(root, *, expected_spdx="MIT", extensions=DEFAULT_EXTENSIONS) -> dict:
    """Audit files under ``root`` for SPDX license identifier headers.

    Args:
        root: Directory to scan recursively; may be a string or path-like
            object.  Raises ``NotADirectoryError`` when it is not an existing
            directory.
        expected_spdx: Identifier that cleaned headers must equal exactly
            after ``expected_spdx.strip()``.
        extensions: Suffix or iterable of suffixes to scan.  A single string
            counts as one extension; entries are stripped, prefixed with a
            dot when needed, deduplicated, and sorted.  Non-string entries
            raise ``TypeError``.

    Returns:
        A dict with ``total_files``, ``files_with_header``, ``coverage``
        (header presence ratio, or ``1.0`` when no files matched), sorted
        ``missing`` and ``mismatched`` POSIX relative path lists, and ``ok``
        (true when both lists are empty).
    """
    root = os.fsdecode(os.fspath(root))
    if not os.path.isdir(root):
        raise NotADirectoryError(f"not a directory: {root}")

    wanted = _normalize_extensions(extensions)
    expected = expected_spdx.strip()

    total_files = 0
    files_with_header = 0
    missing: list[str] = []
    mismatched: list[str] = []

    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        dirnames[:] = sorted(name for name in dirnames if name != ".git")
        for filename in sorted(filenames):
            if os.path.splitext(filename)[1] not in wanted:
                continue
            path = os.path.join(dirpath, filename)
            try:
                mode = os.stat(path, follow_symlinks=False).st_mode
            except OSError:
                continue
            if not stat.S_ISREG(mode):
                continue

            total_files += 1
            relative = os.path.relpath(path, root).replace(os.sep, "/")
            identifier = _first_identifier(path)
            if not identifier:
                missing.append(relative)
            else:
                files_with_header += 1
                if identifier != expected:
                    mismatched.append(relative)

    missing.sort()
    mismatched.sort()
    coverage = files_with_header / total_files if total_files else 1.0
    return {
        "total_files": total_files,
        "files_with_header": files_with_header,
        "coverage": coverage,
        "missing": missing,
        "mismatched": mismatched,
        "ok": not missing and not mismatched,
    }