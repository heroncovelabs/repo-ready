"""Audit text files for encoding and line-ending hygiene.

The audit walks a directory tree with :func:`os.walk` and inspects regular
files whose suffix is in ``extensions``.  ``.git`` directories are skipped,
directory symlinks are never followed, and symlinks or other non-regular files
are ignored.  Traversal is deterministic: names are sorted and every reported
path is a sorted POSIX path relative to ``root``.

Checks performed on each file (raw bytes, so no decoding side effects):

* ``non_utf8``: the bytes are not valid UTF-8.
* ``bom``: the file starts with the UTF-8 byte order mark ``EF BB BF``.
* ``mixed_line_endings``: the file contains both CRLF and bare LF line endings.
* ``missing_trailing_newline``: the file is non-empty and does not end with a
  line feed.

Only the Python standard library is used; results are deterministic.
"""

from __future__ import annotations

import os
import stat
from collections.abc import Iterable

__all__ = ["DEFAULT_EXTENSIONS", "audit_text_encoding"]

DEFAULT_EXTENSIONS = (".py", ".ts", ".go", ".md", ".json")

_BOM = b"\xef\xbb\xbf"


def _iter_files(root: str, extensions: tuple[str, ...]) -> Iterable[str]:
    """Yield absolute paths of regular files under ``root`` matching ``extensions``."""
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        dirnames[:] = sorted(d for d in dirnames if d != ".git")
        for name in sorted(filenames):
            if not name.endswith(extensions):
                continue
            path = os.path.join(dirpath, name)
            try:
                st = os.lstat(path)
            except OSError:
                continue
            if stat.S_ISREG(st.st_mode):
                yield path


def _is_utf8(data: bytes) -> bool:
    try:
        data.decode("utf-8")
    except UnicodeDecodeError:
        return False
    return True


def _has_mixed_line_endings(data: bytes) -> bool:
    crlf = data.count(b"\r\n")
    bare_lf = data.count(b"\n") - crlf
    return crlf > 0 and bare_lf > 0


def _missing_trailing_newline(data: bytes) -> bool:
    return len(data) > 0 and not data.endswith(b"\n")


def audit_text_encoding(
    root: str | os.PathLike[str],
    *,
    extensions: tuple[str, ...] = DEFAULT_EXTENSIONS,
) -> dict:
    """Audit files under ``root`` for encoding and line-ending problems.

    Returns a dict with keys:

    * ``root``: the root path as given (string form).
    * ``files_scanned``: number of files inspected.
    * ``non_utf8``, ``bom``, ``mixed_line_endings``,
      ``missing_trailing_newline``: sorted lists of relative POSIX paths.
    * ``ok``: true only when no file is flagged by any check.
    """
    root_str = os.fspath(root)
    exts = tuple(extensions)
    results: dict[str, list[str]] = {
        "non_utf8": [],
        "bom": [],
        "mixed_line_endings": [],
        "missing_trailing_newline": [],
    }
    files_scanned = 0

    for path in _iter_files(root_str, exts):
        files_scanned += 1
        rel = os.path.relpath(path, root_str).replace(os.sep, "/")
        with open(path, "rb") as fh:
            data = fh.read()
        if not _is_utf8(data):
            results["non_utf8"].append(rel)
        if data.startswith(_BOM):
            results["bom"].append(rel)
        if _has_mixed_line_endings(data):
            results["mixed_line_endings"].append(rel)
        if _missing_trailing_newline(data):
            results["missing_trailing_newline"].append(rel)

    for key in results:
        results[key] = sorted(results[key])

    ok = not any(results.values())
    return {
        "root": root_str,
        "files_scanned": files_scanned,
        "non_utf8": results["non_utf8"],
        "bom": results["bom"],
        "mixed_line_endings": results["mixed_line_endings"],
        "missing_trailing_newline": results["missing_trailing_newline"],
        "ok": ok,
    }
