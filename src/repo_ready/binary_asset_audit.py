"""Audit a repository tree for binary files, archives and oversized assets.

The audit walks a directory tree with :func:`os.walk` and inspects every
regular file outside the allowed asset directories.  A directory whose name is
in :data:`ALLOWED_DIRS` (at any depth) is pruned along with everything below
it, as are ``.git`` directories.  Directory symlinks are never followed and
symlinks or other non-regular files are ignored.  Traversal is deterministic:
names are sorted and every reported path is a POSIX path relative to ``root``.

Checks performed on each file:

* ``binary``: the first :data:`SNIFF_BYTES` bytes contain a null byte.
* ``archives``: the file name ends with ``.zip``, ``.tar`` or ``.whl``
  (case-insensitive), regardless of content.
* ``oversized``: the file is larger than ``max_binary_bytes``.

Only the Python standard library is used; results are deterministic.
"""

from __future__ import annotations

import os
import stat
from collections.abc import Iterable

__all__ = ["ALLOWED_DIRS", "ARCHIVE_SUFFIXES", "SNIFF_BYTES", "audit_binary_assets"]

# Directory names whose contents are expected to hold binary assets.
ALLOWED_DIRS = frozenset({"assets", "fixtures", "static", "testdata"})

ARCHIVE_SUFFIXES = (".zip", ".tar", ".whl")

# Number of leading bytes inspected for a null byte (the heuristic git uses).
SNIFF_BYTES = 8192


def _iter_files(root: str) -> Iterable[tuple[str, int]]:
    """Yield ``(path, size)`` for regular files under ``root`` outside allowed dirs."""
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        dirnames[:] = sorted(d for d in dirnames if d != ".git" and d not in ALLOWED_DIRS)
        for name in sorted(filenames):
            path = os.path.join(dirpath, name)
            try:
                st = os.lstat(path)
            except OSError:
                continue
            if stat.S_ISREG(st.st_mode):
                yield path, st.st_size


def _has_null_byte(path: str) -> bool:
    with open(path, "rb") as fh:
        return b"\x00" in fh.read(SNIFF_BYTES)


def audit_binary_assets(
    root: str | os.PathLike[str],
    *,
    max_binary_bytes: int = 1_048_576,
) -> dict:
    """Audit files under ``root`` for committed binaries, archives and large assets.

    Returns a dict with keys:

    * ``root``: the root path as given (string form).
    * ``max_binary_bytes``: the size limit applied.
    * ``files_scanned``: number of files inspected.
    * ``binary``, ``archives``: sorted lists of relative POSIX paths.
    * ``oversized``: ``{"path", "size"}`` dicts sorted by path.
    * ``ok``: true only when no file is flagged by any check.

    Raises ``ValueError`` when ``max_binary_bytes`` is not a non-negative int.
    """
    if (
        isinstance(max_binary_bytes, bool)
        or not isinstance(max_binary_bytes, int)
        or max_binary_bytes < 0
    ):
        raise ValueError("max_binary_bytes must be a non-negative integer")

    root_str = os.fspath(root)
    binary: list[str] = []
    archives: list[str] = []
    oversized: list[dict] = []
    files_scanned = 0

    for path, size in _iter_files(root_str):
        files_scanned += 1
        rel = os.path.relpath(path, root_str).replace(os.sep, "/")
        if _has_null_byte(path):
            binary.append(rel)
        if rel.lower().endswith(ARCHIVE_SUFFIXES):
            archives.append(rel)
        if size > max_binary_bytes:
            oversized.append({"path": rel, "size": size})

    binary.sort()
    archives.sort()
    oversized.sort(key=lambda item: item["path"])
    return {
        "root": root_str,
        "max_binary_bytes": max_binary_bytes,
        "files_scanned": files_scanned,
        "binary": binary,
        "archives": archives,
        "oversized": oversized,
        "ok": not (binary or archives or oversized),
    }
