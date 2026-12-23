"""Normalize relative POSIX paths without touching the filesystem.

:func:`normalize_path` collapses duplicate slashes and ``.``/``..`` segments
and refuses any path that is not safely contained in its starting directory.

The work is purely lexical: symlinks are not resolved, so ``link/..`` becomes
``"."`` whatever ``link`` points to.  Only ``/`` separates segments; other
characters, including backslashes and whitespace, are ordinary name
characters as they are on POSIX.
"""

from __future__ import annotations


class PathNormalizationError(ValueError):
    """Raised for paths that cannot be normalized safely."""


def normalize_path(path: str) -> str:
    """Return the canonical form of the relative POSIX path ``path``.

    Empty and ``.`` segments are dropped, so trailing slashes are removed, and
    each ``..`` removes the segment before it.  A path that resolves to its
    starting directory is returned as ``"."``.

    Raises :class:`PathNormalizationError` for non-strings, the empty string,
    paths containing a NUL character, absolute paths, and paths in which a
    ``..`` climbs above the starting directory, even if a later segment would
    lead back into it.
    """
    if not isinstance(path, str):
        raise PathNormalizationError(f"path must be a string, got {type(path).__name__}")
    if not path:
        raise PathNormalizationError("path must be a non-empty string")
    if "\0" in path:
        raise PathNormalizationError(f"path must not contain NUL: {path!r}")
    if path.startswith("/"):
        raise PathNormalizationError(f"path must be relative: {path!r}")

    parts: list[str] = []
    for segment in path.split("/"):
        if segment in ("", "."):
            continue
        if segment != "..":
            parts.append(segment)
        elif parts:
            parts.pop()
        else:
            raise PathNormalizationError(f"path escapes its root: {path!r}")
    return "/".join(parts) or "."
