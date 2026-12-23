"""Lexical normalization of relative POSIX paths.

:func:`normalize_relative_posix_path` collapses duplicate slashes, drops ``.``
segments and resolves ``..`` segments without touching the filesystem.  Since
symlinks are not consulted, the result is not a filesystem containment check.

Only ``/`` separates segments: backslashes, drive letters, ``~``, whitespace
and names such as ``...`` are ordinary POSIX filename characters and are kept.
"""

from __future__ import annotations


class PathNormalizationError(ValueError):
    """Raised when a path cannot be safely normalized."""


def normalize_relative_posix_path(path: str) -> str:
    """Return the normalized form of the relative POSIX ``path``.

    A trailing slash is removed, and a path that resolves to the starting
    directory is returned as ``"."``.

    Raises :class:`PathNormalizationError` for non-strings, empty strings,
    absolute paths, NUL characters, and any ``..`` that would climb above the
    starting directory, even if later segments would lead back into it.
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
