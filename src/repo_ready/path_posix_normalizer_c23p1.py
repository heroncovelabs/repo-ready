"""Lexical normalization of relative POSIX paths.

:func:`normalize_relative_posix_path` collapses repeated slashes, drops ``.``
segments and a trailing slash, and resolves ``..`` against the preceding
segment.  The result is purely lexical: the filesystem is never consulted, so
symlinks are not followed.  A path that normalizes to nothing becomes ``"."``.

Invalid input raises :class:`PathNormalizationError`: empty paths, paths with
a NUL byte, absolute paths, and paths whose ``..`` segments would climb above
the starting directory.  Backslashes are ordinary filename characters in
POSIX and are preserved unchanged.
"""

from __future__ import annotations

_SEPARATOR = "/"
_CURRENT = "."
_PARENT = ".."


class PathNormalizationError(ValueError):
    """Raised when a path cannot be normalized as a relative POSIX path."""


def normalize_relative_posix_path(path: str) -> str:
    """Return the normalized form of the relative POSIX ``path``.

    >>> normalize_relative_posix_path("a//b/./c/../d/")
    'a/b/d'
    """
    if not isinstance(path, str):
        raise TypeError(f"path must be a str, not {type(path).__name__}")
    if not path:
        raise PathNormalizationError("path must not be empty")
    if "\0" in path:
        raise PathNormalizationError("path must not contain NUL bytes")
    if path.startswith(_SEPARATOR):
        raise PathNormalizationError(f"path must be relative: {path!r}")

    segments: list[str] = []
    for segment in path.split(_SEPARATOR):
        if segment in ("", _CURRENT):
            continue
        if segment == _PARENT:
            if not segments:
                raise PathNormalizationError(f"path escapes its root: {path!r}")
            segments.pop()
        else:
            segments.append(segment)
    return _SEPARATOR.join(segments) or _CURRENT
