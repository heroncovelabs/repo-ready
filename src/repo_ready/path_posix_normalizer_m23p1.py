"""Normalize relative POSIX paths without letting them escape their root.

:func:`normalize_relative_posix_path` collapses runs of ``/``, drops ``.``
segments and resolves ``..`` against the preceding segment, purely lexically
(the filesystem is never consulted).  The result never has a leading or
trailing slash, and a path that resolves to its own root is returned as
``"."``.

Invalid input raises :class:`PathNormalizationError`: non-strings, empty
strings, absolute paths, strings containing a NUL byte and paths whose ``..``
segments would climb above the root.  Backslashes are ordinary filename
characters in POSIX paths and are preserved verbatim.
"""

from __future__ import annotations

_SEPARATOR = "/"
_CURRENT = "."
_PARENT = ".."
_NUL = "\x00"


class PathNormalizationError(ValueError):
    """Raised when a path cannot be normalized as a safe relative POSIX path."""


def normalize_relative_posix_path(path: str) -> str:
    """Return the normalized form of the relative POSIX path ``path``.

    >>> normalize_relative_posix_path("a//b/./c/../d/")
    'a/b/d'
    >>> normalize_relative_posix_path("a/..")
    '.'
    """
    if not isinstance(path, str):
        raise PathNormalizationError(
            f"path must be a string, got {type(path).__name__}"
        )
    if not path:
        raise PathNormalizationError("path must be a non-empty string")
    if _NUL in path:
        raise PathNormalizationError(f"path must not contain NUL bytes: {path!r}")
    if path.startswith(_SEPARATOR):
        raise PathNormalizationError(f"path must be relative: {path!r}")

    parts: list[str] = []
    for segment in path.split(_SEPARATOR):
        if segment in ("", _CURRENT):
            continue
        if segment == _PARENT:
            if not parts:
                raise PathNormalizationError(
                    f"path must not escape its root: {path!r}"
                )
            parts.pop()
            continue
        parts.append(segment)
    return _SEPARATOR.join(parts) or _CURRENT
