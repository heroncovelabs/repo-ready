"""Lexical normalization of relative POSIX paths.

:func:`normalize_posix_path` collapses duplicate slashes, drops ``.``
segments and resolves ``..`` segments against the preceding name.  Absolute
paths, paths that climb above their starting root and paths containing NUL
bytes are refused.

The normalization is purely textual: the filesystem is never consulted, so
symbolic links are not resolved.  Only ``/`` separates segments; backslashes,
whitespace, ``~`` and names such as ``...`` are ordinary filename characters.
"""

from __future__ import annotations

_ROOT = "."


class PathNormalizationError(ValueError):
    """Raised for paths that cannot be normalized safely."""


def normalize_posix_path(path: str) -> str:
    """Return ``path`` as a normalized relative POSIX path.

    A trailing slash is dropped, and a path that resolves to its starting
    root is returned as ``"."``.  Raises :class:`PathNormalizationError` for
    non-strings, empty strings, NUL bytes, absolute paths and ``..`` segments
    that would escape the root, even if a later segment would re-enter it.
    """
    if not isinstance(path, str):
        raise PathNormalizationError(
            f"path must be a string, got {type(path).__name__}"
        )
    if not path:
        raise PathNormalizationError("path must be a non-empty string")
    if "\0" in path:
        raise PathNormalizationError(f"path must not contain NUL bytes: {path!r}")
    if path.startswith("/"):
        raise PathNormalizationError(f"path must be relative: {path!r}")

    parts: list[str] = []
    for part in path.split("/"):
        if part in ("", "."):
            continue
        if part != "..":
            parts.append(part)
        elif parts:
            parts.pop()
        else:
            raise PathNormalizationError(f"path must not escape the root: {path!r}")
    return "/".join(parts) or _ROOT
