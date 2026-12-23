"""Normalize relative POSIX paths without touching the filesystem.

Pure standard library.  :func:`normalize_relative_posix_path` works on the
text alone: it never resolves symlinks, reads the environment or consults the
current directory, so the same input always yields the same output.

Normalization
-------------
- Runs of ``/`` collapse into one separator and a trailing ``/`` is dropped.
- ``.`` segments are removed.
- ``..`` removes the preceding segment.
- A path that reduces to nothing is reported as ``"."``.

Examples::

    normalize_relative_posix_path("a//b/./c/")   # "a/b/c"
    normalize_relative_posix_path("a/b/../c")    # "a/c"
    normalize_relative_posix_path("a/..")        # "."

Errors
------
``TypeError`` when ``path`` is not a ``str`` (bytes included).
``ValueError`` when ``path`` is empty, contains a NUL byte, is absolute
(starts with ``/``) or uses ``..`` to climb above its starting directory.
"""

from __future__ import annotations

__all__ = ["normalize_relative_posix_path"]

_SEPARATOR = "/"
_CURRENT = "."
_PARENT = ".."


def normalize_relative_posix_path(path: str) -> str:
    """Return the normalized form of the relative POSIX path ``path``.

    Args:
        path: A relative POSIX path such as ``"a//b/./c/../d"``.

    Returns:
        The path with duplicate slashes, ``.`` segments, ``..`` segments and
        any trailing slash removed, or ``"."`` when nothing remains.

    Raises:
        TypeError: When ``path`` is not a string.
        ValueError: When ``path`` is empty, contains a NUL byte, is absolute,
            or a ``..`` segment would escape above the starting directory.
    """
    if not isinstance(path, str):
        raise TypeError(f"path must be a str, got {type(path).__name__}")
    if not path:
        raise ValueError("path must not be empty")
    if "\0" in path:
        raise ValueError(f"path must not contain NUL bytes: {path!r}")
    if path.startswith(_SEPARATOR):
        raise ValueError(f"path must be relative, got absolute path {path!r}")

    segments: list[str] = []
    for segment in path.split(_SEPARATOR):
        if segment in ("", _CURRENT):
            continue
        if segment == _PARENT:
            if not segments:
                raise ValueError(f"path escapes its root: {path!r}")
            segments.pop()
            continue
        segments.append(segment)
    return _SEPARATOR.join(segments) or _CURRENT
