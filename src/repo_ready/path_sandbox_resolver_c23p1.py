"""Resolve relative POSIX paths inside a virtual root without escaping it.

Resolution is purely lexical: the filesystem is never consulted, so symlinks
are not followed and the result is deterministic for a given input.

:func:`normalize_relative` collapses empty and ``"."`` segments and applies
``".."`` segments, returning the normalized relative path (``""`` for the
root itself).  :func:`resolve_in_root` joins that result onto a virtual root.
Both raise :class:`SandboxPathError` for paths that are not strings, contain
null bytes, start with ``/`` or whose ``".."`` segments would climb above the
root, even transiently (``a/../../a`` is refused).
"""

from __future__ import annotations

_SEP = "/"
_CURRENT = "."
_PARENT = ".."
_NUL = "\x00"


class SandboxPathError(ValueError):
    """Raised for paths that are malformed or would escape the virtual root."""


def normalize_relative(path: str) -> str:
    """Return ``path`` normalized as a relative POSIX path under the root.

    The empty string, ``"."`` and paths such as ``"a/.."`` all resolve to the
    root and yield ``""``.  Trailing slashes are dropped.
    """
    if not isinstance(path, str):
        raise SandboxPathError(f"path must be a string, got {type(path).__name__}")
    if _NUL in path:
        raise SandboxPathError(f"path contains a null byte: {path!r}")
    if path.startswith(_SEP):
        raise SandboxPathError(f"path must be relative, not absolute: {path!r}")
    parts: list[str] = []
    for segment in path.split(_SEP):
        if segment in ("", _CURRENT):
            continue
        if segment == _PARENT:
            if not parts:
                raise SandboxPathError(f"path escapes the virtual root: {path!r}")
            parts.pop()
            continue
        parts.append(segment)
    return _SEP.join(parts)


def normalize_root(root: str) -> str:
    """Return the virtual ``root`` as a normalized absolute POSIX path.

    The root must be absolute and may not contain null bytes or ``".."``
    segments; repeated slashes, ``"."`` segments and trailing slashes are
    removed (``"/"`` stays ``"/"``).
    """
    if not isinstance(root, str):
        raise SandboxPathError(f"root must be a string, got {type(root).__name__}")
    if _NUL in root:
        raise SandboxPathError(f"root contains a null byte: {root!r}")
    if not root.startswith(_SEP):
        raise SandboxPathError(f"root must be an absolute path: {root!r}")
    segments = [s for s in root.split(_SEP) if s not in ("", _CURRENT)]
    if _PARENT in segments:
        raise SandboxPathError(f"root may not contain '..' segments: {root!r}")
    return _SEP + _SEP.join(segments)


def resolve_in_root(root: str, path: str) -> str:
    """Resolve relative ``path`` inside virtual ``root`` and return the result.

    >>> resolve_in_root("/srv/data", "a/./b/../c.txt")
    '/srv/data/a/c.txt'
    """
    base = normalize_root(root)
    relative = normalize_relative(path)
    if not relative:
        return base
    if base == _SEP:
        return _SEP + relative
    return base + _SEP + relative
