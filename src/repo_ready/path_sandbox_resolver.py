"""Resolve untrusted relative POSIX paths inside a virtual root.

Pure standard library and purely lexical: nothing touches the filesystem, so
the same input always gives the same output.

:func:`normalize_relative_path` turns a relative path into its canonical
form: separators are collapsed, ``"."`` segments are dropped and ``".."``
segments cancel the segment before them.  A path that would climb above its
starting point is refused with :class:`PathEscapeError`, as are absolute
paths, empty paths and paths containing a null byte.  The root itself is
represented by the empty string.

:func:`resolve_in_root` joins a normalized relative path onto an absolute
virtual root::

    resolve_in_root("src/../docs/a.md", "/work")  # "/work/docs/a.md"
    resolve_in_root(".", "/work")                  # "/work"
"""

from __future__ import annotations

__all__ = [
    "PathEscapeError",
    "SandboxPathError",
    "normalize_relative_path",
    "resolve_in_root",
]

_NULL = "\x00"
_SEPARATOR = "/"
_CURRENT = "."
_PARENT = ".."


class SandboxPathError(ValueError):
    """Raised for a path or root that is malformed or not allowed."""


class PathEscapeError(SandboxPathError):
    """Raised when a relative path climbs above the virtual root."""


def _check_text(value: object, name: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a str, not {type(value).__name__}")
    if _NULL in value:
        raise SandboxPathError(f"{name} must not contain a null byte")
    return value


def normalize_relative_path(path: str) -> str:
    """Return the canonical form of a relative POSIX path.

    The result has no leading or trailing separator, no empty or ``"."``
    segments and no ``".."`` segments.  A path that resolves to the root
    itself (for example ``"."`` or ``"a/.."``) returns ``""``.

    Raises:
        TypeError: ``path`` is not a string.
        SandboxPathError: ``path`` is empty, absolute or contains a null byte.
        PathEscapeError: ``path`` climbs above the root with ``".."``.
    """
    _check_text(path, "path")
    if path == "":
        raise SandboxPathError("path must not be empty")
    if path.startswith(_SEPARATOR):
        raise SandboxPathError(f"path must be relative, not absolute: {path!r}")

    parts: list[str] = []
    for segment in path.split(_SEPARATOR):
        if segment in ("", _CURRENT):
            continue
        if segment == _PARENT:
            if not parts:
                raise PathEscapeError(f"path escapes the root: {path!r}")
            parts.pop()
            continue
        parts.append(segment)
    return _SEPARATOR.join(parts)


def _normalize_root(root: str) -> str:
    """Return an absolute virtual root in canonical ``"/a/b"`` form."""
    _check_text(root, "root")
    if not root.startswith(_SEPARATOR):
        raise SandboxPathError(f"root must be an absolute path: {root!r}")

    parts: list[str] = []
    for segment in root.split(_SEPARATOR):
        if segment in ("", _CURRENT):
            continue
        if segment == _PARENT:
            raise SandboxPathError(f"root must not contain '..': {root!r}")
        parts.append(segment)
    return _SEPARATOR + _SEPARATOR.join(parts)


def resolve_in_root(relative: str, root: str = _SEPARATOR) -> str:
    """Resolve ``relative`` inside the absolute virtual ``root``.

    The returned path is an absolute POSIX path beginning with the
    normalized root.  ``"."`` (or any path that normalizes to nothing)
    resolves to the root itself.

    Raises:
        TypeError: an argument is not a string.
        SandboxPathError: ``root`` is not absolute or contains ``".."``, or
            ``relative`` is empty, absolute or contains a null byte.
        PathEscapeError: ``relative`` climbs above the root with ``".."``.
    """
    base = _normalize_root(root)
    normalized = normalize_relative_path(relative)
    if not normalized:
        return base
    if base == _SEPARATOR:
        return _SEPARATOR + normalized
    return base + _SEPARATOR + normalized
