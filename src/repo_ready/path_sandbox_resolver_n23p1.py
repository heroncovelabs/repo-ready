"""Resolve relative POSIX paths inside a virtual root.

:func:`normalize_relative` turns a caller-supplied relative path into a
canonical form: empty and ``"."`` components are dropped and ``".."`` pops the
previous component.  Any input that would climb above the virtual root is
refused, as are absolute paths (leading ``/``), null bytes, empty strings and
non-strings.  The root itself is represented by ``"."``.

:func:`resolve_in_root` joins a canonical relative path onto an absolute
virtual root such as ``/srv/app``.  Backslashes and surrounding whitespace are
ordinary filename characters in POSIX and are kept unchanged.
"""

from __future__ import annotations

_NUL = "\x00"
_SEPARATOR = "/"
_CURRENT = "."
_PARENT = ".."


class SandboxError(ValueError):
    """Raised for malformed paths or paths that escape the virtual root."""


def normalize_relative(path: str) -> str:
    """Return ``path`` as a canonical relative POSIX path inside the root.

    ``"."`` is the root itself.  Raises :class:`SandboxError` for non-strings,
    empty strings, strings containing a null byte, paths starting with ``/``
    and any ``..`` that would climb above the root.
    """
    if not isinstance(path, str):
        raise SandboxError(f"path must be a string, got {type(path).__name__}")
    if not path:
        raise SandboxError("path must be a non-empty string")
    if _NUL in path:
        raise SandboxError("path must not contain null bytes")
    if path.startswith(_SEPARATOR):
        raise SandboxError(f"path must be relative, got {path!r}")
    stack: list[str] = []
    for part in path.split(_SEPARATOR):
        if part in ("", _CURRENT):
            continue
        if part == _PARENT:
            if not stack:
                raise SandboxError(f"path escapes the virtual root: {path!r}")
            stack.pop()
        else:
            stack.append(part)
    return _SEPARATOR.join(stack) or _CURRENT


def normalize_root(root: str) -> str:
    """Return the canonical absolute form of a virtual root.

    The root must be a non-empty absolute POSIX path without null bytes and
    without ``..`` components.  ``"/"`` is returned for the filesystem top.
    """
    if not isinstance(root, str):
        raise SandboxError(f"root must be a string, got {type(root).__name__}")
    if not root:
        raise SandboxError("root must be a non-empty string")
    if _NUL in root:
        raise SandboxError("root must not contain null bytes")
    if not root.startswith(_SEPARATOR):
        raise SandboxError(f"root must be an absolute path, got {root!r}")
    parts = [part for part in root.split(_SEPARATOR) if part not in ("", _CURRENT)]
    if _PARENT in parts:
        raise SandboxError(f"root must not contain '..': {root!r}")
    return _SEPARATOR + _SEPARATOR.join(parts)


def resolve_in_root(root: str, path: str) -> str:
    """Return the absolute virtual location of relative ``path`` under ``root``.

    ``resolve_in_root("/srv/app", "src/../docs/x.md")`` is
    ``"/srv/app/docs/x.md"``; ``resolve_in_root("/srv/app", ".")`` is
    ``"/srv/app"``.  Raises :class:`SandboxError` for invalid roots or paths.
    """
    base = normalize_root(root)
    relative = normalize_relative(path)
    if relative == _CURRENT:
        return base
    if base == _SEPARATOR:
        return _SEPARATOR + relative
    return base + _SEPARATOR + relative
