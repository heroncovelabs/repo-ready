"""Resolve relative POSIX paths inside a virtual root.

``..`` segments are collapsed lexically; any path that would climb above the
root, contains a null byte, is absolute, or is empty is refused.
"""

from __future__ import annotations

from posixpath import join


class PathSandboxError(ValueError):
    """Raised when a path is invalid or escapes the virtual root."""


def _check_text(value: object, label: str) -> str:
    if not isinstance(value, str):
        raise PathSandboxError(f"{label} must be a string")
    if "\x00" in value:
        raise PathSandboxError(f"{label} contains a null byte")
    return value


def normalize_relative(relative: str) -> tuple[str, ...]:
    """Return the normalized segments of ``relative`` (empty tuple = root)."""
    text = _check_text(relative, "path")
    if text == "":
        raise PathSandboxError("path must not be empty")
    if text.startswith("/"):
        raise PathSandboxError("path must be relative (leading slash)")
    parts: list[str] = []
    for seg in text.split("/"):
        if seg in ("", "."):
            continue
        if seg == "..":
            if not parts:
                raise PathSandboxError("path escapes the virtual root")
            parts.pop()
        else:
            parts.append(seg)
    return tuple(parts)


def resolve_in_root(root: str, relative: str) -> str:
    """Resolve ``relative`` inside absolute ``root``; return a POSIX path."""
    base = _check_text(root, "root")
    if not base.startswith("/"):
        raise PathSandboxError("root must be absolute")
    segs = [s for s in base.split("/") if s not in ("", ".")]
    if ".." in segs:
        raise PathSandboxError("root must not contain '..'")
    base = "/" + "/".join(segs)
    parts = normalize_relative(relative)
    return join(base, *parts) if parts else base


def is_safe(root: str, relative: str) -> bool:
    """Return True if ``relative`` resolves inside ``root``."""
    try:
        resolve_in_root(root, relative)
    except PathSandboxError:
        return False
    return True
