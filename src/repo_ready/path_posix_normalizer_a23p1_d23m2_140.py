"""Normalize relative POSIX paths without touching the filesystem."""

from __future__ import annotations

from typing import Iterable, List


class PathNormalizationError(ValueError):
    """Raised when a path is invalid, absolute, or escapes its root."""


def normalize_relative_posix(path: str) -> str:
    """Collapse duplicate slashes and dot segments of a relative POSIX path.

    An empty result is returned as ".". Raises PathNormalizationError for
    non-str input, NUL bytes, absolute paths, or ".." segments that escape
    the root.
    """
    if not isinstance(path, str):
        raise PathNormalizationError("path must be a str")
    if "\x00" in path:
        raise PathNormalizationError("path contains a NUL byte")
    if path.startswith("/"):
        raise PathNormalizationError("path must be relative")
    parts: List[str] = []
    for seg in path.split("/"):
        if seg in ("", "."):
            continue
        if seg == "..":
            if not parts:
                raise PathNormalizationError("path escapes the root")
            parts.pop()
        else:
            parts.append(seg)
    return "/".join(parts) if parts else "."


def normalize_many(paths: Iterable[str]) -> List[str]:
    """Normalize each path in order; fail on the first invalid one."""
    return [normalize_relative_posix(p) for p in paths]
