"""Map normalized file extensions to canonical MIME types and back.

Extensions are normalized by stripping whitespace, removing one leading dot
and lowercasing.  MIME types are normalized by stripping whitespace,
lowercasing and dropping any ``;`` parameters.  Invalid input raises
:class:`ValueError` (or :class:`TypeError` for non-string input).
"""

from __future__ import annotations

import re
from typing import Mapping

# Canonical MIME type -> extensions; the first extension is the preferred one.
_MIME_TO_EXTENSIONS: dict[str, tuple[str, ...]] = {
    "application/gzip": ("gz",),
    "application/javascript": ("js", "mjs"),
    "application/json": ("json",),
    "application/pdf": ("pdf",),
    "application/xml": ("xml",),
    "application/zip": ("zip",),
    "image/gif": ("gif",),
    "image/jpeg": ("jpg", "jpeg", "jpe"),
    "image/png": ("png",),
    "image/svg+xml": ("svg",),
    "image/webp": ("webp",),
    "text/css": ("css",),
    "text/csv": ("csv",),
    "text/html": ("html", "htm"),
    "text/markdown": ("md", "markdown"),
    "text/plain": ("txt", "text"),
}

_EXT_RE = re.compile(r"^[a-z0-9][a-z0-9_+\-]*$")
_MIME_RE = re.compile(r"^[a-z0-9][a-z0-9!#$&^_.+\-]*/[a-z0-9][a-z0-9!#$&^_.+\-]*$")

_EXTENSION_TO_MIME: dict[str, str] = {
    ext: mime for mime, exts in _MIME_TO_EXTENSIONS.items() for ext in exts
}


def normalize_extension(extension: str) -> str:
    """Return the normalized extension (no dot, lowercase)."""
    if not isinstance(extension, str):
        raise TypeError("extension must be a string")
    value = extension.strip()
    if value.startswith("."):
        value = value[1:]
    value = value.lower()
    if not _EXT_RE.match(value):
        raise ValueError(f"invalid extension: {extension!r}")
    return value


def normalize_mime_type(mime_type: str) -> str:
    """Return the normalized MIME type (lowercase, no parameters)."""
    if not isinstance(mime_type, str):
        raise TypeError("mime_type must be a string")
    value = mime_type.split(";", 1)[0].strip().lower()
    if not _MIME_RE.match(value):
        raise ValueError(f"invalid MIME type: {mime_type!r}")
    return value


def mime_type_for_extension(extension: str) -> str:
    """Return the canonical MIME type for an extension.

    Raises ``KeyError`` if the extension is valid but unknown.
    """
    ext = normalize_extension(extension)
    try:
        return _EXTENSION_TO_MIME[ext]
    except KeyError:
        raise KeyError(f"unknown extension: {ext}") from None


def preferred_extension(mime_type: str) -> str:
    """Return the preferred extension (no dot) for a MIME type."""
    return extensions_for_mime_type(mime_type)[0]


def extensions_for_mime_type(mime_type: str) -> tuple[str, ...]:
    """Return all known extensions for a MIME type, preferred first."""
    mime = normalize_mime_type(mime_type)
    try:
        return _MIME_TO_EXTENSIONS[mime]
    except KeyError:
        raise KeyError(f"unknown MIME type: {mime}") from None


def mime_type_for_filename(filename: str) -> str:
    """Return the MIME type for a filename based on its last extension."""
    if not isinstance(filename, str):
        raise TypeError("filename must be a string")
    name = filename.strip().replace("\\", "/").rsplit("/", 1)[-1]
    if "." not in name.lstrip("."):
        raise ValueError(f"filename has no extension: {filename!r}")
    return mime_type_for_extension(name.rsplit(".", 1)[1])


def mapping_table() -> Mapping[str, str]:
    """Return a new extension -> MIME mapping sorted by extension."""
    return {ext: _EXTENSION_TO_MIME[ext] for ext in sorted(_EXTENSION_TO_MIME)}
