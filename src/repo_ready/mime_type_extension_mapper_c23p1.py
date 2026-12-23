"""Map normalized file extensions to canonical MIME types and back.

The standard library :mod:`mimetypes` module reads platform files such as
``/etc/mime.types``, so its answers differ between machines.  This module uses
a fixed built-in table instead, which makes every lookup deterministic.

Extensions are normalized by stripping surrounding whitespace, removing a
single leading dot and lowercasing (``" .JPG "`` becomes ``"jpg"``).  MIME
types are normalized by stripping whitespace, lowercasing and dropping any
``;``-separated parameters (``"Text/HTML; charset=utf-8"`` becomes
``"text/html"``).

Each MIME type lists its extensions with the preferred one first; reverse
lookups always return that preferred extension.  Malformed input raises
:class:`ValueError`, non-string input raises :class:`TypeError` and
well-formed but unknown values raise :class:`UnknownMimeMappingError`.
Only the Python standard library is used.
"""

from __future__ import annotations

import re

__all__ = [
    "UnknownMimeMappingError",
    "extensions_for_mime_type",
    "known_extensions",
    "known_mime_types",
    "mime_type_for_extension",
    "normalize_extension",
    "normalize_mime_type",
    "preferred_extension_for_mime_type",
]

_EXTENSION_RE = re.compile(r"^[a-z0-9]+(?:[._+-][a-z0-9]+)*$")
_MIME_TOKEN = r"[a-z0-9][a-z0-9!#$&^_.+-]*"
_MIME_RE = re.compile(rf"^{_MIME_TOKEN}/{_MIME_TOKEN}$")

# Canonical MIME type -> extensions, preferred extension first.
_MIME_TO_EXTENSIONS: dict[str, tuple[str, ...]] = {
    "application/gzip": ("gz",),
    "application/javascript": ("js", "mjs", "cjs"),
    "application/json": ("json",),
    "application/pdf": ("pdf",),
    "application/toml": ("toml",),
    "application/wasm": ("wasm",),
    "application/x-tar": ("tar",),
    "application/xml": ("xml",),
    "application/yaml": ("yaml", "yml"),
    "application/zip": ("zip",),
    "audio/mpeg": ("mp3",),
    "audio/wav": ("wav",),
    "font/woff2": ("woff2",),
    "image/gif": ("gif",),
    "image/jpeg": ("jpg", "jpeg", "jpe"),
    "image/png": ("png",),
    "image/svg+xml": ("svg",),
    "image/webp": ("webp",),
    "text/css": ("css",),
    "text/csv": ("csv",),
    "text/html": ("html", "htm"),
    "text/markdown": ("md", "markdown"),
    "text/plain": ("txt", "text", "log"),
    "text/x-python": ("py",),
    "video/mp4": ("mp4",),
}


def _build_extension_index(table: dict[str, tuple[str, ...]]) -> dict[str, str]:
    index: dict[str, str] = {}
    for mime_type, extensions in table.items():
        for extension in extensions:
            if extension in index:
                raise RuntimeError(f"extension {extension!r} mapped to more than one MIME type")
            index[extension] = mime_type
    return index


_EXTENSION_TO_MIME: dict[str, str] = _build_extension_index(_MIME_TO_EXTENSIONS)


class UnknownMimeMappingError(LookupError):
    """Raised when a well-formed extension or MIME type is not in the table."""


def _require_str(value: object, name: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a str, got {type(value).__name__}")
    return value


def normalize_extension(extension: str) -> str:
    """Return ``extension`` stripped, without one leading dot and lowercased."""
    text = _require_str(extension, "extension").strip().lower()
    if text.startswith("."):
        text = text[1:]
    if not text:
        raise ValueError("extension must not be empty")
    if not _EXTENSION_RE.match(text):
        raise ValueError(f"invalid extension: {extension!r}")
    return text


def normalize_mime_type(mime_type: str) -> str:
    """Return ``mime_type`` stripped, lowercased and without parameters."""
    text = _require_str(mime_type, "mime_type").split(";", 1)[0].strip().lower()
    if not text:
        raise ValueError("MIME type must not be empty")
    if not _MIME_RE.match(text):
        raise ValueError(f"invalid MIME type: {mime_type!r}")
    return text


def mime_type_for_extension(extension: str) -> str:
    """Return the canonical MIME type for ``extension``."""
    normalized = normalize_extension(extension)
    try:
        return _EXTENSION_TO_MIME[normalized]
    except KeyError:
        raise UnknownMimeMappingError(f"unknown extension: {normalized!r}") from None


def extensions_for_mime_type(mime_type: str) -> tuple[str, ...]:
    """Return every extension of ``mime_type``, preferred extension first."""
    normalized = normalize_mime_type(mime_type)
    try:
        return _MIME_TO_EXTENSIONS[normalized]
    except KeyError:
        raise UnknownMimeMappingError(f"unknown MIME type: {normalized!r}") from None


def preferred_extension_for_mime_type(mime_type: str) -> str:
    """Return the preferred extension (without a dot) for ``mime_type``."""
    return extensions_for_mime_type(mime_type)[0]


def known_extensions() -> tuple[str, ...]:
    """Return all known extensions in sorted order."""
    return tuple(sorted(_EXTENSION_TO_MIME))


def known_mime_types() -> tuple[str, ...]:
    """Return all known MIME types in sorted order."""
    return tuple(sorted(_MIME_TO_EXTENSIONS))
