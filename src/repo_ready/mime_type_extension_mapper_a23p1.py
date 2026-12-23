"""Deterministic mapping between file extensions and canonical MIME types.

``mime_type_for_extension`` maps a normalized file extension (``"jpg"``,
``".JPG"`` and ``" jpg "`` are equivalent) to its canonical MIME type.
``preferred_extension_for_mime`` performs the reverse lookup and returns the
single preferred extension for a MIME type, while ``extensions_for_mime``
lists every extension that maps to it.

The mapping is a fixed table in this module: the first extension listed for a
MIME type in :data:`_EXTENSION_TABLE` is its preferred extension.  Identical
input always yields identical output.  Malformed input raises ``TypeError``
(wrong type) or ``ValueError`` (malformed value); well-formed input with no
known mapping returns ``None`` (or an empty tuple).  Only the standard library
is used.
"""

from __future__ import annotations

import re
from collections.abc import Mapping

__all__ = [
    "extensions_for_mime",
    "known_extensions",
    "known_mime_types",
    "mime_type_for_extension",
    "normalize_extension",
    "normalize_mime_type",
    "preferred_extension_for_mime",
]

# (extension, canonical MIME type) pairs.  Order matters: for each MIME type the
# first extension listed is its preferred extension.
_EXTENSION_TABLE: tuple[tuple[str, str], ...] = (
    ("html", "text/html"),
    ("htm", "text/html"),
    ("txt", "text/plain"),
    ("text", "text/plain"),
    ("css", "text/css"),
    ("csv", "text/csv"),
    ("md", "text/markdown"),
    ("markdown", "text/markdown"),
    ("js", "text/javascript"),
    ("mjs", "text/javascript"),
    ("json", "application/json"),
    ("xml", "application/xml"),
    ("yaml", "application/yaml"),
    ("yml", "application/yaml"),
    ("toml", "application/toml"),
    ("pdf", "application/pdf"),
    ("zip", "application/zip"),
    ("gz", "application/gzip"),
    ("tar", "application/x-tar"),
    ("wasm", "application/wasm"),
    ("bin", "application/octet-stream"),
    ("png", "image/png"),
    ("jpg", "image/jpeg"),
    ("jpeg", "image/jpeg"),
    ("gif", "image/gif"),
    ("webp", "image/webp"),
    ("svg", "image/svg+xml"),
    ("ico", "image/vnd.microsoft.icon"),
    ("mp3", "audio/mpeg"),
    ("mp4", "video/mp4"),
)

_EXTENSION_RE = re.compile(r"[a-z0-9]{1,16}")
_MIME_RE = re.compile(r"[a-z0-9!#$&^_.+-]{1,127}/[a-z0-9!#$&^_.+-]{1,127}")


def _build_tables() -> tuple[Mapping[str, str], Mapping[str, tuple[str, ...]]]:
    ext_to_mime: dict[str, str] = {}
    mime_to_exts: dict[str, list[str]] = {}
    for extension, mime_type in _EXTENSION_TABLE:
        if extension in ext_to_mime:
            raise RuntimeError(f"duplicate extension in mapping table: {extension}")
        ext_to_mime[extension] = mime_type
        mime_to_exts.setdefault(mime_type, []).append(extension)
    frozen_mime_to_exts = {mime: tuple(exts) for mime, exts in sorted(mime_to_exts.items())}
    return ext_to_mime, frozen_mime_to_exts


_EXT_TO_MIME, _MIME_TO_EXTS = _build_tables()


def normalize_extension(extension: str) -> str:
    """Return ``extension`` lowercased, stripped and without a leading dot.

    Raises ``TypeError`` when ``extension`` is not a ``str`` and ``ValueError``
    when the result is empty or contains anything other than ASCII letters and
    digits (at most 16 characters).
    """
    if not isinstance(extension, str):
        raise TypeError("extension must be a str")
    normalized = extension.strip().lower()
    if normalized.startswith("."):
        normalized = normalized[1:]
    if not _EXTENSION_RE.fullmatch(normalized):
        raise ValueError(f"invalid file extension: {extension!r}")
    return normalized


def normalize_mime_type(mime_type: str) -> str:
    """Return ``mime_type`` lowercased, stripped and without parameters.

    Parameters such as ``; charset=utf-8`` are discarded.  Raises ``TypeError``
    when ``mime_type`` is not a ``str`` and ``ValueError`` when the result is
    not a ``type/subtype`` token pair.
    """
    if not isinstance(mime_type, str):
        raise TypeError("mime_type must be a str")
    base = mime_type.split(";", 1)[0].strip().lower()
    if not _MIME_RE.fullmatch(base):
        raise ValueError(f"invalid MIME type: {mime_type!r}")
    return base


def mime_type_for_extension(extension: str) -> str | None:
    """Return the canonical MIME type for ``extension``, or ``None`` if unknown."""
    return _EXT_TO_MIME.get(normalize_extension(extension))


def preferred_extension_for_mime(mime_type: str) -> str | None:
    """Return the preferred extension for ``mime_type``, or ``None`` if unknown."""
    exts = _MIME_TO_EXTS.get(normalize_mime_type(mime_type))
    return exts[0] if exts else None


def extensions_for_mime(mime_type: str) -> tuple[str, ...]:
    """Return every known extension for ``mime_type``, preferred first.

    Returns an empty tuple when the MIME type has no known extension.
    """
    return _MIME_TO_EXTS.get(normalize_mime_type(mime_type), ())


def known_extensions() -> tuple[str, ...]:
    """Return all known extensions in sorted order."""
    return tuple(sorted(_EXT_TO_MIME))


def known_mime_types() -> tuple[str, ...]:
    """Return all known canonical MIME types in sorted order."""
    return tuple(sorted(_MIME_TO_EXTS))
