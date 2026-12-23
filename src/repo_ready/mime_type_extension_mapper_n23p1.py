"""Map file extensions to canonical MIME types and back, deterministically.

The mapping is a fixed built-in table rather than :mod:`mimetypes`, whose
contents depend on the host's ``mime.types`` files and registry.  Each MIME
type lists its extensions with the preferred one first; the reverse index from
extension to MIME type is derived from that table and every extension belongs
to exactly one MIME type.

Normalization
-------------
Extensions are stripped of surrounding whitespace, lowercased and lose one
optional leading dot, so ``" .JPG "`` becomes ``"jpg"``.  The result must
start with a letter or digit and contain only ASCII letters, digits, ``.``,
``+``, ``-`` and ``_``.

MIME types are stripped, lowercased and lose any parameters, so
``"Text/HTML; charset=UTF-8"`` becomes ``"text/html"``.  The result must be a
``type/subtype`` pair of RFC 6838 restricted names.

Invalid input raises :class:`TypeError` (not a string) or :class:`ValueError`
(malformed).  Well-formed but unknown values yield ``None`` or ``()``.

Only the Python standard library is used.
"""

import re
from collections.abc import Mapping
from types import MappingProxyType

__all__ = [
    "DEFAULT_MIME_TYPE",
    "MIME_TYPE_EXTENSIONS",
    "build_extension_index",
    "extensions_for_mime_type",
    "mime_type_for_extension",
    "normalize_extension",
    "normalize_mime_type",
    "preferred_extension",
]

DEFAULT_MIME_TYPE = "application/octet-stream"

MIME_TYPE_EXTENSIONS: Mapping[str, tuple[str, ...]] = MappingProxyType({
    "application/gzip": ("gz",),
    "application/javascript": ("js", "mjs", "cjs"),
    "application/json": ("json",),
    "application/octet-stream": ("bin",),
    "application/pdf": ("pdf",),
    "application/toml": ("toml",),
    "application/wasm": ("wasm",),
    "application/x-tar": ("tar",),
    "application/xml": ("xml", "xsd", "xsl"),
    "application/yaml": ("yaml", "yml"),
    "application/zip": ("zip",),
    "audio/mpeg": ("mp3",),
    "audio/ogg": ("ogg", "oga"),
    "audio/wav": ("wav",),
    "font/woff": ("woff",),
    "font/woff2": ("woff2",),
    "image/gif": ("gif",),
    "image/jpeg": ("jpg", "jpeg", "jpe"),
    "image/png": ("png",),
    "image/svg+xml": ("svg", "svgz"),
    "image/webp": ("webp",),
    "image/x-icon": ("ico",),
    "text/css": ("css",),
    "text/csv": ("csv",),
    "text/html": ("html", "htm"),
    "text/markdown": ("md", "markdown"),
    "text/plain": ("txt", "text", "log"),
    "text/x-python": ("py", "pyi"),
    "video/mp4": ("mp4", "m4v"),
    "video/webm": ("webm",),
})

_EXTENSION_RE = re.compile(r"[a-z0-9][a-z0-9.+_-]*")
_MIME_NAME = r"[a-z0-9][a-z0-9!#$&^_.+-]{0,126}"
_MIME_TYPE_RE = re.compile(rf"{_MIME_NAME}/{_MIME_NAME}")


def normalize_extension(extension: str) -> str:
    """Return ``extension`` lowercased, trimmed and without a leading dot."""
    if not isinstance(extension, str):
        raise TypeError(f"extension must be a str, got {type(extension).__name__}")
    normalized = extension.strip().lower()
    if normalized.startswith("."):
        normalized = normalized[1:]
    if not normalized:
        raise ValueError("extension must not be empty")
    if not _EXTENSION_RE.fullmatch(normalized):
        raise ValueError(f"invalid extension: {extension!r}")
    return normalized


def normalize_mime_type(mime_type: str) -> str:
    """Return ``mime_type`` lowercased, trimmed and without parameters."""
    if not isinstance(mime_type, str):
        raise TypeError(f"mime_type must be a str, got {type(mime_type).__name__}")
    normalized = mime_type.split(";", 1)[0].strip().lower()
    if not normalized:
        raise ValueError("mime_type must not be empty")
    if not _MIME_TYPE_RE.fullmatch(normalized):
        raise ValueError(f"invalid mime_type: {mime_type!r}")
    return normalized


def build_extension_index(
    table: Mapping[str, tuple[str, ...]],
) -> dict[str, str]:
    """Return a sorted extension-to-MIME-type index built from ``table``.

    Keys and extensions are normalized.  Raises :class:`ValueError` when a
    MIME type appears twice after normalization, has no extensions, or when
    an extension is claimed by more than one MIME type.
    """
    index: dict[str, str] = {}
    seen_mime_types: set[str] = set()
    for raw_mime_type, raw_extensions in table.items():
        mime_type = normalize_mime_type(raw_mime_type)
        if mime_type in seen_mime_types:
            raise ValueError(f"duplicate mime_type: {mime_type!r}")
        seen_mime_types.add(mime_type)
        if isinstance(raw_extensions, str) or not raw_extensions:
            raise ValueError(f"mime_type {mime_type!r} needs a non-empty tuple of extensions")
        for raw_extension in raw_extensions:
            extension = normalize_extension(raw_extension)
            owner = index.get(extension)
            if owner is not None:
                raise ValueError(
                    f"extension {extension!r} is mapped to both {owner!r} and {mime_type!r}"
                )
            index[extension] = mime_type
    return dict(sorted(index.items()))


_EXTENSION_INDEX = build_extension_index(MIME_TYPE_EXTENSIONS)


def mime_type_for_extension(extension: str, default: str | None = None) -> str | None:
    """Return the canonical MIME type for ``extension``, or ``default``.

    Pass :data:`DEFAULT_MIME_TYPE` as ``default`` for the conventional
    fallback for unknown binary content.
    """
    return _EXTENSION_INDEX.get(normalize_extension(extension), default)


def extensions_for_mime_type(mime_type: str) -> tuple[str, ...]:
    """Return every extension for ``mime_type``, preferred first; ``()`` if unknown."""
    return MIME_TYPE_EXTENSIONS.get(normalize_mime_type(mime_type), ())


def preferred_extension(mime_type: str) -> str | None:
    """Return the preferred extension for ``mime_type``, or ``None`` if unknown."""
    extensions = extensions_for_mime_type(mime_type)
    return extensions[0] if extensions else None
