"""Map normalized file extensions to canonical MIME types and back.

The mapping is a fixed, ordered table. Forward lookup maps an extension to its
canonical MIME type. Reverse lookup returns every extension registered for a
MIME type, and the preferred extension is the first one listed in the table, so
results are fully deterministic.
"""

from __future__ import annotations

import re
from pathlib import PurePosixPath

# Ordered (extension, canonical MIME type) pairs. Order matters: for a MIME type
# shared by several extensions, the first pair listed is the preferred extension.
_MAPPING: tuple[tuple[str, str], ...] = (
    ("txt", "text/plain"),
    ("html", "text/html"),
    ("htm", "text/html"),
    ("css", "text/css"),
    ("csv", "text/csv"),
    ("md", "text/markdown"),
    ("js", "text/javascript"),
    ("json", "application/json"),
    ("xml", "application/xml"),
    ("yaml", "application/yaml"),
    ("yml", "application/yaml"),
    ("toml", "application/toml"),
    ("pdf", "application/pdf"),
    ("zip", "application/zip"),
    ("gz", "application/gzip"),
    ("wasm", "application/wasm"),
    ("png", "image/png"),
    ("jpg", "image/jpeg"),
    ("jpeg", "image/jpeg"),
    ("gif", "image/gif"),
    ("svg", "image/svg+xml"),
)

_EXTENSION_RE = re.compile(r"[a-z0-9][a-z0-9_+-]*")
_MIME_RE = re.compile(r"[a-z0-9][a-z0-9.+-]*/[a-z0-9][a-z0-9.+-]*")

_EXT_TO_MIME: dict[str, str] = {}
_MIME_TO_EXTS: dict[str, list[str]] = {}
for _ext, _mime in _MAPPING:
    _EXT_TO_MIME[_ext] = _mime
    _MIME_TO_EXTS.setdefault(_mime, []).append(_ext)
del _ext, _mime


def normalize_extension(extension: str) -> str:
    """Return the canonical form of an extension.

    Surrounding whitespace is stripped, the value is lowercased and one leading
    dot is removed. Raises TypeError for non-strings and ValueError when the
    result is empty or contains characters outside ``[a-z0-9_+-]``.
    """
    if not isinstance(extension, str):
        raise TypeError(f"extension must be a str, not {type(extension).__name__}")
    value = extension.strip().lower()
    if value.startswith("."):
        value = value[1:]
    if not value:
        raise ValueError("extension must not be empty")
    if _EXTENSION_RE.fullmatch(value) is None:
        raise ValueError(f"malformed extension: {extension!r}")
    return value


def normalize_mime_type(mime_type: str) -> str:
    """Return the canonical ``type/subtype`` form of a MIME type.

    Parameters after ``;`` are dropped, whitespace is stripped and the value is
    lowercased. Raises TypeError for non-strings and ValueError when the result
    is empty or not of the form ``type/subtype``.
    """
    if not isinstance(mime_type, str):
        raise TypeError(f"mime_type must be a str, not {type(mime_type).__name__}")
    value = mime_type.split(";", 1)[0].strip().lower()
    if not value:
        raise ValueError("mime_type must not be empty")
    if _MIME_RE.fullmatch(value) is None:
        raise ValueError(f"malformed mime_type: {mime_type!r}")
    return value


def mime_for_extension(extension: str) -> str | None:
    """Return the canonical MIME type for an extension, or None if unknown."""
    return _EXT_TO_MIME.get(normalize_extension(extension))


def extensions_for_mime(mime_type: str) -> tuple[str, ...]:
    """Return all extensions registered for a MIME type, in preference order.

    Returns an empty tuple when the MIME type is valid but has no extensions.
    """
    return tuple(_MIME_TO_EXTS.get(normalize_mime_type(mime_type), ()))


def preferred_extension(mime_type: str) -> str | None:
    """Return the preferred extension for a MIME type, or None if there is none."""
    exts = _MIME_TO_EXTS.get(normalize_mime_type(mime_type))
    return exts[0] if exts else None


def mime_for_path(path: str) -> str | None:
    """Return the canonical MIME type for a file path based on its final suffix.

    Returns None when the path has no suffix or the suffix is unknown. Raises
    TypeError for non-strings and ValueError for an empty path.
    """
    if not isinstance(path, str):
        raise TypeError(f"path must be a str, not {type(path).__name__}")
    if not path.strip():
        raise ValueError("path must not be empty")
    suffix = PurePosixPath(path.strip()).suffix
    if not suffix or suffix == ".":
        return None
    return mime_for_extension(suffix)
