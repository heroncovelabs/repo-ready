"""Map normalized file extensions to canonical MIME types and back.

Unlike :mod:`mimetypes`, which consults platform files such as
``/etc/mime.types`` and therefore answers differently from machine to machine,
this module uses a fixed built-in table so every lookup is deterministic.

Normalization
-------------
- Extensions are stripped of surrounding whitespace and a single leading dot
  and lowercased: ``" .PNG "`` becomes ``"png"``.  Compound extensions such as
  ``"tar.gz"`` are allowed; empty labels (``"a..b"``, ``"gz."``), path
  separators, whitespace and any character outside ``[a-z0-9+_-]`` and the
  label-separating dot are rejected.
- MIME types are stripped, lowercased and cut at the first ``;`` so parameters
  are ignored: ``"Text/HTML; charset=utf-8"`` becomes ``"text/html"``.  Known
  non-standard aliases (for example ``image/jpg``) resolve to their canonical
  type.

Lookups of well-formed but unknown values return ``None`` (or an empty tuple);
malformed input raises :class:`TypeError` (non-string) or :class:`ValueError`.
Only the Python standard library is used.
"""

from __future__ import annotations

import re
from collections.abc import Iterable

__all__ = [
    "DEFAULT_MIME_ALIASES",
    "DEFAULT_MIME_TABLE",
    "MimeTypeExtensionMapper",
    "extensions_for_mime_type",
    "mime_type_for_extension",
    "normalize_extension",
    "normalize_mime_type",
    "preferred_extension",
]

_EXTENSION_RE = re.compile(r"[a-z0-9+_-]+(?:\.[a-z0-9+_-]+)*")
_MIME_TOKEN = r"[a-z0-9][a-z0-9!#$&^_.+-]*"
_MIME_RE = re.compile(rf"{_MIME_TOKEN}/{_MIME_TOKEN}")

# Canonical MIME type -> extensions, preferred extension first.
DEFAULT_MIME_TABLE: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("application/gzip", ("gz",)),
    ("application/json", ("json",)),
    ("application/octet-stream", ("bin",)),
    ("application/pdf", ("pdf",)),
    ("application/toml", ("toml",)),
    ("application/x-tar", ("tar",)),
    ("application/x-gtar-compressed", ("tgz", "tar.gz")),
    ("application/xml", ("xml",)),
    ("application/yaml", ("yaml", "yml")),
    ("application/zip", ("zip",)),
    ("image/gif", ("gif",)),
    ("image/jpeg", ("jpg", "jpeg", "jpe")),
    ("image/png", ("png",)),
    ("image/svg+xml", ("svg",)),
    ("image/webp", ("webp",)),
    ("text/css", ("css",)),
    ("text/csv", ("csv",)),
    ("text/html", ("html", "htm")),
    ("text/javascript", ("js", "mjs")),
    ("text/markdown", ("md", "markdown")),
    ("text/plain", ("txt", "text", "log")),
    ("text/x-python", ("py",)),
)

# Non-standard MIME type -> canonical MIME type.
DEFAULT_MIME_ALIASES: tuple[tuple[str, str], ...] = (
    ("application/javascript", "text/javascript"),
    ("application/x-gzip", "application/gzip"),
    ("application/x-javascript", "text/javascript"),
    ("application/x-yaml", "application/yaml"),
    ("image/jpg", "image/jpeg"),
    ("image/pjpeg", "image/jpeg"),
    ("text/x-markdown", "text/markdown"),
    ("text/xml", "application/xml"),
)


def normalize_extension(extension: str) -> str:
    """Return ``extension`` lowercased without whitespace or a leading dot.

    Raises:
        TypeError: ``extension`` is not a string.
        ValueError: ``extension`` is empty or contains invalid characters.
    """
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
    """Return ``mime_type`` lowercased, stripped and without parameters.

    Aliases are *not* resolved here; see
    :meth:`MimeTypeExtensionMapper.canonical_mime_type`.

    Raises:
        TypeError: ``mime_type`` is not a string.
        ValueError: ``mime_type`` is not of the form ``type/subtype``.
    """
    if not isinstance(mime_type, str):
        raise TypeError(f"mime_type must be a str, got {type(mime_type).__name__}")
    normalized = mime_type.split(";", 1)[0].strip().lower()
    if not normalized:
        raise ValueError("mime_type must not be empty")
    if not _MIME_RE.fullmatch(normalized):
        raise ValueError(f"invalid mime_type: {mime_type!r}")
    return normalized


class MimeTypeExtensionMapper:
    """Immutable bidirectional mapping between extensions and MIME types.

    Args:
        table: ``(mime_type, extensions)`` pairs; the first extension of each
            pair is the preferred one for reverse lookups.
        aliases: ``(alias, canonical)`` pairs; every canonical type must
            appear in ``table``.

    Raises:
        ValueError: An entry is malformed, a MIME type or extension appears
            twice, a MIME type has no extensions, or an alias is invalid.
        TypeError: An entry contains a non-string value.
    """

    def __init__(
        self,
        table: Iterable[tuple[str, Iterable[str]]] = DEFAULT_MIME_TABLE,
        aliases: Iterable[tuple[str, str]] = DEFAULT_MIME_ALIASES,
    ) -> None:
        by_mime: dict[str, tuple[str, ...]] = {}
        by_extension: dict[str, str] = {}
        for mime_type, extensions in table:
            canonical = normalize_mime_type(mime_type)
            if canonical in by_mime:
                raise ValueError(f"duplicate mime_type: {canonical!r}")
            if isinstance(extensions, str):
                raise TypeError(f"extensions for {canonical!r} must be an iterable of str, not a str")
            normalized = tuple(normalize_extension(ext) for ext in extensions)
            if not normalized:
                raise ValueError(f"mime_type {canonical!r} has no extensions")
            for ext in normalized:
                if ext in by_extension:
                    raise ValueError(
                        f"extension {ext!r} mapped to both {by_extension[ext]!r} and {canonical!r}"
                    )
                by_extension[ext] = canonical
            by_mime[canonical] = normalized

        alias_map: dict[str, str] = {}
        for alias, target in aliases:
            alias_key = normalize_mime_type(alias)
            target_key = normalize_mime_type(target)
            if alias_key in by_mime:
                raise ValueError(f"alias {alias_key!r} is already a canonical mime_type")
            if alias_key in alias_map:
                raise ValueError(f"duplicate alias: {alias_key!r}")
            if target_key not in by_mime:
                raise ValueError(f"alias {alias_key!r} targets unknown mime_type {target_key!r}")
            alias_map[alias_key] = target_key

        self._by_mime = by_mime
        self._by_extension = by_extension
        self._aliases = alias_map

    def canonical_mime_type(self, mime_type: str) -> str | None:
        """Return the canonical form of ``mime_type`` or ``None`` if unknown."""
        normalized = normalize_mime_type(mime_type)
        if normalized in self._by_mime:
            return normalized
        return self._aliases.get(normalized)

    def mime_type_for_extension(self, extension: str) -> str | None:
        """Return the canonical MIME type for ``extension`` or ``None``."""
        return self._by_extension.get(normalize_extension(extension))

    def extensions_for_mime_type(self, mime_type: str) -> tuple[str, ...]:
        """Return all extensions for ``mime_type``, preferred first, or ``()``."""
        canonical = self.canonical_mime_type(mime_type)
        if canonical is None:
            return ()
        return self._by_mime[canonical]

    def preferred_extension(self, mime_type: str) -> str | None:
        """Return the preferred extension for ``mime_type`` or ``None``."""
        extensions = self.extensions_for_mime_type(mime_type)
        return extensions[0] if extensions else None

    def extension_map(self) -> dict[str, str]:
        """Return a copy of the extension -> MIME type map, sorted by extension."""
        return {ext: self._by_extension[ext] for ext in sorted(self._by_extension)}

    def mime_types(self) -> tuple[str, ...]:
        """Return all canonical MIME types in sorted order."""
        return tuple(sorted(self._by_mime))


_DEFAULT_MAPPER = MimeTypeExtensionMapper()


def mime_type_for_extension(extension: str) -> str | None:
    """Return the canonical MIME type for ``extension`` using the default table."""
    return _DEFAULT_MAPPER.mime_type_for_extension(extension)


def extensions_for_mime_type(mime_type: str) -> tuple[str, ...]:
    """Return the extensions for ``mime_type`` using the default table."""
    return _DEFAULT_MAPPER.extensions_for_mime_type(mime_type)


def preferred_extension(mime_type: str) -> str | None:
    """Return the preferred extension for ``mime_type`` using the default table."""
    return _DEFAULT_MAPPER.preferred_extension(mime_type)
