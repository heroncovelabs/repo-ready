"""Deterministic mapping between normalized file extensions and MIME types.

The module keeps a small, explicit table of canonical MIME types and the file
extensions that belong to them.  Two directions are supported:

* :func:`extension_to_mime` maps a normalized extension (``"py"``, ``".py"``,
  ``"PY"``, ``"tar.gz"``) to its canonical MIME type.
* :func:`mime_to_extension` reverse-looks-up the *preferred* extension for a
  MIME type.  When several extensions map to the same MIME type the preferred
  one is chosen deterministically: the shortest extension wins, ties are
  broken by plain lexicographic order.

All lookups are pure and order-independent; invalid input raises
:class:`MimeMappingError` (a :class:`ValueError`) instead of returning a
surprising value.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from types import MappingProxyType

__all__ = [
    "MimeMappingError",
    "MimeTypeEntry",
    "EXTENSION_TO_MIME",
    "MIME_TO_EXTENSIONS",
    "canonical_mime",
    "extension_to_mime",
    "mime_to_extension",
    "mime_to_extensions",
    "normalize_extension",
    "normalize_mime",
    "register",
    "supported_extensions",
    "supported_mime_types",
]


class MimeMappingError(ValueError):
    """Raised for malformed extensions, MIME types or table entries."""


#: Canonical MIME type -> extensions, in the order they were declared.
_BASE_TABLE: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("application/gzip", ("gz", "tgz")),
    ("application/javascript", ("js", "mjs", "cjs")),
    ("application/json", ("json",)),
    ("application/ld+json", ("jsonld",)),
    ("application/octet-stream", ("bin",)),
    ("application/pdf", ("pdf",)),
    ("application/toml", ("toml",)),
    ("application/wasm", ("wasm",)),
    ("application/x-7z-compressed", ("7z",)),
    ("application/x-httpd-php", ("php",)),
    ("application/x-tar", ("tar",)),
    ("application/x-yaml", ("yaml", "yml")),
    ("application/xml", ("xml",)),
    ("application/zip", ("zip",)),
    ("audio/mpeg", ("mp3",)),
    ("audio/ogg", ("ogg", "oga")),
    ("font/otf", ("otf",)),
    ("font/ttf", ("ttf",)),
    ("font/woff", ("woff",)),
    ("font/woff2", ("woff2",)),
    ("image/gif", ("gif",)),
    ("image/jpeg", ("jpg", "jpeg")),
    ("image/png", ("png",)),
    ("image/svg+xml", ("svg",)),
    ("image/webp", ("webp",)),
    ("text/css", ("css",)),
    ("text/csv", ("csv",)),
    ("text/html", ("html", "htm")),
    ("text/markdown", ("md", "markdown")),
    ("text/plain", ("txt", "text")),
    ("text/tab-separated-values", ("tsv",)),
    ("text/x-python", ("py",)),
    ("video/mp4", ("mp4",)),
    ("video/webm", ("webm",)),
)


@dataclass(frozen=True, order=True)
class MimeTypeEntry:
    """One canonical MIME type and the extensions that map to it.

    ``extensions`` is sorted and de-duplicated; ``preferred`` is the
    deterministic reverse-lookup winner (shortest, then lexicographic).
    """

    mime: str
    extensions: tuple[str, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.mime, str) or not self.mime.strip():
            raise MimeMappingError("mime must be a non-empty string")
        if isinstance(self.extensions, str):
            raise MimeMappingError("extensions must be a sequence of strings")
        try:
            raw = tuple(self.extensions)
        except TypeError:
            raise MimeMappingError(
                "extensions must be a sequence of strings"
            ) from None
        if not raw:
            raise MimeMappingError(f"{self.mime!r}: extensions must not be empty")
        normalized = {normalize_extension(extension) for extension in raw}
        object.__setattr__(self, "extensions", tuple(sorted(normalized)))

    @property
    def preferred(self) -> str:
        """Return the preferred extension for this MIME type."""
        return _preferred(self.extensions)


def _preferred(extensions: Iterable[str]) -> str:
    return min(extensions, key=lambda extension: (len(extension), extension))


def normalize_extension(extension: str) -> str:
    """Return ``extension`` as a lowercase, dot-free, non-empty string.

    A single leading ``"."`` is dropped, surrounding whitespace is stripped and
    the result is lowercased, so ``".PY"``, ``"py"`` and ``" py "`` all become
    ``"py"``.  Compound extensions such as ``"tar.gz"`` are preserved.

    Raises :class:`MimeMappingError` for non-strings, empty values, values that
    still contain a path separator, a remaining leading dot, whitespace or a
    wildcard character.
    """
    if not isinstance(extension, str):
        raise MimeMappingError(
            f"extension must be a string, got {type(extension).__name__}"
        )
    text = extension.strip()
    if text.startswith("."):
        text = text[1:]
    text = text.lower()
    if not text:
        raise MimeMappingError(f"extension must be non-empty: {extension!r}")
    if text.startswith("."):
        raise MimeMappingError(f"extension must not start with '.': {extension!r}")
    if "/" in text or "\\" in text:
        raise MimeMappingError(
            f"extension must not contain a path separator: {extension!r}"
        )
    if any(char.isspace() for char in text):
        raise MimeMappingError(f"extension must not contain whitespace: {extension!r}")
    if "*" in text or "?" in text:
        raise MimeMappingError(
            f"extension must not contain wildcards: {extension!r}"
        )
    return text


def normalize_mime(mime: str) -> str:
    """Return ``mime`` lowercased with parameters (``; charset=...``) removed.

    Raises :class:`MimeMappingError` for non-strings, empty values and values
    without a ``type/subtype`` shape.
    """
    if not isinstance(mime, str):
        raise MimeMappingError(f"mime must be a string, got {type(mime).__name__}")
    text = mime.split(";", 1)[0].strip().lower()
    if not text:
        raise MimeMappingError(f"mime must be non-empty: {mime!r}")
    if text.count("/") != 1:
        raise MimeMappingError(f"mime must look like 'type/subtype': {mime!r}")
    major, minor = text.split("/", 1)
    if not major or not minor:
        raise MimeMappingError(f"mime must look like 'type/subtype': {mime!r}")
    if any(char.isspace() for char in text):
        raise MimeMappingError(f"mime must not contain whitespace: {mime!r}")
    return text


def _build(
    table: Iterable[tuple[str, Iterable[str]]],
) -> tuple[Mapping[str, str], Mapping[str, tuple[str, ...]]]:
    forward: dict[str, str] = {}
    reverse: dict[str, set[str]] = {}
    for mime, extensions in table:
        canonical = normalize_mime(mime)
        if isinstance(extensions, str):
            raise MimeMappingError(
                f"{canonical!r}: extensions must be a sequence of strings"
            )
        try:
            raw = tuple(extensions)
        except TypeError:
            raise MimeMappingError(
                f"{canonical!r}: extensions must be a sequence of strings"
            ) from None
        if not raw:
            raise MimeMappingError(f"{canonical!r}: extensions must not be empty")
        for extension in raw:
            normalized = normalize_extension(extension)
            existing = forward.get(normalized)
            if existing is not None and existing != canonical:
                raise MimeMappingError(
                    f"extension {normalized!r} maps to both {existing!r} "
                    f"and {canonical!r}"
                )
            forward[normalized] = canonical
            reverse.setdefault(canonical, set()).add(normalized)
    frozen_forward = MappingProxyType(dict(sorted(forward.items())))
    frozen_reverse = MappingProxyType(
        {mime: tuple(sorted(exts)) for mime, exts in sorted(reverse.items())}
    )
    return frozen_forward, frozen_reverse


#: Normalized extension -> canonical MIME type (read-only, sorted).
EXTENSION_TO_MIME: Mapping[str, str]
#: Canonical MIME type -> sorted extensions (read-only, sorted).
MIME_TO_EXTENSIONS: Mapping[str, tuple[str, ...]]
EXTENSION_TO_MIME, MIME_TO_EXTENSIONS = _build(_BASE_TABLE)


def extension_to_mime(extension: str) -> str:
    """Return the canonical MIME type for ``extension``.

    Raises :class:`MimeMappingError` for invalid input and for extensions that
    are not in the table.
    """
    normalized = normalize_extension(extension)
    try:
        return EXTENSION_TO_MIME[normalized]
    except KeyError:
        raise MimeMappingError(f"unknown extension: {normalized!r}") from None


def mime_to_extensions(mime: str) -> tuple[str, ...]:
    """Return every extension for ``mime``, sorted; ``()`` when unknown.

    Raises :class:`MimeMappingError` only for malformed MIME strings.
    """
    return MIME_TO_EXTENSIONS.get(normalize_mime(mime), ())


def mime_to_extension(mime: str) -> str:
    """Return the preferred extension for ``mime``.

    The preferred extension is the shortest one, ties broken lexicographically,
    so the result never depends on declaration order.  Raises
    :class:`MimeMappingError` for malformed or unknown MIME types.
    """
    canonical = normalize_mime(mime)
    extensions = MIME_TO_EXTENSIONS.get(canonical)
    if not extensions:
        raise MimeMappingError(f"unknown mime type: {canonical!r}")
    return _preferred(extensions)


def canonical_mime(mime: str) -> str:
    """Return the canonical spelling of ``mime`` if it is known.

    Raises :class:`MimeMappingError` for malformed or unknown MIME types.
    """
    canonical = normalize_mime(mime)
    if canonical not in MIME_TO_EXTENSIONS:
        raise MimeMappingError(f"unknown mime type: {canonical!r}")
    return canonical


def supported_extensions() -> tuple[str, ...]:
    """Return every known extension, sorted."""
    return tuple(EXTENSION_TO_MIME)


def supported_mime_types() -> tuple[str, ...]:
    """Return every known canonical MIME type, sorted."""
    return tuple(MIME_TO_EXTENSIONS)


def register(mime: str, extensions: Iterable[str]) -> MimeTypeEntry:
    """Add ``extensions`` for ``mime`` to the module tables.

    The tables are rebuilt from scratch so the result is identical to a table
    that had declared the entries up front.  Raises :class:`MimeMappingError`
    when an extension is already bound to a different MIME type.
    """
    global EXTENSION_TO_MIME, MIME_TO_EXTENSIONS
    canonical = normalize_mime(mime)
    if isinstance(extensions, str):
        raise MimeMappingError("extensions must be a sequence of strings")
    try:
        raw = tuple(extensions)
    except TypeError:
        raise MimeMappingError("extensions must be a sequence of strings") from None
    if not raw:
        raise MimeMappingError(f"{canonical!r}: extensions must not be empty")

    merged: dict[str, list[str]] = {
        known: list(exts) for known, exts in MIME_TO_EXTENSIONS.items()
    }
    merged.setdefault(canonical, [])
    for extension in raw:
        merged[canonical].append(normalize_extension(extension))
    EXTENSION_TO_MIME, MIME_TO_EXTENSIONS = _build(
        (known, tuple(exts)) for known, exts in merged.items()
    )
    return MimeTypeEntry(canonical, MIME_TO_EXTENSIONS[canonical])
