"""Tests for :mod:`repo_ready.mime_type_extension_mapper`."""

from __future__ import annotations

import pytest

from repo_ready import mime_type_extension_mapper as mapper
from repo_ready.mime_type_extension_mapper import (
    EXTENSION_TO_MIME,
    MIME_TO_EXTENSIONS,
    MimeMappingError,
    MimeTypeEntry,
    canonical_mime,
    extension_to_mime,
    mime_to_extension,
    mime_to_extensions,
    normalize_extension,
    normalize_mime,
    register,
    supported_extensions,
    supported_mime_types,
)


@pytest.fixture(autouse=True)
def _restore_tables() -> object:
    """Keep the module tables pristine even if a test registers entries."""
    forward = dict(EXTENSION_TO_MIME)
    reverse = dict(MIME_TO_EXTENSIONS)
    yield
    mapper.EXTENSION_TO_MIME = mapper.MappingProxyType(forward)
    mapper.MIME_TO_EXTENSIONS = mapper.MappingProxyType(reverse)


# --------------------------------------------------------------------------
# normalize_extension
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("py", "py"),
        (".py", "py"),
        ("PY", "py"),
        (".Py", "py"),
        ("  py  ", "py"),
        (" .PY ", "py"),
        ("tar.gz", "tar.gz"),
        ("7z", "7z"),
        ("woff2", "woff2"),
    ],
)
def test_normalize_extension_happy_paths(raw: str, expected: str) -> None:
    assert normalize_extension(raw) == expected


@pytest.mark.parametrize(
    "raw",
    ["", "   ", ".", "..", "..py", "a/b", "a\\b", "p y", "*", "?", "*.py"],
)
def test_normalize_extension_rejects_invalid(raw: str) -> None:
    with pytest.raises(MimeMappingError):
        normalize_extension(raw)


@pytest.mark.parametrize("raw", [None, 3, b"py", ["py"]])
def test_normalize_extension_rejects_non_strings(raw: object) -> None:
    with pytest.raises(MimeMappingError):
        normalize_extension(raw)  # type: ignore[arg-type]


def test_normalize_extension_is_idempotent() -> None:
    for raw in (".PY", " tar.gz ", "JSON"):
        once = normalize_extension(raw)
        assert normalize_extension(once) == once


# --------------------------------------------------------------------------
# normalize_mime
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("text/plain", "text/plain"),
        ("TEXT/PLAIN", "text/plain"),
        (" text/plain ", "text/plain"),
        ("text/plain; charset=utf-8", "text/plain"),
        ("Application/JSON;charset=UTF-8", "application/json"),
    ],
)
def test_normalize_mime_happy_paths(raw: str, expected: str) -> None:
    assert normalize_mime(raw) == expected


@pytest.mark.parametrize(
    "raw",
    ["", "   ", "text", "text/", "/plain", "a/b/c", "text /plain", "text/ plain"],
)
def test_normalize_mime_rejects_invalid(raw: str) -> None:
    with pytest.raises(MimeMappingError):
        normalize_mime(raw)


@pytest.mark.parametrize("raw", [None, 1, b"text/plain"])
def test_normalize_mime_rejects_non_strings(raw: object) -> None:
    with pytest.raises(MimeMappingError):
        normalize_mime(raw)  # type: ignore[arg-type]


# --------------------------------------------------------------------------
# extension_to_mime
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("extension", "expected"),
    [
        ("py", "text/x-python"),
        (".py", "text/x-python"),
        ("PY", "text/x-python"),
        ("json", "application/json"),
        ("md", "text/markdown"),
        ("markdown", "text/markdown"),
        ("yml", "application/x-yaml"),
        ("yaml", "application/x-yaml"),
        ("jpg", "image/jpeg"),
        ("jpeg", "image/jpeg"),
        ("svg", "image/svg+xml"),
        ("tar", "application/x-tar"),
        ("gz", "application/gzip"),
        ("tgz", "application/gzip"),
        ("woff2", "font/woff2"),
        ("7z", "application/x-7z-compressed"),
    ],
)
def test_extension_to_mime_happy_paths(extension: str, expected: str) -> None:
    assert extension_to_mime(extension) == expected


@pytest.mark.parametrize("extension", ["", ".", "nope", "pyc", "tar.gz"])
def test_extension_to_mime_unknown(extension: str) -> None:
    with pytest.raises(MimeMappingError):
        extension_to_mime(extension)


def test_extension_to_mime_rejects_non_string() -> None:
    with pytest.raises(MimeMappingError):
        extension_to_mime(None)  # type: ignore[arg-type]


def test_extension_to_mime_is_case_and_dot_insensitive() -> None:
    assert extension_to_mime(".JSON") == extension_to_mime("json") == "application/json"


# --------------------------------------------------------------------------
# mime_to_extension / mime_to_extensions
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("mime", "expected"),
    [
        ("text/x-python", "py"),
        ("application/json", "json"),
        ("text/markdown", "md"),
        ("application/x-yaml", "yml"),
        ("image/jpeg", "jpg"),
        ("text/html", "htm"),
        ("text/plain", "txt"),
        ("application/gzip", "gz"),
        ("image/svg+xml", "svg"),
    ],
)
def test_mime_to_extension_prefers_shortest_then_lexicographic(
    mime: str, expected: str
) -> None:
    assert mime_to_extension(mime) == expected


def test_mime_to_extension_accepts_parameters_and_case() -> None:
    assert mime_to_extension("TEXT/PLAIN; charset=utf-8") == "txt"


def test_mime_to_extension_is_deterministic_across_calls() -> None:
    results = {mime_to_extension("image/jpeg") for _ in range(5)}
    assert results == {"jpg"}


@pytest.mark.parametrize("mime", ["application/x-nope", "text/x-unknown"])
def test_mime_to_extension_unknown(mime: str) -> None:
    with pytest.raises(MimeMappingError):
        mime_to_extension(mime)


@pytest.mark.parametrize("mime", ["", "plain", "a/b/c"])
def test_mime_to_extension_malformed(mime: str) -> None:
    with pytest.raises(MimeMappingError):
        mime_to_extension(mime)


def test_mime_to_extensions_returns_sorted_tuple() -> None:
    assert mime_to_extensions("image/jpeg") == ("jpeg", "jpg")
    assert mime_to_extensions("application/x-yaml") == ("yaml", "yml")
    assert mime_to_extensions("text/markdown") == ("markdown", "md")


def test_mime_to_extensions_unknown_is_empty() -> None:
    assert mime_to_extensions("application/x-nope") == ()


def test_mime_to_extensions_malformed_raises() -> None:
    with pytest.raises(MimeMappingError):
        mime_to_extensions("not-a-mime")


# --------------------------------------------------------------------------
# canonical_mime
# --------------------------------------------------------------------------


def test_canonical_mime_normalizes() -> None:
    assert canonical_mime("TEXT/PLAIN; charset=utf-8") == "text/plain"


@pytest.mark.parametrize("mime", ["application/x-nope", "", "plain"])
def test_canonical_mime_rejects_unknown_or_malformed(mime: str) -> None:
    with pytest.raises(MimeMappingError):
        canonical_mime(mime)


# --------------------------------------------------------------------------
# tables
# --------------------------------------------------------------------------


def test_tables_are_consistent_and_sorted() -> None:
    assert list(EXTENSION_TO_MIME) == sorted(EXTENSION_TO_MIME)
    assert list(MIME_TO_EXTENSIONS) == sorted(MIME_TO_EXTENSIONS)
    for extension, mime in EXTENSION_TO_MIME.items():
        assert extension == normalize_extension(extension)
        assert mime == normalize_mime(mime)
        assert extension in MIME_TO_EXTENSIONS[mime]
    for mime, extensions in MIME_TO_EXTENSIONS.items():
        assert extensions == tuple(sorted(extensions))
        assert extensions
        for extension in extensions:
            assert EXTENSION_TO_MIME[extension] == mime


def test_tables_are_read_only() -> None:
    with pytest.raises(TypeError):
        EXTENSION_TO_MIME["py"] = "text/plain"  # type: ignore[index]
    with pytest.raises(TypeError):
        MIME_TO_EXTENSIONS["text/plain"] = ("py",)  # type: ignore[index]


def test_supported_helpers_match_tables() -> None:
    assert supported_extensions() == tuple(sorted(EXTENSION_TO_MIME))
    assert supported_mime_types() == tuple(sorted(MIME_TO_EXTENSIONS))
    assert "py" in supported_extensions()
    assert "text/x-python" in supported_mime_types()


def test_round_trip_extension_to_mime_to_extension() -> None:
    for extension in supported_extensions():
        mime = extension_to_mime(extension)
        preferred = mime_to_extension(mime)
        assert extension_to_mime(preferred) == mime
        assert len(preferred) <= len(extension)


# --------------------------------------------------------------------------
# MimeTypeEntry
# --------------------------------------------------------------------------


def test_mime_type_entry_normalizes_and_sorts() -> None:
    entry = MimeTypeEntry("image/jpeg", (".JPEG", "jpg", "jpg"))
    assert entry.mime == "image/jpeg"
    assert entry.extensions == ("jpeg", "jpg")
    assert entry.preferred == "jpg"


def test_mime_type_entry_preferred_breaks_ties_lexicographically() -> None:
    assert MimeTypeEntry("text/plain", ("bb", "aa")).preferred == "aa"


def test_mime_type_entry_is_hashable_and_ordered() -> None:
    first = MimeTypeEntry("a/b", ("x",))
    second = MimeTypeEntry("a/c", ("y",))
    assert first < second
    assert {first, second} == {first, second}


@pytest.mark.parametrize(
    ("mime", "extensions"),
    [
        ("", ("py",)),
        ("   ", ("py",)),
        ("text/plain", ()),
        ("text/plain", "py"),
        ("text/plain", (".",)),
        ("text/plain", ("a/b",)),
    ],
)
def test_mime_type_entry_rejects_invalid(mime: str, extensions: object) -> None:
    with pytest.raises(MimeMappingError):
        MimeTypeEntry(mime, extensions)  # type: ignore[arg-type]


# --------------------------------------------------------------------------
# register
# --------------------------------------------------------------------------


def test_register_adds_new_mime_type() -> None:
    entry = register("application/x-demo", (".DEMO", "demo"))
    assert entry.mime == "application/x-demo"
    assert entry.extensions == ("demo",)
    assert extension_to_mime("demo") == "application/x-demo"
    assert mime_to_extension("application/x-demo") == "demo"


def test_register_extends_existing_mime_type() -> None:
    register("text/x-python", ("pyi",))
    assert extension_to_mime("pyi") == "text/x-python"
    assert mime_to_extensions("text/x-python") == ("py", "pyi")
    assert mime_to_extension("text/x-python") == "py"


def test_register_is_idempotent() -> None:
    register("application/x-demo", ("demo",))
    before = dict(EXTENSION_TO_MIME)
    register("application/x-demo", ("demo",))
    assert dict(EXTENSION_TO_MIME) == before


def test_register_rejects_conflicting_extension() -> None:
    with pytest.raises(MimeMappingError):
        register("application/x-demo", ("py",))
    assert "py" not in EXTENSION_TO_MIME or EXTENSION_TO_MIME["py"] == "text/x-python"


@pytest.mark.parametrize(
    ("mime", "extensions"),
    [
        ("", ("demo",)),
        ("not-a-mime", ("demo",)),
        ("application/x-demo", ()),
        ("application/x-demo", "demo"),
        ("application/x-demo", ("a/b",)),
    ],
)
def test_register_rejects_invalid(mime: str, extensions: object) -> None:
    with pytest.raises(MimeMappingError):
        register(mime, extensions)  # type: ignore[arg-type]


def test_register_does_not_mutate_on_failure() -> None:
    before_forward = dict(EXTENSION_TO_MIME)
    before_reverse = dict(MIME_TO_EXTENSIONS)
    with pytest.raises(MimeMappingError):
        register("application/x-demo", ("demo", "py"))
    assert dict(EXTENSION_TO_MIME) == before_forward
    assert dict(MIME_TO_EXTENSIONS) == before_reverse


# --------------------------------------------------------------------------
# error type
# --------------------------------------------------------------------------


def test_mime_mapping_error_is_value_error() -> None:
    assert issubclass(MimeMappingError, ValueError)
    with pytest.raises(ValueError):
        extension_to_mime("nope")
