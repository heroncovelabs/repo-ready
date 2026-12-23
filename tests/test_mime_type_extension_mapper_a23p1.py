import unittest

from repo_ready.mime_type_extension_mapper_a23p1 import (
    extensions_for_mime,
    known_extensions,
    known_mime_types,
    mime_type_for_extension,
    normalize_extension,
    normalize_mime_type,
    preferred_extension_for_mime,
)


class TestNormalizeExtension(unittest.TestCase):
    def test_strips_dot_whitespace_and_case(self) -> None:
        cases = {
            "jpg": "jpg",
            ".jpg": "jpg",
            "JPG": "jpg",
            ".JpG": "jpg",
            "  .png  ": "png",
            "7z": "7z",
        }
        for raw, expected in cases.items():
            with self.subTest(raw=raw):
                self.assertEqual(normalize_extension(raw), expected)

    def test_rejects_empty_and_malformed(self) -> None:
        for raw in ("", ".", "  ", "..txt", "tar.gz", "j-pg", "a/b", "x" * 17):
            with self.subTest(raw=raw):
                with self.assertRaises(ValueError):
                    normalize_extension(raw)

    def test_rejects_non_string(self) -> None:
        for raw in (None, 3, b"txt", ["txt"]):
            with self.subTest(raw=raw):
                with self.assertRaises(TypeError):
                    normalize_extension(raw)  # type: ignore[arg-type]

    def test_accepts_maximum_length(self) -> None:
        self.assertEqual(normalize_extension("a" * 16), "a" * 16)


class TestNormalizeMimeType(unittest.TestCase):
    def test_lowercases_strips_and_drops_parameters(self) -> None:
        cases = {
            "text/plain": "text/plain",
            "  Text/HTML  ": "text/html",
            "application/json; charset=utf-8": "application/json",
            "image/svg+xml;charset=UTF-8": "image/svg+xml",
        }
        for raw, expected in cases.items():
            with self.subTest(raw=raw):
                self.assertEqual(normalize_mime_type(raw), expected)

    def test_rejects_malformed(self) -> None:
        for raw in ("", "text", "text/", "/plain", "text/plain/extra", "te xt/plain", "; charset=utf-8"):
            with self.subTest(raw=raw):
                with self.assertRaises(ValueError):
                    normalize_mime_type(raw)

    def test_rejects_non_string(self) -> None:
        for raw in (None, 1, b"text/plain"):
            with self.subTest(raw=raw):
                with self.assertRaises(TypeError):
                    normalize_mime_type(raw)  # type: ignore[arg-type]


class TestMimeTypeForExtension(unittest.TestCase):
    def test_happy_paths(self) -> None:
        expected = {
            "html": "text/html",
            "htm": "text/html",
            "txt": "text/plain",
            "md": "text/markdown",
            "js": "text/javascript",
            "json": "application/json",
            "yml": "application/yaml",
            "pdf": "application/pdf",
            "jpg": "image/jpeg",
            "jpeg": "image/jpeg",
            "svg": "image/svg+xml",
            "ico": "image/vnd.microsoft.icon",
            "bin": "application/octet-stream",
        }
        for extension, mime_type in expected.items():
            with self.subTest(extension=extension):
                self.assertEqual(mime_type_for_extension(extension), mime_type)

    def test_normalizes_input(self) -> None:
        self.assertEqual(mime_type_for_extension(".PNG"), "image/png")
        self.assertEqual(mime_type_for_extension("  Json "), "application/json")

    def test_unknown_extension_returns_none(self) -> None:
        self.assertIsNone(mime_type_for_extension("zzz"))
        self.assertIsNone(mime_type_for_extension(".unknownext"))

    def test_invalid_input_raises(self) -> None:
        with self.assertRaises(ValueError):
            mime_type_for_extension("")
        with self.assertRaises(ValueError):
            mime_type_for_extension("a.b")
        with self.assertRaises(TypeError):
            mime_type_for_extension(None)  # type: ignore[arg-type]


class TestPreferredExtensionForMime(unittest.TestCase):
    def test_preferred_extensions(self) -> None:
        expected = {
            "text/html": "html",
            "text/plain": "txt",
            "text/markdown": "md",
            "text/javascript": "js",
            "application/yaml": "yaml",
            "image/jpeg": "jpg",
            "image/svg+xml": "svg",
            "application/octet-stream": "bin",
        }
        for mime_type, extension in expected.items():
            with self.subTest(mime_type=mime_type):
                self.assertEqual(preferred_extension_for_mime(mime_type), extension)

    def test_normalizes_input(self) -> None:
        self.assertEqual(preferred_extension_for_mime("Text/HTML; charset=utf-8"), "html")

    def test_unknown_mime_returns_none(self) -> None:
        self.assertIsNone(preferred_extension_for_mime("application/x-unknown"))

    def test_invalid_input_raises(self) -> None:
        with self.assertRaises(ValueError):
            preferred_extension_for_mime("not-a-mime")
        with self.assertRaises(TypeError):
            preferred_extension_for_mime(None)  # type: ignore[arg-type]

    def test_round_trip_preferred_is_consistent(self) -> None:
        for mime_type in known_mime_types():
            with self.subTest(mime_type=mime_type):
                preferred = preferred_extension_for_mime(mime_type)
                self.assertIsNotNone(preferred)
                self.assertEqual(mime_type_for_extension(preferred), mime_type)  # type: ignore[arg-type]


class TestExtensionsForMime(unittest.TestCase):
    def test_lists_all_extensions_preferred_first(self) -> None:
        self.assertEqual(extensions_for_mime("image/jpeg"), ("jpg", "jpeg"))
        self.assertEqual(extensions_for_mime("text/plain"), ("txt", "text"))
        self.assertEqual(extensions_for_mime("application/yaml"), ("yaml", "yml"))

    def test_single_extension_mime(self) -> None:
        self.assertEqual(extensions_for_mime("application/pdf"), ("pdf",))

    def test_unknown_mime_returns_empty_tuple(self) -> None:
        self.assertEqual(extensions_for_mime("application/x-unknown"), ())

    def test_invalid_input_raises(self) -> None:
        with self.assertRaises(ValueError):
            extensions_for_mime("garbage")
        with self.assertRaises(TypeError):
            extensions_for_mime(42)  # type: ignore[arg-type]

    def test_every_extension_maps_back_to_its_mime(self) -> None:
        for extension in known_extensions():
            with self.subTest(extension=extension):
                mime_type = mime_type_for_extension(extension)
                self.assertIsNotNone(mime_type)
                self.assertIn(extension, extensions_for_mime(mime_type))  # type: ignore[arg-type]


class TestKnownCollections(unittest.TestCase):
    def test_sorted_and_unique(self) -> None:
        self.assertEqual(known_extensions(), tuple(sorted(set(known_extensions()))))
        self.assertEqual(known_mime_types(), tuple(sorted(set(known_mime_types()))))

    def test_stable_across_calls(self) -> None:
        self.assertEqual(known_extensions(), known_extensions())
        self.assertEqual(known_mime_types(), known_mime_types())

    def test_contains_expected_entries(self) -> None:
        self.assertIn("png", known_extensions())
        self.assertIn("image/png", known_mime_types())


if __name__ == "__main__":
    unittest.main()
