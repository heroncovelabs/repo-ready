import unittest

from repo_ready.mime_type_extension_mapper_c23p1 import (
    UnknownMimeMappingError,
    extensions_for_mime_type,
    known_extensions,
    known_mime_types,
    mime_type_for_extension,
    normalize_extension,
    normalize_mime_type,
    preferred_extension_for_mime_type,
)


class TestNormalizeExtension(unittest.TestCase):
    def test_strips_dot_whitespace_and_case(self) -> None:
        self.assertEqual(normalize_extension(" .JPG "), "jpg")
        self.assertEqual(normalize_extension("Png"), "png")

    def test_keeps_inner_separators(self) -> None:
        self.assertEqual(normalize_extension(".tar.gz"), "tar.gz")
        self.assertEqual(normalize_extension("C-X"), "c-x")
        self.assertEqual(normalize_extension("woff2"), "woff2")

    def test_rejects_empty(self) -> None:
        for value in ("", "   ", "."):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    normalize_extension(value)

    def test_rejects_malformed(self) -> None:
        for value in ("..jpg", "jp g", "a/b", "jpg.", "a..b", "-a", "é"):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    normalize_extension(value)

    def test_rejects_non_string(self) -> None:
        for value in (None, 1, b"jpg"):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    normalize_extension(value)  # type: ignore[arg-type]


class TestNormalizeMimeType(unittest.TestCase):
    def test_lowercases_and_drops_parameters(self) -> None:
        self.assertEqual(normalize_mime_type(" Text/HTML; charset=utf-8"), "text/html")
        self.assertEqual(normalize_mime_type("image/svg+xml"), "image/svg+xml")

    def test_rejects_malformed(self) -> None:
        for value in ("", "  ", "; charset=utf-8", "text", "text/", "/html", "text/html/x", "te xt/html"):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    normalize_mime_type(value)

    def test_rejects_non_string(self) -> None:
        with self.assertRaises(TypeError):
            normalize_mime_type(None)  # type: ignore[arg-type]


class TestMimeTypeForExtension(unittest.TestCase):
    def test_known_extensions(self) -> None:
        expected = {
            "jpg": "image/jpeg",
            ".JPEG": "image/jpeg",
            "htm": "text/html",
            "json": "application/json",
            "yml": "application/yaml",
            "mjs": "application/javascript",
            "svg": "image/svg+xml",
            "py": "text/x-python",
        }
        for extension, mime_type in expected.items():
            with self.subTest(extension=extension):
                self.assertEqual(mime_type_for_extension(extension), mime_type)

    def test_unknown_extension(self) -> None:
        with self.assertRaises(UnknownMimeMappingError) as ctx:
            mime_type_for_extension(".XYZ")
        self.assertIn("'xyz'", str(ctx.exception))
        self.assertIsInstance(ctx.exception, LookupError)

    def test_invalid_extension_is_value_error(self) -> None:
        with self.assertRaises(ValueError):
            mime_type_for_extension("")
        with self.assertRaises(TypeError):
            mime_type_for_extension(3)  # type: ignore[arg-type]


class TestReverseLookup(unittest.TestCase):
    def test_preferred_extension(self) -> None:
        self.assertEqual(preferred_extension_for_mime_type("image/jpeg"), "jpg")
        self.assertEqual(preferred_extension_for_mime_type("TEXT/HTML; charset=utf-8"), "html")
        self.assertEqual(preferred_extension_for_mime_type("application/yaml"), "yaml")
        self.assertEqual(preferred_extension_for_mime_type("text/plain"), "txt")

    def test_extensions_preferred_first(self) -> None:
        self.assertEqual(extensions_for_mime_type("image/jpeg"), ("jpg", "jpeg", "jpe"))
        self.assertEqual(extensions_for_mime_type("application/pdf"), ("pdf",))

    def test_unknown_mime_type(self) -> None:
        with self.assertRaises(UnknownMimeMappingError):
            preferred_extension_for_mime_type("application/x-unknown")
        with self.assertRaises(UnknownMimeMappingError):
            extensions_for_mime_type("Application/X-Unknown")

    def test_invalid_mime_type(self) -> None:
        with self.assertRaises(ValueError):
            preferred_extension_for_mime_type("not-a-mime")
        with self.assertRaises(TypeError):
            extensions_for_mime_type(["text/html"])  # type: ignore[arg-type]

    def test_round_trip_is_consistent(self) -> None:
        for mime_type in known_mime_types():
            with self.subTest(mime_type=mime_type):
                preferred = preferred_extension_for_mime_type(mime_type)
                self.assertEqual(mime_type_for_extension(preferred), mime_type)
                for extension in extensions_for_mime_type(mime_type):
                    self.assertEqual(mime_type_for_extension(extension), mime_type)


class TestKnownValues(unittest.TestCase):
    def test_sorted_and_deterministic(self) -> None:
        extensions = known_extensions()
        mime_types = known_mime_types()
        self.assertEqual(list(extensions), sorted(extensions))
        self.assertEqual(list(mime_types), sorted(mime_types))
        self.assertEqual(extensions, known_extensions())
        self.assertEqual(mime_types, known_mime_types())

    def test_every_extension_is_normalized(self) -> None:
        for extension in known_extensions():
            with self.subTest(extension=extension):
                self.assertEqual(normalize_extension(extension), extension)

    def test_every_mime_type_is_normalized(self) -> None:
        for mime_type in known_mime_types():
            with self.subTest(mime_type=mime_type):
                self.assertEqual(normalize_mime_type(mime_type), mime_type)

    def test_extension_count_matches_reverse_table(self) -> None:
        total = sum(len(extensions_for_mime_type(m)) for m in known_mime_types())
        self.assertEqual(total, len(known_extensions()))


if __name__ == "__main__":
    unittest.main()
