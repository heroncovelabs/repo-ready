import unittest

from repo_ready.mime_type_extension_mapper_a23p1_d23m2_139 import (
    extensions_for_mime,
    mime_for_extension,
    mime_for_path,
    normalize_extension,
    normalize_mime_type,
    preferred_extension,
)


class TestNormalizeExtension(unittest.TestCase):
    def test_strips_dot_case_and_whitespace(self) -> None:
        self.assertEqual(normalize_extension(".PNG"), "png")
        self.assertEqual(normalize_extension("  Json  "), "json")
        self.assertEqual(normalize_extension("tar_gz"), "tar_gz")

    def test_only_one_leading_dot_removed(self) -> None:
        with self.assertRaises(ValueError):
            normalize_extension("..txt")

    def test_empty_inputs_rejected(self) -> None:
        for value in ("", ".", "   ", " . "):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    normalize_extension(value)

    def test_malformed_inputs_rejected(self) -> None:
        for value in ("tar.gz", "a/b", "png!", "-png", "p ng"):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    normalize_extension(value)

    def test_non_string_rejected(self) -> None:
        with self.assertRaises(TypeError):
            normalize_extension(None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            normalize_extension(3)  # type: ignore[arg-type]


class TestNormalizeMimeType(unittest.TestCase):
    def test_lowercases_and_drops_parameters(self) -> None:
        self.assertEqual(normalize_mime_type(" Text/HTML; charset=utf-8 "), "text/html")
        self.assertEqual(normalize_mime_type("image/svg+xml"), "image/svg+xml")

    def test_empty_rejected(self) -> None:
        for value in ("", "   ", "; charset=utf-8"):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    normalize_mime_type(value)

    def test_malformed_rejected(self) -> None:
        for value in ("text", "text/", "/html", "a b/c", "text/html/x"):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    normalize_mime_type(value)

    def test_non_string_rejected(self) -> None:
        with self.assertRaises(TypeError):
            normalize_mime_type(b"text/plain")  # type: ignore[arg-type]


class TestForwardLookup(unittest.TestCase):
    def test_known_extensions(self) -> None:
        self.assertEqual(mime_for_extension("txt"), "text/plain")
        self.assertEqual(mime_for_extension(".JSON"), "application/json")
        self.assertEqual(mime_for_extension("svg"), "image/svg+xml")
        self.assertEqual(mime_for_extension("jpg"), "image/jpeg")
        self.assertEqual(mime_for_extension("jpeg"), "image/jpeg")

    def test_unknown_extension_returns_none(self) -> None:
        self.assertIsNone(mime_for_extension("unknownext"))

    def test_malformed_extension_raises(self) -> None:
        with self.assertRaises(ValueError):
            mime_for_extension("")
        with self.assertRaises(ValueError):
            mime_for_extension("a.b")


class TestReverseLookup(unittest.TestCase):
    def test_multiple_extensions_in_preference_order(self) -> None:
        self.assertEqual(extensions_for_mime("image/jpeg"), ("jpg", "jpeg"))
        self.assertEqual(extensions_for_mime("application/yaml"), ("yaml", "yml"))
        self.assertEqual(extensions_for_mime("text/html"), ("html", "htm"))

    def test_single_extension(self) -> None:
        self.assertEqual(extensions_for_mime("application/pdf"), ("pdf",))

    def test_mime_normalized_before_lookup(self) -> None:
        self.assertEqual(extensions_for_mime("IMAGE/JPEG; q=1"), ("jpg", "jpeg"))

    def test_unknown_mime_gives_empty_tuple(self) -> None:
        self.assertEqual(extensions_for_mime("application/x-unknown"), ())

    def test_malformed_mime_raises(self) -> None:
        with self.assertRaises(ValueError):
            extensions_for_mime("image")

    def test_preferred_extension(self) -> None:
        self.assertEqual(preferred_extension("image/jpeg"), "jpg")
        self.assertEqual(preferred_extension("application/yaml"), "yaml")
        self.assertEqual(preferred_extension("text/javascript"), "js")

    def test_preferred_extension_unknown_is_none(self) -> None:
        self.assertIsNone(preferred_extension("application/x-unknown"))

    def test_preferred_extension_malformed_raises(self) -> None:
        with self.assertRaises(ValueError):
            preferred_extension("")

    def test_round_trip_is_consistent(self) -> None:
        for mime in ("text/html", "image/jpeg", "application/json"):
            with self.subTest(mime=mime):
                preferred = preferred_extension(mime)
                self.assertIsNotNone(preferred)
                self.assertEqual(mime_for_extension(preferred), mime)  # type: ignore[arg-type]


class TestMimeForPath(unittest.TestCase):
    def test_uses_final_suffix(self) -> None:
        self.assertEqual(mime_for_path("docs/Report.PDF"), "application/pdf")
        self.assertEqual(mime_for_path("archive.tar.gz"), "application/gzip")

    def test_no_suffix_or_unknown_suffix_is_none(self) -> None:
        self.assertIsNone(mime_for_path("Makefile"))
        self.assertIsNone(mime_for_path("data.unknownext"))
        self.assertIsNone(mime_for_path(".gitignore"))

    def test_empty_path_rejected(self) -> None:
        with self.assertRaises(ValueError):
            mime_for_path("   ")

    def test_non_string_path_rejected(self) -> None:
        with self.assertRaises(TypeError):
            mime_for_path(None)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
