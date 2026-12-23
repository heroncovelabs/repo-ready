import unittest

from repo_ready.mime_type_extension_mapper_m23p1 import (
    DEFAULT_MIME_ALIASES,
    DEFAULT_MIME_TABLE,
    MimeTypeExtensionMapper,
    extensions_for_mime_type,
    mime_type_for_extension,
    normalize_extension,
    normalize_mime_type,
    preferred_extension,
)


class TestNormalizeExtension(unittest.TestCase):
    def test_strips_dot_whitespace_and_case(self) -> None:
        self.assertEqual(normalize_extension("png"), "png")
        self.assertEqual(normalize_extension(".PNG"), "png")
        self.assertEqual(normalize_extension("  .Jpeg\t"), "jpeg")

    def test_compound_and_special_characters(self) -> None:
        self.assertEqual(normalize_extension(".Tar.GZ"), "tar.gz")
        self.assertEqual(normalize_extension("c++"), "c++")
        self.assertEqual(normalize_extension("my_ext-1"), "my_ext-1")

    def test_rejects_non_string(self) -> None:
        for value in (None, 1, b"png", [".png"]):
            with self.subTest(value=value), self.assertRaises(TypeError):
                normalize_extension(value)  # type: ignore[arg-type]

    def test_rejects_empty(self) -> None:
        for value in ("", "   ", ".", " . "):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "empty"):
                normalize_extension(value)

    def test_rejects_malformed(self) -> None:
        for value in ("..png", "png.", "tar..gz", "a/b", "a\\b", "p ng", "pn*g", "é"):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "invalid extension"):
                normalize_extension(value)


class TestNormalizeMimeType(unittest.TestCase):
    def test_lowercases_and_strips(self) -> None:
        self.assertEqual(normalize_mime_type("  Text/HTML "), "text/html")

    def test_drops_parameters(self) -> None:
        self.assertEqual(normalize_mime_type("text/html; charset=UTF-8"), "text/html")
        self.assertEqual(normalize_mime_type("application/json;"), "application/json")

    def test_accepts_structured_subtypes(self) -> None:
        self.assertEqual(normalize_mime_type("image/svg+xml"), "image/svg+xml")
        self.assertEqual(
            normalize_mime_type("application/vnd.ms-excel"), "application/vnd.ms-excel"
        )

    def test_rejects_non_string(self) -> None:
        for value in (None, 3.5, b"text/plain"):
            with self.subTest(value=value), self.assertRaises(TypeError):
                normalize_mime_type(value)  # type: ignore[arg-type]

    def test_rejects_empty(self) -> None:
        for value in ("", "  ", "; charset=utf-8"):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "empty"):
                normalize_mime_type(value)

    def test_rejects_malformed(self) -> None:
        for value in ("text", "text/", "/html", "text/html/x", "text /html", "*/*", "te xt/plain"):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "invalid mime_type"):
                normalize_mime_type(value)


class TestDefaultLookups(unittest.TestCase):
    def test_mime_type_for_extension(self) -> None:
        cases = {
            "png": "image/png",
            ".JPG": "image/jpeg",
            "jpeg": "image/jpeg",
            "yml": "application/yaml",
            "tar.gz": "application/x-gtar-compressed",
            "md": "text/markdown",
            " .Py ": "text/x-python",
        }
        for extension, expected in cases.items():
            with self.subTest(extension=extension):
                self.assertEqual(mime_type_for_extension(extension), expected)

    def test_unknown_extension_returns_none(self) -> None:
        self.assertIsNone(mime_type_for_extension("unknownext"))
        self.assertIsNone(mime_type_for_extension("gz.tar"))

    def test_preferred_extension(self) -> None:
        self.assertEqual(preferred_extension("image/jpeg"), "jpg")
        self.assertEqual(preferred_extension("text/html; charset=utf-8"), "html")
        self.assertEqual(preferred_extension("APPLICATION/YAML"), "yaml")
        self.assertEqual(preferred_extension("text/plain"), "txt")

    def test_preferred_extension_resolves_aliases(self) -> None:
        self.assertEqual(preferred_extension("image/jpg"), "jpg")
        self.assertEqual(preferred_extension("application/x-javascript"), "js")
        self.assertEqual(preferred_extension("text/xml"), "xml")

    def test_unknown_mime_type(self) -> None:
        self.assertIsNone(preferred_extension("application/x-unknown"))
        self.assertEqual(extensions_for_mime_type("application/x-unknown"), ())

    def test_extensions_for_mime_type_order(self) -> None:
        self.assertEqual(extensions_for_mime_type("image/jpeg"), ("jpg", "jpeg", "jpe"))
        self.assertEqual(extensions_for_mime_type("text/html"), ("html", "htm"))

    def test_invalid_input_raises(self) -> None:
        with self.assertRaises(ValueError):
            mime_type_for_extension("")
        with self.assertRaises(TypeError):
            mime_type_for_extension(None)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            preferred_extension("not-a-mime")
        with self.assertRaises(TypeError):
            extensions_for_mime_type(42)  # type: ignore[arg-type]

    def test_round_trip_for_every_default_entry(self) -> None:
        for mime_type, extensions in DEFAULT_MIME_TABLE:
            preferred = preferred_extension(mime_type)
            with self.subTest(mime_type=mime_type):
                self.assertEqual(preferred, extensions[0])
                self.assertEqual(mime_type_for_extension(preferred), mime_type)
                for extension in extensions:
                    self.assertEqual(mime_type_for_extension(extension), mime_type)

    def test_every_default_alias_resolves(self) -> None:
        mapper = MimeTypeExtensionMapper()
        for alias, canonical in DEFAULT_MIME_ALIASES:
            with self.subTest(alias=alias):
                self.assertEqual(mapper.canonical_mime_type(alias), canonical)


class TestMimeTypeExtensionMapper(unittest.TestCase):
    def setUp(self) -> None:
        self.mapper = MimeTypeExtensionMapper(
            table=[
                ("Text/Plain", [".TXT", "log"]),
                ("image/png", ("png",)),
            ],
            aliases=[("text/x-plain", "text/plain")],
        )

    def test_custom_table_normalizes_entries(self) -> None:
        self.assertEqual(self.mapper.mime_type_for_extension("txt"), "text/plain")
        self.assertEqual(self.mapper.extensions_for_mime_type("text/plain"), ("txt", "log"))
        self.assertIsNone(self.mapper.mime_type_for_extension("jpg"))

    def test_canonical_mime_type(self) -> None:
        self.assertEqual(self.mapper.canonical_mime_type("TEXT/PLAIN"), "text/plain")
        self.assertEqual(self.mapper.canonical_mime_type("text/x-plain; a=b"), "text/plain")
        self.assertIsNone(self.mapper.canonical_mime_type("image/gif"))

    def test_extension_map_is_sorted_copy(self) -> None:
        extension_map = self.mapper.extension_map()
        self.assertEqual(
            extension_map, {"log": "text/plain", "png": "image/png", "txt": "text/plain"}
        )
        self.assertEqual(list(extension_map), ["log", "png", "txt"])
        extension_map["png"] = "changed/value"
        self.assertEqual(self.mapper.mime_type_for_extension("png"), "image/png")

    def test_mime_types_sorted(self) -> None:
        self.assertEqual(self.mapper.mime_types(), ("image/png", "text/plain"))

    def test_output_independent_of_input_order(self) -> None:
        reordered = MimeTypeExtensionMapper(
            table=[("image/png", ("png",)), ("text/plain", ("txt", "log"))],
            aliases=[],
        )
        self.assertEqual(reordered.extension_map(), self.mapper.extension_map())
        self.assertEqual(reordered.mime_types(), self.mapper.mime_types())

    def test_empty_table(self) -> None:
        empty = MimeTypeExtensionMapper(table=[], aliases=[])
        self.assertEqual(empty.mime_types(), ())
        self.assertEqual(empty.extension_map(), {})
        self.assertIsNone(empty.preferred_extension("text/plain"))

    def test_rejects_duplicate_mime_type(self) -> None:
        with self.assertRaisesRegex(ValueError, "duplicate mime_type"):
            MimeTypeExtensionMapper(
                table=[("text/plain", ("txt",)), ("TEXT/plain", ("log",))], aliases=[]
            )

    def test_rejects_extension_mapped_twice(self) -> None:
        with self.assertRaisesRegex(ValueError, "mapped to both"):
            MimeTypeExtensionMapper(
                table=[("text/plain", ("txt",)), ("text/markdown", (".TXT",))], aliases=[]
            )
        with self.assertRaisesRegex(ValueError, "mapped to both"):
            MimeTypeExtensionMapper(table=[("text/plain", ("txt", "txt"))], aliases=[])

    def test_rejects_missing_extensions(self) -> None:
        with self.assertRaisesRegex(ValueError, "no extensions"):
            MimeTypeExtensionMapper(table=[("text/plain", ())], aliases=[])

    def test_rejects_bare_string_extensions(self) -> None:
        with self.assertRaisesRegex(TypeError, "not a str"):
            MimeTypeExtensionMapper(table=[("text/plain", "txt")], aliases=[])

    def test_rejects_invalid_entries(self) -> None:
        with self.assertRaises(ValueError):
            MimeTypeExtensionMapper(table=[("plain", ("txt",))], aliases=[])
        with self.assertRaises(ValueError):
            MimeTypeExtensionMapper(table=[("text/plain", ("t xt",))], aliases=[])
        with self.assertRaises(TypeError):
            MimeTypeExtensionMapper(table=[("text/plain", (1,))], aliases=[])  # type: ignore[list-item]

    def test_rejects_bad_aliases(self) -> None:
        table = [("text/plain", ("txt",))]
        with self.assertRaisesRegex(ValueError, "unknown mime_type"):
            MimeTypeExtensionMapper(table=table, aliases=[("text/x-a", "text/html")])
        with self.assertRaisesRegex(ValueError, "already a canonical"):
            MimeTypeExtensionMapper(table=table, aliases=[("text/plain", "text/plain")])
        with self.assertRaisesRegex(ValueError, "duplicate alias"):
            MimeTypeExtensionMapper(
                table=table,
                aliases=[("text/x-a", "text/plain"), ("TEXT/X-A", "text/plain")],
            )
        with self.assertRaises(ValueError):
            MimeTypeExtensionMapper(table=table, aliases=[("bogus", "text/plain")])

    def test_repeated_lookups_are_stable(self) -> None:
        first = [MimeTypeExtensionMapper().extension_map() for _ in range(3)]
        self.assertEqual(first[0], first[1])
        self.assertEqual(list(first[0]), list(first[2]))


if __name__ == "__main__":
    unittest.main()
