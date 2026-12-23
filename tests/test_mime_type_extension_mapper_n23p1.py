import unittest

from repo_ready.mime_type_extension_mapper_n23p1 import (
    DEFAULT_MIME_TYPE,
    MIME_TYPE_EXTENSIONS,
    build_extension_index,
    extensions_for_mime_type,
    mime_type_for_extension,
    normalize_extension,
    normalize_mime_type,
    preferred_extension,
)


class TestNormalizeExtension(unittest.TestCase):
    def test_strips_dot_whitespace_and_case(self) -> None:
        self.assertEqual(normalize_extension(" .JPG "), "jpg")
        self.assertEqual(normalize_extension("Json"), "json")

    def test_keeps_inner_dots_and_symbols(self) -> None:
        self.assertEqual(normalize_extension(".tar.gz"), "tar.gz")
        self.assertEqual(normalize_extension("c++"), "c++")
        self.assertEqual(normalize_extension("my_ext-2"), "my_ext-2")

    def test_removes_only_one_leading_dot(self) -> None:
        with self.assertRaises(ValueError):
            normalize_extension("..txt")

    def test_empty_values_rejected(self) -> None:
        for value in ("", "   ", ".", " . "):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "must not be empty"):
                    normalize_extension(value)

    def test_malformed_values_rejected(self) -> None:
        for value in ("a/b", "a\\b", "t xt", "-txt", "tx*t", "ä", "txt\n.md"):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "invalid extension"):
                    normalize_extension(value)

    def test_non_string_rejected(self) -> None:
        for value in (None, 3, b"txt", ["txt"]):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    normalize_extension(value)  # type: ignore[arg-type]


class TestNormalizeMimeType(unittest.TestCase):
    def test_strips_parameters_whitespace_and_case(self) -> None:
        self.assertEqual(normalize_mime_type(" Text/HTML; charset=UTF-8"), "text/html")
        self.assertEqual(normalize_mime_type("image/svg+xml"), "image/svg+xml")

    def test_empty_values_rejected(self) -> None:
        for value in ("", "  ", "; charset=utf-8"):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "must not be empty"):
                    normalize_mime_type(value)

    def test_malformed_values_rejected(self) -> None:
        for value in ("text", "text/", "/html", "text/html/extra", "text /html", "te xt/html"):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "invalid mime_type"):
                    normalize_mime_type(value)

    def test_overlong_name_rejected(self) -> None:
        with self.assertRaises(ValueError):
            normalize_mime_type("text/" + "a" * 128)
        self.assertEqual(normalize_mime_type("text/" + "a" * 127), "text/" + "a" * 127)

    def test_non_string_rejected(self) -> None:
        with self.assertRaises(TypeError):
            normalize_mime_type(None)  # type: ignore[arg-type]


class TestMimeTypeForExtension(unittest.TestCase):
    def test_known_extensions(self) -> None:
        cases = {
            "json": "application/json",
            ".PNG": "image/png",
            "jpeg": "image/jpeg",
            "jpe": "image/jpeg",
            "yml": "application/yaml",
            "htm": "text/html",
            "mjs": "application/javascript",
            "py": "text/x-python",
        }
        for extension, expected in cases.items():
            with self.subTest(extension=extension):
                self.assertEqual(mime_type_for_extension(extension), expected)

    def test_unknown_extension_returns_default(self) -> None:
        self.assertIsNone(mime_type_for_extension("unknownext"))
        self.assertEqual(
            mime_type_for_extension("unknownext", DEFAULT_MIME_TYPE),
            "application/octet-stream",
        )

    def test_compound_extension_not_split(self) -> None:
        self.assertIsNone(mime_type_for_extension("tar.gz"))

    def test_invalid_extension_raises_even_with_default(self) -> None:
        with self.assertRaises(ValueError):
            mime_type_for_extension("", DEFAULT_MIME_TYPE)
        with self.assertRaises(TypeError):
            mime_type_for_extension(42)  # type: ignore[arg-type]


class TestReverseLookup(unittest.TestCase):
    def test_preferred_extension(self) -> None:
        self.assertEqual(preferred_extension("image/jpeg"), "jpg")
        self.assertEqual(preferred_extension("TEXT/HTML; charset=utf-8"), "html")
        self.assertEqual(preferred_extension("application/yaml"), "yaml")
        self.assertEqual(preferred_extension(DEFAULT_MIME_TYPE), "bin")

    def test_extensions_for_mime_type_preferred_first(self) -> None:
        self.assertEqual(extensions_for_mime_type("image/jpeg"), ("jpg", "jpeg", "jpe"))
        self.assertEqual(extensions_for_mime_type("application/json"), ("json",))

    def test_unknown_mime_type(self) -> None:
        self.assertIsNone(preferred_extension("application/x-unknown"))
        self.assertEqual(extensions_for_mime_type("application/x-unknown"), ())

    def test_invalid_mime_type_raises(self) -> None:
        with self.assertRaises(ValueError):
            preferred_extension("not-a-mime")
        with self.assertRaises(TypeError):
            extensions_for_mime_type(None)  # type: ignore[arg-type]

    def test_round_trip_for_every_entry(self) -> None:
        for mime_type, extensions in MIME_TYPE_EXTENSIONS.items():
            with self.subTest(mime_type=mime_type):
                self.assertEqual(mime_type, normalize_mime_type(mime_type))
                self.assertEqual(preferred_extension(mime_type), extensions[0])
                for extension in extensions:
                    self.assertEqual(mime_type_for_extension(extension), mime_type)

    def test_results_are_deterministic(self) -> None:
        first = [preferred_extension(m) for m in MIME_TYPE_EXTENSIONS]
        second = [preferred_extension(m) for m in MIME_TYPE_EXTENSIONS]
        self.assertEqual(first, second)

    def test_table_is_read_only(self) -> None:
        with self.assertRaises(TypeError):
            MIME_TYPE_EXTENSIONS["text/x-new"] = ("new",)  # type: ignore[index]


class TestBuildExtensionIndex(unittest.TestCase):
    def test_normalizes_and_sorts(self) -> None:
        index = build_extension_index({"Text/Plain": (".TXT", "log"), "image/png": ("png",)})
        self.assertEqual(index, {"log": "text/plain", "png": "image/png", "txt": "text/plain"})
        self.assertEqual(list(index), ["log", "png", "txt"])

    def test_builtin_table_is_consistent(self) -> None:
        index = build_extension_index(MIME_TYPE_EXTENSIONS)
        total = sum(len(extensions) for extensions in MIME_TYPE_EXTENSIONS.values())
        self.assertEqual(len(index), total)

    def test_empty_table(self) -> None:
        self.assertEqual(build_extension_index({}), {})

    def test_conflicting_extension_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "mapped to both"):
            build_extension_index({"text/plain": ("txt",), "text/x-other": (".TXT",)})

    def test_duplicate_mime_type_after_normalization_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "duplicate mime_type"):
            build_extension_index({"text/plain": ("txt",), "TEXT/PLAIN": ("log",)})

    def test_missing_extensions_rejected(self) -> None:
        for extensions in ((), "txt"):
            with self.subTest(extensions=extensions):
                with self.assertRaisesRegex(ValueError, "non-empty tuple"):
                    build_extension_index({"text/plain": extensions})  # type: ignore[dict-item]

    def test_invalid_entries_rejected(self) -> None:
        with self.assertRaises(ValueError):
            build_extension_index({"plain": ("txt",)})
        with self.assertRaises(ValueError):
            build_extension_index({"text/plain": ("bad ext",)})


if __name__ == "__main__":
    unittest.main()
