import unittest

from repo_ready import mime_type_extension_mapper_a23p1_d23m2_019 as m


class TestMimeMapper(unittest.TestCase):
    def test_normalize_extension(self) -> None:
        self.assertEqual(m.normalize_extension(" .PNG "), "png")
        self.assertEqual(m.normalize_extension("c++"), "c++")

    def test_normalize_extension_errors(self) -> None:
        for bad in ["", ".", "a b", "..gz", "a/b"]:
            with self.assertRaises(ValueError):
                m.normalize_extension(bad)
        with self.assertRaises(TypeError):
            m.normalize_extension(None)  # type: ignore[arg-type]

    def test_normalize_mime(self) -> None:
        self.assertEqual(m.normalize_mime_type("Text/HTML; charset=utf-8"), "text/html")

    def test_normalize_mime_errors(self) -> None:
        for bad in ["", "text", "/x", "a/b/c", "; x=y"]:
            with self.assertRaises(ValueError):
                m.normalize_mime_type(bad)
        with self.assertRaises(TypeError):
            m.normalize_mime_type(1)  # type: ignore[arg-type]

    def test_forward(self) -> None:
        self.assertEqual(m.mime_type_for_extension(".JPEG"), "image/jpeg")
        self.assertEqual(m.mime_type_for_extension("htm"), "text/html")
        with self.assertRaises(KeyError):
            m.mime_type_for_extension("nope")

    def test_reverse(self) -> None:
        self.assertEqual(m.preferred_extension("image/jpeg"), "jpg")
        self.assertEqual(m.preferred_extension("TEXT/plain; x=y"), "txt")
        self.assertEqual(m.extensions_for_mime_type("text/html"), ("html", "htm"))
        with self.assertRaises(KeyError):
            m.preferred_extension("x/unknown")

    def test_round_trip(self) -> None:
        for ext, mime in m.mapping_table().items():
            self.assertIn(ext, m.extensions_for_mime_type(mime))
            self.assertEqual(m.mime_type_for_extension(m.preferred_extension(mime)), mime)

    def test_filename(self) -> None:
        self.assertEqual(m.mime_type_for_filename("a/b/archive.tar.GZ"), "application/gzip")
        self.assertEqual(m.mime_type_for_filename("x\\y.json"), "application/json")
        for bad in ["README", ".hidden", ""]:
            with self.assertRaises(ValueError):
                m.mime_type_for_filename(bad)
        with self.assertRaises(KeyError):
            m.mime_type_for_filename("a.zzz")
        with self.assertRaises(TypeError):
            m.mime_type_for_filename(3)  # type: ignore[arg-type]

    def test_deterministic_table(self) -> None:
        table = m.mapping_table()
        self.assertEqual(list(table), sorted(table))
        self.assertEqual(table, m.mapping_table())


if __name__ == "__main__":
    unittest.main()
