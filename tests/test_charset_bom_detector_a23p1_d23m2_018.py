import codecs
import unittest

from repo_ready.charset_bom_detector_a23p1_d23m2_018 import (
    BomError,
    BomResult,
    decode_with_bom,
    detect_bom,
)

TEXT = "héllo €"


class TestDetect(unittest.TestCase):
    def test_each_bom(self) -> None:
        cases = [
            (codecs.BOM_UTF8, "utf-8", 3),
            (codecs.BOM_UTF16_LE, "utf-16-le", 2),
            (codecs.BOM_UTF16_BE, "utf-16-be", 2),
            (codecs.BOM_UTF32_LE, "utf-32-le", 4),
            (codecs.BOM_UTF32_BE, "utf-32-be", 4),
        ]
        for bom, name, n in cases:
            self.assertEqual(detect_bom(bom + b"x"), BomResult(name, n))

    def test_utf32le_wins_over_utf16le(self) -> None:
        self.assertEqual(detect_bom(b"\xff\xfe\x00\x00").encoding, "utf-32-le")

    def test_utf16le_with_nonzero_following(self) -> None:
        self.assertEqual(detect_bom(b"\xff\xfe\x00\x01").encoding, "utf-16-le")

    def test_none(self) -> None:
        self.assertIsNone(detect_bom(b""))
        self.assertIsNone(detect_bom(b"\xef\xbb"))
        self.assertIsNone(detect_bom(b"abc"))

    def test_type_error(self) -> None:
        with self.assertRaises(TypeError):
            detect_bom("abc")  # type: ignore[arg-type]


class TestDecode(unittest.TestCase):
    def test_roundtrip(self) -> None:
        for bom, enc in [
            (codecs.BOM_UTF8, "utf-8"),
            (codecs.BOM_UTF16_LE, "utf-16-le"),
            (codecs.BOM_UTF16_BE, "utf-16-be"),
            (codecs.BOM_UTF32_LE, "utf-32-le"),
            (codecs.BOM_UTF32_BE, "utf-32-be"),
        ]:
            self.assertEqual(decode_with_bom(bom + TEXT.encode(enc)), TEXT)

    def test_bom_only_is_empty(self) -> None:
        self.assertEqual(decode_with_bom(codecs.BOM_UTF8), "")

    def test_fallback(self) -> None:
        self.assertEqual(decode_with_bom(b"abc", "ascii"), "abc")

    def test_bom_overrides_fallback(self) -> None:
        data = codecs.BOM_UTF8 + b"abc"
        self.assertEqual(decode_with_bom(data, "latin-1"), "abc")

    def test_no_bom_no_fallback(self) -> None:
        with self.assertRaises(BomError):
            decode_with_bom(b"abc")

    def test_bad_fallback(self) -> None:
        with self.assertRaises(BomError):
            decode_with_bom(b"abc", "no-such-codec")
        with self.assertRaises(BomError):
            decode_with_bom(b"abc", "")

    def test_invalid_payload(self) -> None:
        with self.assertRaises(BomError):
            decode_with_bom(codecs.BOM_UTF8 + b"\xff")
        with self.assertRaises(BomError):
            decode_with_bom(codecs.BOM_UTF16_LE + b"\x00")

    def test_type_error(self) -> None:
        with self.assertRaises(TypeError):
            decode_with_bom(None)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
