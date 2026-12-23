import unittest

from repo_ready.charset_bom_detector_c23p1 import (
    BomDecodeError,
    BomResult,
    decode_with_bom,
    detect_bom,
)

TEXT = "héllo €"


class TestDetect(unittest.TestCase):
    def test_all_boms(self) -> None:
        cases = {
            b"\xef\xbb\xbfa": ("utf-8", 3),
            b"\xff\xfea\x00": ("utf-16-le", 2),
            b"\xfe\xff\x00a": ("utf-16-be", 2),
            b"\xff\xfe\x00\x00a\x00\x00\x00": ("utf-32-le", 4),
            b"\x00\x00\xfe\xff\x00\x00\x00a": ("utf-32-be", 4),
        }
        for data, (enc, n) in cases.items():
            self.assertEqual(detect_bom(data), BomResult(enc, n))

    def test_none(self) -> None:
        self.assertIsNone(detect_bom(b""))
        self.assertIsNone(detect_bom(b"abc"))
        self.assertIsNone(detect_bom(b"\xef\xbb"))
        self.assertIsNone(detect_bom(b"\xff"))

    def test_bad_type(self) -> None:
        for bad in ("str", None, 5):
            with self.assertRaises(BomDecodeError):
                detect_bom(bad)  # type: ignore[arg-type]

    def test_bytearray(self) -> None:
        self.assertEqual(detect_bom(bytearray(b"\xfe\xff")).encoding, "utf-16-be")


class TestDecode(unittest.TestCase):
    def test_roundtrip(self) -> None:
        for codec, bom in [
            ("utf-8", b"\xef\xbb\xbf"),
            ("utf-16-le", b"\xff\xfe"),
            ("utf-16-be", b"\xfe\xff"),
            ("utf-32-le", b"\xff\xfe\x00\x00"),
            ("utf-32-be", b"\x00\x00\xfe\xff"),
        ]:
            self.assertEqual(decode_with_bom(bom + TEXT.encode(codec)), TEXT)

    def test_empty_payload(self) -> None:
        self.assertEqual(decode_with_bom(b"\xff\xfe"), "")
        self.assertEqual(decode_with_bom(b"\xef\xbb\xbf"), "")

    def test_utf32le_preferred_over_utf16le(self) -> None:
        self.assertEqual(decode_with_bom(b"\xff\xfe\x00\x00"), "")

    def test_no_bom_requires_default(self) -> None:
        with self.assertRaises(BomDecodeError):
            decode_with_bom(b"abc")
        self.assertEqual(decode_with_bom(b"abc", "utf-8"), "abc")

    def test_bad_default(self) -> None:
        with self.assertRaises(BomDecodeError):
            decode_with_bom(b"abc", "latin-1")

    def test_bom_overrides_default(self) -> None:
        self.assertEqual(decode_with_bom(b"\xfe\xff\x00a", "utf-8"), "a")

    def test_invalid_payloads(self) -> None:
        bad = [
            b"\xef\xbb\xbf\xff",
            b"\xff\xfea",  # odd length
            b"\xff\xfe\x00\xd8",  # lone surrogate
            b"\xff\xfe\x00\x00\x01",  # truncated utf-32
            b"\x00\x00\xfe\xff\x00\x11\x00\x00",  # out of range
        ]
        for data in bad:
            with self.assertRaises(BomDecodeError):
                decode_with_bom(data)

    def test_bad_type(self) -> None:
        with self.assertRaises(BomDecodeError):
            decode_with_bom("text")  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
