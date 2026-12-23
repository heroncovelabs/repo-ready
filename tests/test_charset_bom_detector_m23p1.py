"""Tests for repo_ready.charset_bom_detector_m23p1."""

from __future__ import annotations

import dataclasses
import unittest

from repo_ready.charset_bom_detector_m23p1 import (
    BomInfo,
    DecodedText,
    decode_with_bom,
    detect_bom,
)


class TestPublicApi(unittest.TestCase):
    def test_bom_info_is_frozen_with_helpers(self) -> None:
        info = BomInfo(encoding="utf-8", bom=b"\xef\xbb\xbf")
        self.assertEqual(info.length, 3)
        self.assertEqual(info.to_dict(), {"encoding": "utf-8", "bom": "efbbbf"})
        with self.assertRaises(dataclasses.FrozenInstanceError):
            info.encoding = "utf-16-le"  # type: ignore[misc]

    def test_decoded_text_is_frozen_with_helpers(self) -> None:
        decoded = DecodedText(encoding="utf-8", text="hi", bom_length=3)
        self.assertEqual(
            decoded.to_dict(),
            {"encoding": "utf-8", "text": "hi", "bom_length": 3},
        )
        with self.assertRaises(dataclasses.FrozenInstanceError):
            decoded.text = "x"  # type: ignore[misc]


class TestDetectBom(unittest.TestCase):
    def test_utf8_bom(self) -> None:
        info = detect_bom(b"\xef\xbb\xbfabc")
        self.assertEqual(info, BomInfo(encoding="utf-8", bom=b"\xef\xbb\xbf"))

    def test_utf16_le_bom(self) -> None:
        info = detect_bom(b"\xff\xfeA\x00")
        self.assertEqual(info, BomInfo(encoding="utf-16-le", bom=b"\xff\xfe"))
        self.assertEqual(info.length, 2)

    def test_utf16_be_bom(self) -> None:
        info = detect_bom(b"\xfe\xff\x00A")
        self.assertEqual(info, BomInfo(encoding="utf-16-be", bom=b"\xfe\xff"))

    def test_utf32_le_bom_wins_over_utf16_le(self) -> None:
        info = detect_bom(b"\xff\xfe\x00\x00A\x00\x00\x00")
        self.assertEqual(
            info, BomInfo(encoding="utf-32-le", bom=b"\xff\xfe\x00\x00")
        )
        self.assertEqual(info.length, 4)

    def test_utf32_be_bom(self) -> None:
        info = detect_bom(b"\x00\x00\xfe\xff\x00\x00\x00A")
        self.assertEqual(
            info, BomInfo(encoding="utf-32-be", bom=b"\x00\x00\xfe\xff")
        )

    def test_utf16_le_bom_followed_by_nonzero_is_utf16(self) -> None:
        info = detect_bom(b"\xff\xfe\x41\x00")
        self.assertEqual(info.encoding, "utf-16-le")

    def test_no_bom_returns_none(self) -> None:
        self.assertIsNone(detect_bom(b"plain ascii"))
        self.assertIsNone(detect_bom(b""))

    def test_partial_bom_returns_none(self) -> None:
        self.assertIsNone(detect_bom(b"\xef\xbb"))
        self.assertIsNone(detect_bom(b"\xff"))
        self.assertIsNone(detect_bom(b"\x00\x00\xfe"))

    def test_bom_must_be_at_start(self) -> None:
        self.assertIsNone(detect_bom(b"x\xef\xbb\xbf"))

    def test_accepts_bytearray_and_memoryview(self) -> None:
        self.assertEqual(detect_bom(bytearray(b"\xfe\xff")).encoding, "utf-16-be")
        self.assertEqual(detect_bom(memoryview(b"\xef\xbb\xbf")).encoding, "utf-8")

    def test_rejects_non_bytes(self) -> None:
        for value in ("\ufeffabc", None, 3, [0xEF, 0xBB, 0xBF], True):
            with self.subTest(value=value), self.assertRaises(TypeError):
                detect_bom(value)  # type: ignore[arg-type]


class TestDecodeWithBom(unittest.TestCase):
    def test_utf8_decodes_and_strips_bom(self) -> None:
        decoded = decode_with_bom(b"\xef\xbb\xbf" + "héllo".encode("utf-8"))
        self.assertEqual(
            decoded, DecodedText(encoding="utf-8", text="héllo", bom_length=3)
        )

    def test_utf8_bom_only_gives_empty_text(self) -> None:
        decoded = decode_with_bom(b"\xef\xbb\xbf")
        self.assertEqual(decoded.text, "")
        self.assertEqual(decoded.bom_length, 3)

    def test_utf16_le_decodes(self) -> None:
        payload = b"\xff\xfe" + "héllo".encode("utf-16-le")
        decoded = decode_with_bom(payload)
        self.assertEqual(decoded.encoding, "utf-16-le")
        self.assertEqual(decoded.text, "héllo")
        self.assertEqual(decoded.bom_length, 2)

    def test_utf16_be_decodes(self) -> None:
        payload = b"\xfe\xff" + "hi".encode("utf-16-be")
        decoded = decode_with_bom(payload)
        self.assertEqual(
            decoded, DecodedText(encoding="utf-16-be", text="hi", bom_length=2)
        )

    def test_utf16_surrogate_pair_decodes(self) -> None:
        payload = b"\xff\xfe" + "\U0001f600".encode("utf-16-le")
        self.assertEqual(decode_with_bom(payload).text, "\U0001f600")

    def test_utf32_le_decodes(self) -> None:
        payload = b"\xff\xfe\x00\x00" + "é!".encode("utf-32-le")
        decoded = decode_with_bom(payload)
        self.assertEqual(
            decoded, DecodedText(encoding="utf-32-le", text="é!", bom_length=4)
        )

    def test_utf32_be_decodes(self) -> None:
        payload = b"\x00\x00\xfe\xff" + "ok".encode("utf-32-be")
        decoded = decode_with_bom(payload)
        self.assertEqual(
            decoded, DecodedText(encoding="utf-32-be", text="ok", bom_length=4)
        )

    def test_empty_text_after_each_bom(self) -> None:
        for bom in (b"\xfe\xff", b"\xff\xfe", b"\x00\x00\xfe\xff", b"\xff\xfe\x00\x00"):
            with self.subTest(bom=bom):
                self.assertEqual(decode_with_bom(bom).text, "")

    def test_accepts_bytearray(self) -> None:
        decoded = decode_with_bom(bytearray(b"\xef\xbb\xbfx"))
        self.assertEqual(decoded.text, "x")

    def test_missing_bom_is_rejected(self) -> None:
        for payload in (b"", b"hello", "héllo".encode("utf-8"), b"\xef\xbb"):
            with self.subTest(payload=payload), self.assertRaises(ValueError):
                decode_with_bom(payload)

    def test_invalid_utf8_after_bom_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            decode_with_bom(b"\xef\xbb\xbf\xff\xfe")

    def test_truncated_utf16_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            decode_with_bom(b"\xff\xfeA")

    def test_lone_surrogate_utf16_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            decode_with_bom(b"\xff\xfe\x00\xd8")

    def test_truncated_utf32_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            decode_with_bom(b"\x00\x00\xfe\xff\x41\x00\x00")

    def test_out_of_range_utf32_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            decode_with_bom(b"\xff\xfe\x00\x00\x00\x00\x11\x00")

    def test_rejects_non_bytes(self) -> None:
        with self.assertRaises(TypeError):
            decode_with_bom("text")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            decode_with_bom(None)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
