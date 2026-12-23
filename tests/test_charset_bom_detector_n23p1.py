import dataclasses
import unittest

from repo_ready.charset_bom_detector_n23p1 import (
    BomMatch,
    DecodedPayload,
    MissingBomError,
    decode_payload,
    detect_bom,
)

# Byte literals are spelled out so the tests do not mirror the implementation.
MARKS = (
    ("utf-8", b"\xef\xbb\xbf"),
    ("utf-16-le", b"\xff\xfe"),
    ("utf-16-be", b"\xfe\xff"),
    ("utf-32-le", b"\xff\xfe\x00\x00"),
    ("utf-32-be", b"\x00\x00\xfe\xff"),
)

# ASCII, Latin-1, BMP, and a supplementary-plane (surrogate pair) character.
SAMPLE = "A \u00e9 \u2713 \U0001f600\r\n\x00end"


class TestDetectBom(unittest.TestCase):
    def test_each_mark_with_and_without_payload(self) -> None:
        for encoding, bom in MARKS:
            for payload in (b"", "x".encode(encoding)):
                with self.subTest(encoding=encoding, payload=payload):
                    self.assertEqual(
                        detect_bom(bom + payload), BomMatch(encoding, bom)
                    )

    def test_no_mark_is_not_guessed(self) -> None:
        cases = [b"", b"plain ascii", "h\u00e9".encode("utf-8")]
        cases += ["text".encode(encoding) for encoding, _ in MARKS]
        for data in cases:
            with self.subTest(data=data):
                self.assertIsNone(detect_bom(data))

    def test_partial_marks_are_not_matched(self) -> None:
        for data in (b"\xef", b"\xef\xbb", b"\xff", b"\xfe", b"\x00\x00\xfe"):
            with self.subTest(data=data):
                self.assertIsNone(detect_bom(data))

    def test_mark_not_at_start_is_ignored(self) -> None:
        for encoding, bom in MARKS:
            with self.subTest(encoding=encoding):
                self.assertIsNone(detect_bom(b"x" + bom))

    def test_incomplete_utf32_le_mark_is_utf16_le(self) -> None:
        for data in (b"\xff\xfe\x00", b"\xff\xfeA\x00"):
            with self.subTest(data=data):
                self.assertEqual(detect_bom(data).encoding, "utf-16-le")

    def test_bytes_like_inputs(self) -> None:
        data = b"\xfe\xff\x00A"
        for value in (data, bytearray(data), memoryview(data)):
            with self.subTest(type=type(value).__name__):
                self.assertEqual(detect_bom(value).encoding, "utf-16-be")

    def test_non_bytes_rejected(self) -> None:
        for value in ("text", 4, None):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    detect_bom(value)

    def test_match_is_immutable(self) -> None:
        match = detect_bom(b"\xef\xbb\xbf")
        with self.assertRaises(dataclasses.FrozenInstanceError):
            match.encoding = "latin-1"


class TestDecodePayload(unittest.TestCase):
    def test_round_trip_each_encoding(self) -> None:
        for encoding, bom in MARKS:
            with self.subTest(encoding=encoding):
                result = decode_payload(bom + SAMPLE.encode(encoding))
                self.assertEqual(result, DecodedPayload(SAMPLE, encoding, bom))

    def test_mark_only_decodes_to_empty_text(self) -> None:
        for encoding, bom in MARKS:
            with self.subTest(encoding=encoding):
                self.assertEqual(decode_payload(bom).text, "")

    def test_only_one_mark_is_stripped(self) -> None:
        for encoding, bom in MARKS:
            with self.subTest(encoding=encoding):
                self.assertEqual(decode_payload(bom + bom).text, "\ufeff")

    def test_utf32_le_takes_precedence_over_utf16_le(self) -> None:
        result = decode_payload(b"\xff\xfe\x00\x00A\x00\x00\x00")
        self.assertEqual((result.encoding, result.text), ("utf-32-le", "A"))

    def test_bytes_like_inputs(self) -> None:
        data = b"\xef\xbb\xbfok"
        for value in (bytearray(data), memoryview(data)):
            with self.subTest(type=type(value).__name__):
                self.assertEqual(decode_payload(value).text, "ok")

    def test_missing_mark_without_fallback_raises(self) -> None:
        for data in (b"", b"hello"):
            with self.subTest(data=data):
                with self.assertRaises(MissingBomError):
                    decode_payload(data)

    def test_explicit_fallback_used_without_mark(self) -> None:
        self.assertEqual(
            decode_payload(b"caf\xe9", fallback="latin-1"),
            DecodedPayload("caf\u00e9", "latin-1", b""),
        )
        self.assertEqual(
            decode_payload(b"A\x00", fallback="utf-16-le").text, "A"
        )

    def test_mark_takes_precedence_over_fallback(self) -> None:
        result = decode_payload(b"\xfe\xff\x00A", fallback="latin-1")
        self.assertEqual((result.encoding, result.text), ("utf-16-be", "A"))

    def test_fallback_is_strict(self) -> None:
        with self.assertRaises(UnicodeDecodeError):
            decode_payload(b"caf\xe9", fallback="utf-8")

    def test_byte_order_dependent_fallback_rejected(self) -> None:
        for fallback in ("utf-16", "UTF16", "utf-32", "U32"):
            with self.subTest(fallback=fallback):
                with self.assertRaises(ValueError):
                    decode_payload(b"A\x00", fallback=fallback)

    def test_unknown_fallback_rejected(self) -> None:
        with self.assertRaises(LookupError):
            decode_payload(b"\xef\xbb\xbfA", fallback="no-such-codec")

    def test_non_bytes_rejected(self) -> None:
        for value in ("text", 4, None):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    decode_payload(value, fallback="utf-8")

    def test_malformed_payload_raises(self) -> None:
        cases = {
            "utf-8 invalid byte": b"\xef\xbb\xbf\xff",
            "utf-8 truncated": b"\xef\xbb\xbf\xe2\x9c",
            "utf-16-le odd length": b"\xff\xfeA",
            "utf-16-be lone surrogate": b"\xfe\xff\xd8\x00",
            "utf-32-le truncated": b"\xff\xfe\x00\x00A\x00",
            "utf-32-be out of range": b"\x00\x00\xfe\xff\x00\x11\x00\x00",
        }
        for name, data in cases.items():
            with self.subTest(name=name):
                with self.assertRaises(UnicodeDecodeError):
                    decode_payload(data)

    def test_error_offsets_refer_to_original_data(self) -> None:
        data = b"\xef\xbb\xbfab\xff"
        with self.assertRaises(UnicodeDecodeError) as caught:
            decode_payload(data)
        error = caught.exception
        self.assertEqual(error.object, data)
        self.assertEqual((error.start, error.end), (5, 6))


if __name__ == "__main__":
    unittest.main()
