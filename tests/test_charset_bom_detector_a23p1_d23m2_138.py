import dataclasses
import unittest

from repo_ready.charset_bom_detector_a23p1_d23m2_138 import (
    BOM_TABLE,
    BomError,
    DecodeError,
    DecodedPayload,
    UnknownEncodingError,
    decode_payload,
    detect_bom,
)


class TestDetectBom(unittest.TestCase):
    def test_utf8_bom(self) -> None:
        self.assertEqual(detect_bom(b"\xef\xbb\xbfhi"), ("utf-8", 3))

    def test_utf16_le_bom(self) -> None:
        self.assertEqual(detect_bom(b"\xff\xfeh\x00i\x00"), ("utf-16-le", 2))

    def test_utf16_be_bom(self) -> None:
        self.assertEqual(detect_bom(b"\xfe\xff\x00h\x00i"), ("utf-16-be", 2))

    def test_utf32_le_bom(self) -> None:
        self.assertEqual(detect_bom(b"\xff\xfe\x00\x00h\x00\x00\x00"), ("utf-32-le", 4))

    def test_utf32_be_bom(self) -> None:
        self.assertEqual(detect_bom(b"\x00\x00\xfe\xffh"), ("utf-32-be", 4))

    def test_utf32_le_takes_precedence_over_utf16_le(self) -> None:
        # FF FE 00 00 is UTF-32LE, not UTF-16LE followed by a NUL character.
        self.assertEqual(detect_bom(b"\xff\xfe\x00\x00"), ("utf-32-le", 4))

    def test_bom_only_inputs(self) -> None:
        self.assertEqual(detect_bom(b"\xef\xbb\xbf"), ("utf-8", 3))
        self.assertEqual(detect_bom(b"\xfe\xff"), ("utf-16-be", 2))

    def test_no_bom_returns_none(self) -> None:
        self.assertIsNone(detect_bom(b"hello"))

    def test_empty_returns_none(self) -> None:
        self.assertIsNone(detect_bom(b""))

    def test_partial_bom_returns_none(self) -> None:
        self.assertIsNone(detect_bom(b"\xef\xbb"))
        self.assertIsNone(detect_bom(b"\xff"))
        self.assertIsNone(detect_bom(b"\x00\x00\xfe"))

    def test_bom_not_at_start_is_ignored(self) -> None:
        self.assertIsNone(detect_bom(b"x\xef\xbb\xbf"))

    def test_bytearray_and_memoryview_accepted(self) -> None:
        self.assertEqual(detect_bom(bytearray(b"\xef\xbb\xbfa")), ("utf-8", 3))
        self.assertEqual(detect_bom(memoryview(b"\xfe\xff\x00a")), ("utf-16-be", 2))

    def test_non_bytes_rejected(self) -> None:
        with self.assertRaises(TypeError):
            detect_bom("\ufeffhi")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            detect_bom(None)  # type: ignore[arg-type]

    def test_bom_table_contents(self) -> None:
        self.assertEqual(
            BOM_TABLE,
            (
                (b"\xff\xfe\x00\x00", "utf-32-le"),
                (b"\x00\x00\xfe\xff", "utf-32-be"),
                (b"\xef\xbb\xbf", "utf-8"),
                (b"\xff\xfe", "utf-16-le"),
                (b"\xfe\xff", "utf-16-be"),
            ),
        )


class TestDecodePayload(unittest.TestCase):
    def test_utf8_decode(self) -> None:
        result = decode_payload(b"\xef\xbb\xbfhi")
        self.assertEqual(result, DecodedPayload(encoding="utf-8", text="hi", bom_length=3))

    def test_utf8_multibyte_text(self) -> None:
        payload = b"\xef\xbb\xbf" + "é✓".encode("utf-8")
        result = decode_payload(payload)
        self.assertEqual(result.text, "é✓")
        self.assertEqual(result.bom_length, 3)

    def test_utf16_le_decode(self) -> None:
        payload = b"\xff\xfe" + "hi".encode("utf-16-le")
        self.assertEqual(
            decode_payload(payload),
            DecodedPayload(encoding="utf-16-le", text="hi", bom_length=2),
        )

    def test_utf16_be_decode_with_surrogate_pair(self) -> None:
        payload = b"\xfe\xff" + "a\U0001f600".encode("utf-16-be")
        result = decode_payload(payload)
        self.assertEqual(result.encoding, "utf-16-be")
        self.assertEqual(result.text, "a\U0001f600")
        self.assertEqual(result.bom_length, 2)

    def test_utf32_le_decode(self) -> None:
        payload = b"\xff\xfe\x00\x00" + "hi".encode("utf-32-le")
        self.assertEqual(
            decode_payload(payload),
            DecodedPayload(encoding="utf-32-le", text="hi", bom_length=4),
        )

    def test_utf32_be_decode(self) -> None:
        payload = b"\x00\x00\xfe\xff" + "hi".encode("utf-32-be")
        self.assertEqual(
            decode_payload(payload),
            DecodedPayload(encoding="utf-32-be", text="hi", bom_length=4),
        )

    def test_bom_only_decodes_to_empty_text(self) -> None:
        self.assertEqual(
            decode_payload(b"\xef\xbb\xbf").text,
            "",
        )
        self.assertEqual(decode_payload(b"\xff\xfe").text, "")

    def test_utf32_le_bom_alone_is_not_utf16_with_nul(self) -> None:
        result = decode_payload(b"\xff\xfe\x00\x00")
        self.assertEqual(result.encoding, "utf-32-le")
        self.assertEqual(result.text, "")

    def test_bytearray_and_memoryview_decode(self) -> None:
        self.assertEqual(decode_payload(bytearray(b"\xef\xbb\xbfa")).text, "a")
        self.assertEqual(decode_payload(memoryview(b"\xfe\xff\x00a")).text, "a")

    def test_no_bom_raises_unknown_encoding(self) -> None:
        with self.assertRaises(UnknownEncodingError):
            decode_payload(b"plain ascii")

    def test_empty_payload_raises_unknown_encoding(self) -> None:
        with self.assertRaises(UnknownEncodingError):
            decode_payload(b"")

    def test_plain_utf8_without_bom_is_not_guessed(self) -> None:
        with self.assertRaises(UnknownEncodingError):
            decode_payload("héllo".encode("utf-8"))

    def test_non_bytes_rejected(self) -> None:
        with self.assertRaises(TypeError):
            decode_payload("\ufeffhi")  # type: ignore[arg-type]

    def test_invalid_utf8_body_raises_decode_error(self) -> None:
        with self.assertRaises(DecodeError) as ctx:
            decode_payload(b"\xef\xbb\xbf\xff")
        self.assertTrue(str(ctx.exception).startswith("payload is not valid utf-8"))

    def test_odd_length_utf16_body_raises_decode_error(self) -> None:
        with self.assertRaises(DecodeError):
            decode_payload(b"\xff\xfeh")

    def test_lone_utf16_surrogate_raises_decode_error(self) -> None:
        with self.assertRaises(DecodeError):
            decode_payload(b"\xff\xfe\x00\xd8")

    def test_out_of_range_utf32_raises_decode_error(self) -> None:
        with self.assertRaises(DecodeError):
            decode_payload(b"\xff\xfe\x00\x00\x00\x00\x11\x00")

    def test_errors_share_base_class(self) -> None:
        self.assertTrue(issubclass(UnknownEncodingError, BomError))
        self.assertTrue(issubclass(DecodeError, BomError))
        self.assertTrue(issubclass(BomError, ValueError))

    def test_decoded_payload_is_frozen(self) -> None:
        result = decode_payload(b"\xef\xbb\xbfx")
        with self.assertRaises(dataclasses.FrozenInstanceError):
            result.text = "y"  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
