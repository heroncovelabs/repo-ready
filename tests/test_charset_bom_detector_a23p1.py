import unittest

from repo_ready.charset_bom_detector_a23p1 import (
    BomDecodeError,
    BomMatch,
    DecodedPayload,
    decode_bom_payload,
    detect_bom,
)


class TestDetectBom(unittest.TestCase):
    def test_utf8_bom(self) -> None:
        self.assertEqual(
            detect_bom(b"\xef\xbb\xbfhello"), BomMatch(encoding="utf-8", length=3)
        )

    def test_utf16_le_bom(self) -> None:
        self.assertEqual(
            detect_bom(b"\xff\xfeh\x00"), BomMatch(encoding="utf-16-le", length=2)
        )

    def test_utf16_be_bom(self) -> None:
        self.assertEqual(
            detect_bom(b"\xfe\xff\x00h"), BomMatch(encoding="utf-16-be", length=2)
        )

    def test_utf32_le_bom(self) -> None:
        self.assertEqual(
            detect_bom(b"\xff\xfe\x00\x00h\x00\x00\x00"),
            BomMatch(encoding="utf-32-le", length=4),
        )

    def test_utf32_be_bom(self) -> None:
        self.assertEqual(
            detect_bom(b"\x00\x00\xfe\xff\x00\x00\x00h"),
            BomMatch(encoding="utf-32-be", length=4),
        )

    def test_bom_only_payload(self) -> None:
        self.assertEqual(
            detect_bom(b"\xef\xbb\xbf"), BomMatch(encoding="utf-8", length=3)
        )
        self.assertEqual(
            detect_bom(b"\xff\xfe"), BomMatch(encoding="utf-16-le", length=2)
        )

    def test_no_bom_plain_ascii(self) -> None:
        self.assertIsNone(detect_bom(b"plain text"))

    def test_empty_payload_has_no_bom(self) -> None:
        self.assertIsNone(detect_bom(b""))

    def test_single_byte_prefix_is_not_a_bom(self) -> None:
        self.assertIsNone(detect_bom(b"\xef"))
        self.assertIsNone(detect_bom(b"\xff"))
        self.assertIsNone(detect_bom(b"\x00"))

    def test_utf8_bom_prefix_truncated_is_not_a_bom(self) -> None:
        self.assertIsNone(detect_bom(b"\xef\xbb"))

    def test_utf32_be_prefix_truncated_is_not_utf32(self) -> None:
        # 00 00 without FE FF is not a UTF-32BE BOM.
        self.assertIsNone(detect_bom(b"\x00\x00\x00h"))

    def test_bytes_mid_payload_are_ignored(self) -> None:
        self.assertIsNone(detect_bom(b"abc\xef\xbb\xbf"))

    def test_bytearray_and_memoryview_accepted(self) -> None:
        self.assertEqual(
            detect_bom(bytearray(b"\xfe\xff\x00h")),
            BomMatch(encoding="utf-16-be", length=2),
        )
        self.assertEqual(
            detect_bom(memoryview(b"\xef\xbb\xbf")),
            BomMatch(encoding="utf-8", length=3),
        )

    def test_non_bytes_input_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            detect_bom("\ufeffhello")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            detect_bom(None)  # type: ignore[arg-type]

    def test_detection_is_deterministic(self) -> None:
        data = b"\xff\xfe\x00\x00rest"
        self.assertEqual(detect_bom(data), detect_bom(data))


class TestDecodeBomPayload(unittest.TestCase):
    def test_utf8_round_trip_strips_bom(self) -> None:
        result = decode_bom_payload("héllo".encode("utf-8-sig"))
        self.assertEqual(result, DecodedPayload(encoding="utf-8", text="héllo"))

    def test_utf8_multibyte_text(self) -> None:
        text = "日本語 ✓ 🚀"
        result = decode_bom_payload(b"\xef\xbb\xbf" + text.encode("utf-8"))
        assert result is not None
        self.assertEqual(result.text, text)
        self.assertEqual(result.encoding, "utf-8")

    def test_utf16_le_round_trip(self) -> None:
        text = "héllo wörld"
        result = decode_bom_payload(text.encode("utf-16"))
        self.assertEqual(result, DecodedPayload(encoding="utf-16-le", text=text))

    def test_utf16_be_round_trip(self) -> None:
        text = "süß 🚀"
        payload = b"\xfe\xff" + text.encode("utf-16-be")
        self.assertEqual(
            decode_bom_payload(payload),
            DecodedPayload(encoding="utf-16-be", text=text),
        )

    def test_utf16_surrogate_pairs_decode(self) -> None:
        text = "\U0001f680\U0001f600"
        payload = b"\xff\xfe" + text.encode("utf-16-le")
        result = decode_bom_payload(payload)
        assert result is not None
        self.assertEqual(result.text, text)

    def test_utf32_le_round_trip(self) -> None:
        text = "abc→"
        payload = b"\xff\xfe\x00\x00" + text.encode("utf-32-le")
        self.assertEqual(
            decode_bom_payload(payload),
            DecodedPayload(encoding="utf-32-le", text=text),
        )

    def test_utf32_be_round_trip(self) -> None:
        text = "abc→"
        payload = b"\x00\x00\xfe\xff" + text.encode("utf-32-be")
        self.assertEqual(
            decode_bom_payload(payload),
            DecodedPayload(encoding="utf-32-be", text=text),
        )

    def test_empty_body_after_bom(self) -> None:
        self.assertEqual(
            decode_bom_payload(b"\xef\xbb\xbf"),
            DecodedPayload(encoding="utf-8", text=""),
        )
        self.assertEqual(
            decode_bom_payload(b"\xff\xfe"),
            DecodedPayload(encoding="utf-16-le", text=""),
        )
        self.assertEqual(
            decode_bom_payload(b"\xff\xfe\x00\x00"),
            DecodedPayload(encoding="utf-32-le", text=""),
        )

    def test_no_bom_returns_none_without_guessing(self) -> None:
        self.assertIsNone(decode_bom_payload(b"plain ascii"))
        self.assertIsNone(decode_bom_payload("héllo".encode("utf-8")))
        self.assertIsNone(decode_bom_payload(b""))

    def test_utf16_le_bom_followed_by_nul_is_read_as_utf32_le(self) -> None:
        # Documented ambiguity: FF FE 00 00 is treated as UTF-32LE.
        payload = b"\xff\xfe\x00\x00A\x00"
        self.assertEqual(detect_bom(payload), BomMatch(encoding="utf-32-le", length=4))
        with self.assertRaises(BomDecodeError):
            decode_bom_payload(payload)

    def test_invalid_utf8_body_raises_bom_decode_error(self) -> None:
        with self.assertRaises(BomDecodeError) as ctx:
            decode_bom_payload(b"\xef\xbb\xbf\xff\xfe")
        self.assertIsInstance(ctx.exception.__cause__, UnicodeDecodeError)

    def test_bom_decode_error_is_value_error(self) -> None:
        with self.assertRaises(ValueError):
            decode_bom_payload(b"\xef\xbb\xbf\x80")

    def test_odd_length_utf16_body_raises(self) -> None:
        with self.assertRaises(BomDecodeError):
            decode_bom_payload(b"\xff\xfeh")

    def test_truncated_utf32_body_raises(self) -> None:
        with self.assertRaises(BomDecodeError):
            decode_bom_payload(b"\xff\xfe\x00\x00ab")

    def test_unpaired_utf16_surrogate_raises(self) -> None:
        # Lone high surrogate D800 in UTF-16LE.
        with self.assertRaises(BomDecodeError):
            decode_bom_payload(b"\xff\xfe\x00\xd8")

    def test_utf32_code_point_above_max_raises(self) -> None:
        with self.assertRaises(BomDecodeError):
            decode_bom_payload(b"\xff\xfe\x00\x00\x00\x00\x11\x00")

    def test_non_bytes_input_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            decode_bom_payload("\ufeffhello")  # type: ignore[arg-type]

    def test_bytearray_input_decodes(self) -> None:
        result = decode_bom_payload(bytearray(b"\xef\xbb\xbfok"))
        self.assertEqual(result, DecodedPayload(encoding="utf-8", text="ok"))

    def test_decoded_payload_is_immutable(self) -> None:
        result = decode_bom_payload(b"\xef\xbb\xbfx")
        assert result is not None
        with self.assertRaises(AttributeError):
            result.text = "y"  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
