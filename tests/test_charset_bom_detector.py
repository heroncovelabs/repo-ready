import unittest

from repo_ready.charset_bom_detector import (
    DEFAULT_ENCODING,
    BomDecodeError,
    DecodedPayload,
    decode_payload,
    detect_bom,
)

UTF8_BOM = b"\xef\xbb\xbf"
UTF16LE_BOM = b"\xff\xfe"
UTF16BE_BOM = b"\xfe\xff"
UTF32LE_BOM = b"\xff\xfe\x00\x00"
UTF32BE_BOM = b"\x00\x00\xfe\xff"


class TestDetectBom(unittest.TestCase):
    def test_utf8_bom(self) -> None:
        self.assertEqual(detect_bom(UTF8_BOM + b"abc"), ("utf-8", 3))

    def test_utf16le_bom(self) -> None:
        self.assertEqual(detect_bom(UTF16LE_BOM + b"a\x00"), ("utf-16-le", 2))

    def test_utf16be_bom(self) -> None:
        self.assertEqual(detect_bom(UTF16BE_BOM + b"\x00a"), ("utf-16-be", 2))

    def test_utf32le_bom(self) -> None:
        self.assertEqual(detect_bom(UTF32LE_BOM + b"a\x00\x00\x00"), ("utf-32-le", 4))

    def test_utf32be_bom(self) -> None:
        self.assertEqual(detect_bom(UTF32BE_BOM + b"\x00\x00\x00a"), ("utf-32-be", 4))

    def test_utf32le_takes_precedence_over_utf16le(self) -> None:
        # FF FE 00 00 is the UTF-32LE BOM, not UTF-16LE followed by U+0000.
        self.assertEqual(detect_bom(UTF32LE_BOM), ("utf-32-le", 4))

    def test_bom_only_payloads(self) -> None:
        self.assertEqual(detect_bom(UTF8_BOM), ("utf-8", 3))
        self.assertEqual(detect_bom(UTF16LE_BOM), ("utf-16-le", 2))
        self.assertEqual(detect_bom(UTF16BE_BOM), ("utf-16-be", 2))
        self.assertEqual(detect_bom(UTF32LE_BOM), ("utf-32-le", 4))
        self.assertEqual(detect_bom(UTF32BE_BOM), ("utf-32-be", 4))

    def test_no_bom_returns_none(self) -> None:
        self.assertIsNone(detect_bom(b"plain ascii"))

    def test_empty_input_returns_none(self) -> None:
        self.assertIsNone(detect_bom(b""))

    def test_single_byte_prefix_of_bom_returns_none(self) -> None:
        self.assertIsNone(detect_bom(b"\xff"))
        self.assertIsNone(detect_bom(b"\xfe"))
        self.assertIsNone(detect_bom(b"\xef\xbb"))
        self.assertIsNone(detect_bom(b"\x00\x00\xfe"))

    def test_utf16le_text_without_bom_is_not_guessed(self) -> None:
        # "ab" encoded as UTF-16LE with no BOM must not be recognised.
        self.assertIsNone(detect_bom(b"a\x00b\x00"))

    def test_bytearray_accepted(self) -> None:
        self.assertEqual(detect_bom(bytearray(UTF8_BOM)), ("utf-8", 3))

    def test_non_bytes_rejected(self) -> None:
        with self.assertRaises(TypeError):
            detect_bom("\ufeffabc")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            detect_bom(None)  # type: ignore[arg-type]

    def test_detection_is_deterministic(self) -> None:
        payload = UTF32BE_BOM + b"\x00\x00\x00x"
        self.assertEqual(detect_bom(payload), detect_bom(payload))


class TestDecodePayloadHappyPaths(unittest.TestCase):
    def test_utf8_bom_stripped(self) -> None:
        result = decode_payload(UTF8_BOM + "héllo".encode("utf-8"))
        self.assertEqual(result, DecodedPayload(text="héllo", encoding="utf-8", bom_length=3))

    def test_utf16le_bom_stripped(self) -> None:
        result = decode_payload(UTF16LE_BOM + "héllo €".encode("utf-16-le"))
        self.assertEqual(result.text, "héllo €")
        self.assertEqual(result.encoding, "utf-16-le")
        self.assertEqual(result.bom_length, 2)

    def test_utf16be_bom_stripped(self) -> None:
        result = decode_payload(UTF16BE_BOM + "héllo €".encode("utf-16-be"))
        self.assertEqual(result.text, "héllo €")
        self.assertEqual(result.encoding, "utf-16-be")
        self.assertEqual(result.bom_length, 2)

    def test_utf32le_bom_stripped(self) -> None:
        result = decode_payload(UTF32LE_BOM + "héllo 😀".encode("utf-32-le"))
        self.assertEqual(result.text, "héllo 😀")
        self.assertEqual(result.encoding, "utf-32-le")
        self.assertEqual(result.bom_length, 4)

    def test_utf32be_bom_stripped(self) -> None:
        result = decode_payload(UTF32BE_BOM + "héllo 😀".encode("utf-32-be"))
        self.assertEqual(result.text, "héllo 😀")
        self.assertEqual(result.encoding, "utf-32-be")
        self.assertEqual(result.bom_length, 4)

    def test_no_bom_decodes_as_default_utf8(self) -> None:
        result = decode_payload("plain ünïcode".encode("utf-8"))
        self.assertEqual(result, DecodedPayload(text="plain ünïcode", encoding="utf-8", bom_length=0))
        self.assertEqual(result.encoding, DEFAULT_ENCODING)

    def test_empty_payload(self) -> None:
        self.assertEqual(decode_payload(b""), DecodedPayload(text="", encoding="utf-8", bom_length=0))

    def test_bom_only_payloads_decode_to_empty_text(self) -> None:
        self.assertEqual(decode_payload(UTF8_BOM).text, "")
        self.assertEqual(decode_payload(UTF16LE_BOM).text, "")
        self.assertEqual(decode_payload(UTF16BE_BOM).text, "")
        self.assertEqual(decode_payload(UTF32LE_BOM).text, "")
        self.assertEqual(decode_payload(UTF32BE_BOM).text, "")

    def test_only_one_bom_is_stripped(self) -> None:
        result = decode_payload(UTF8_BOM + UTF8_BOM + b"x")
        self.assertEqual(result.text, "\ufeffx")
        self.assertEqual(result.bom_length, 3)

    def test_utf16_surrogate_pair_decodes(self) -> None:
        result = decode_payload(UTF16LE_BOM + "😀".encode("utf-16-le"))
        self.assertEqual(result.text, "😀")

    def test_bytearray_payload(self) -> None:
        result = decode_payload(bytearray(UTF8_BOM + b"ok"))
        self.assertEqual(result.text, "ok")

    def test_result_is_deterministic(self) -> None:
        data = UTF16BE_BOM + "same".encode("utf-16-be")
        self.assertEqual(decode_payload(data), decode_payload(data))

    def test_result_is_frozen(self) -> None:
        result = decode_payload(b"x")
        with self.assertRaises(AttributeError):
            result.text = "y"  # type: ignore[misc]


class TestDecodePayloadErrors(unittest.TestCase):
    def test_non_bytes_rejected(self) -> None:
        with self.assertRaises(TypeError):
            decode_payload("already text")  # type: ignore[arg-type]

    def test_invalid_utf8_without_bom(self) -> None:
        # A lone 0xff can never start a valid UTF-8 sequence and has no BOM.
        with self.assertRaises(BomDecodeError):
            decode_payload(b"\xff")

    def test_ff_fe_prefix_is_utf16le_bom_not_utf8(self) -> None:
        # FF FE is a UTF-16LE BOM, so the odd trailing byte is a UTF-16 error.
        with self.assertRaises(BomDecodeError):
            decode_payload(b"\xff\xfe\xfd")

    def test_invalid_utf8_after_bom_reports_offset(self) -> None:
        with self.assertRaises(BomDecodeError) as ctx:
            decode_payload(UTF8_BOM + b"a\xff")
        self.assertIn("utf-8", str(ctx.exception))
        self.assertIn("byte offset 4", str(ctx.exception))

    def test_truncated_utf8_sequence(self) -> None:
        with self.assertRaises(BomDecodeError):
            decode_payload(UTF8_BOM + b"\xe2\x82")  # truncated euro sign

    def test_utf16le_odd_byte_count(self) -> None:
        with self.assertRaises(BomDecodeError):
            decode_payload(UTF16LE_BOM + b"a")

    def test_utf16be_odd_byte_count(self) -> None:
        with self.assertRaises(BomDecodeError):
            decode_payload(UTF16BE_BOM + b"\x00a\x00")

    def test_utf16le_unpaired_high_surrogate(self) -> None:
        with self.assertRaises(BomDecodeError):
            decode_payload(UTF16LE_BOM + b"\x00\xd8")

    def test_utf16le_unpaired_low_surrogate(self) -> None:
        with self.assertRaises(BomDecodeError):
            decode_payload(UTF16LE_BOM + b"\x00\xdc")

    def test_utf16be_unpaired_high_surrogate(self) -> None:
        with self.assertRaises(BomDecodeError):
            decode_payload(UTF16BE_BOM + b"\xd8\x00")

    def test_utf32le_truncated_code_unit(self) -> None:
        with self.assertRaises(BomDecodeError):
            decode_payload(UTF32LE_BOM + b"a\x00\x00")

    def test_utf32be_truncated_code_unit(self) -> None:
        with self.assertRaises(BomDecodeError):
            decode_payload(UTF32BE_BOM + b"\x00\x00\x00")

    def test_utf32le_above_unicode_max(self) -> None:
        with self.assertRaises(BomDecodeError):
            decode_payload(UTF32LE_BOM + b"\x00\x00\x11\x00")

    def test_utf32be_surrogate_code_point(self) -> None:
        with self.assertRaises(BomDecodeError):
            decode_payload(UTF32BE_BOM + b"\x00\x00\xd8\x00")

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(BomDecodeError, ValueError))

    def test_error_chains_original_exception(self) -> None:
        with self.assertRaises(BomDecodeError) as ctx:
            decode_payload(UTF16LE_BOM + b"a")
        self.assertIsInstance(ctx.exception.__cause__, UnicodeDecodeError)


if __name__ == "__main__":
    unittest.main()
