import base64
import unittest

from repo_ready.base32_crockford_codec_n23p1 import (
    ALPHABET,
    CHECK_ALPHABET,
    CrockfordDecodeError,
    check_symbol,
    decode_bytes,
    decode_int,
    encode_bytes,
    encode_int,
)

_RFC4648_TO_CROCKFORD = str.maketrans("ABCDEFGHIJKLMNOPQRSTUVWXYZ234567", ALPHABET)


def _reference_encode(data: bytes) -> str:
    """Encode via the stdlib RFC 4648 codec, translated to Crockford symbols."""
    return base64.b32encode(data).decode("ascii").rstrip("=").translate(_RFC4648_TO_CROCKFORD)


class TestAlphabet(unittest.TestCase):
    def test_alphabet_excludes_ambiguous_letters(self) -> None:
        self.assertEqual(len(ALPHABET), 32)
        for letter in "ILOU":
            self.assertNotIn(letter, ALPHABET)

    def test_check_alphabet_extends_alphabet(self) -> None:
        self.assertEqual(CHECK_ALPHABET, ALPHABET + "*~$=U")


class TestEncodeInt(unittest.TestCase):
    def test_known_values(self) -> None:
        cases = {0: "0", 1: "1", 31: "Z", 32: "10", 1234: "16J", 2**40 - 1: "ZZZZZZZZ"}
        for value, expected in cases.items():
            with self.subTest(value=value):
                self.assertEqual(encode_int(value), expected)

    def test_with_checksum(self) -> None:
        self.assertEqual(encode_int(1234, checksum=True), "16JD")
        self.assertEqual(encode_int(0, checksum=True), "00")
        self.assertEqual(encode_int(36, checksum=True), "14U")
        self.assertEqual(encode_int(32, checksum=True), "10*")

    def test_rejects_negative(self) -> None:
        with self.assertRaises(ValueError):
            encode_int(-1)

    def test_rejects_non_int(self) -> None:
        for bad in (1.0, "1", None, True):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    encode_int(bad)  # type: ignore[arg-type]


class TestCheckSymbol(unittest.TestCase):
    def test_every_residue(self) -> None:
        for value in range(37):
            with self.subTest(value=value):
                self.assertEqual(check_symbol(value), CHECK_ALPHABET[value])
        self.assertEqual(check_symbol(37), "0")
        self.assertEqual(check_symbol(37 * 5 + 36), "U")

    def test_rejects_invalid_values(self) -> None:
        with self.assertRaises(ValueError):
            check_symbol(-5)
        with self.assertRaises(TypeError):
            check_symbol("5")  # type: ignore[arg-type]


class TestDecodeInt(unittest.TestCase):
    def test_known_values(self) -> None:
        self.assertEqual(decode_int("0"), 0)
        self.assertEqual(decode_int("16J"), 1234)
        self.assertEqual(decode_int("ZZZZZZZZ"), 2**40 - 1)
        self.assertEqual(decode_int("00010"), 32)

    def test_case_insensitive(self) -> None:
        self.assertEqual(decode_int("16j"), 1234)
        self.assertEqual(decode_int("abcdefghjkmnpqrstvwxyz"), decode_int("ABCDEFGHJKMNPQRSTVWXYZ"))

    def test_ambiguous_letters_are_aliased(self) -> None:
        self.assertEqual(decode_int("I"), 1)
        self.assertEqual(decode_int("i"), 1)
        self.assertEqual(decode_int("L"), 1)
        self.assertEqual(decode_int("l"), 1)
        self.assertEqual(decode_int("O"), 0)
        self.assertEqual(decode_int("o"), 0)
        self.assertEqual(decode_int("1O"), 32)

    def test_hyphens_are_ignored(self) -> None:
        self.assertEqual(decode_int("1-6-J"), 1234)
        self.assertEqual(decode_int("-16J-"), 1234)

    def test_round_trip(self) -> None:
        for value in (*range(0, 2000, 7), 2**64, 2**100 + 12345):
            with self.subTest(value=value):
                self.assertEqual(decode_int(encode_int(value)), value)
                self.assertEqual(decode_int(encode_int(value, checksum=True), checksum=True), value)

    def test_checksum_valid(self) -> None:
        self.assertEqual(decode_int("16JD", checksum=True), 1234)
        self.assertEqual(decode_int("16jd", checksum=True), 1234)
        self.assertEqual(decode_int("14u", checksum=True), 36)
        self.assertEqual(decode_int("10*", checksum=True), 32)
        self.assertEqual(decode_int("16J-D", checksum=True), 1234)

    def test_checksum_mismatch(self) -> None:
        with self.assertRaisesRegex(CrockfordDecodeError, "check symbol mismatch"):
            decode_int("16JE", checksum=True)

    def test_checksum_detects_single_symbol_change(self) -> None:
        with self.assertRaises(CrockfordDecodeError):
            decode_int("17JD", checksum=True)

    def test_check_only_symbols_rejected_in_body(self) -> None:
        for bad in ("1*", "U", "1~2", "$", "="):
            with self.subTest(bad=bad):
                with self.assertRaises(CrockfordDecodeError):
                    decode_int(bad)

    def test_invalid_characters_rejected(self) -> None:
        for bad in ("16J!", "1 6", "16J\n", "+1", "_", "é", "ı", "１"):
            with self.subTest(bad=bad):
                with self.assertRaisesRegex(CrockfordDecodeError, "invalid character"):
                    decode_int(bad)

    def test_error_reports_original_position(self) -> None:
        with self.assertRaisesRegex(CrockfordDecodeError, r"'!' at position 4"):
            decode_int("1-6J!")

    def test_invalid_check_symbol_rejected(self) -> None:
        with self.assertRaisesRegex(CrockfordDecodeError, "invalid check symbol"):
            decode_int("16J!", checksum=True)

    def test_empty_input_rejected(self) -> None:
        for text in ("", "-", "---"):
            with self.subTest(text=text):
                with self.assertRaises(CrockfordDecodeError):
                    decode_int(text)
        with self.assertRaisesRegex(CrockfordDecodeError, "missing check symbol"):
            decode_int("", checksum=True)
        with self.assertRaisesRegex(CrockfordDecodeError, "no symbols"):
            decode_int("0", checksum=True)

    def test_rejects_non_str(self) -> None:
        with self.assertRaises(TypeError):
            decode_int(b"16J")  # type: ignore[arg-type]

    def test_decode_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(CrockfordDecodeError, ValueError))


class TestEncodeBytes(unittest.TestCase):
    def test_known_values(self) -> None:
        self.assertEqual(encode_bytes(b""), "")
        self.assertEqual(encode_bytes(b"\x00"), "00")
        self.assertEqual(encode_bytes(b"f"), "CR")
        self.assertEqual(encode_bytes(b"\xff"), "ZW")
        self.assertEqual(encode_bytes(b"foobar"), "CSQPYRK1E8")

    def test_matches_stdlib_reference(self) -> None:
        samples = [bytes(range(n)) for n in range(0, 21)] + [b"\xff" * 7, b"Hello, World!"]
        for data in samples:
            with self.subTest(data=data):
                self.assertEqual(encode_bytes(data), _reference_encode(data))

    def test_accepts_bytes_like(self) -> None:
        self.assertEqual(encode_bytes(bytearray(b"f")), "CR")
        self.assertEqual(encode_bytes(memoryview(b"f")), "CR")

    def test_with_checksum(self) -> None:
        self.assertEqual(encode_bytes(b"", checksum=True), "0")
        self.assertEqual(encode_bytes(b"f", checksum=True), "CR" + CHECK_ALPHABET[0x66 % 37])

    def test_output_is_deterministic(self) -> None:
        data = bytes(range(256))
        self.assertEqual(encode_bytes(data), encode_bytes(data))

    def test_rejects_non_bytes(self) -> None:
        for bad in ("foo", 1, None, [1, 2]):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    encode_bytes(bad)  # type: ignore[arg-type]


class TestDecodeBytes(unittest.TestCase):
    def test_known_values(self) -> None:
        self.assertEqual(decode_bytes(""), b"")
        self.assertEqual(decode_bytes("CR"), b"f")
        self.assertEqual(decode_bytes("csqpyrk1e8"), b"foobar")
        self.assertEqual(decode_bytes("CSQP-YRK1-E8"), b"foobar")

    def test_preserves_leading_zero_bytes(self) -> None:
        self.assertEqual(decode_bytes(encode_bytes(b"\x00\x00\x01")), b"\x00\x00\x01")

    def test_aliases(self) -> None:
        self.assertEqual(decode_bytes("CSQPYRKIE8"), b"foobar")
        self.assertEqual(decode_bytes("CSQPYRKLE8"), b"foobar")
        self.assertEqual(decode_bytes("OO"), b"\x00")

    def test_round_trip(self) -> None:
        for length in range(0, 33):
            data = bytes((i * 37 + length) % 256 for i in range(length))
            with self.subTest(length=length):
                self.assertEqual(decode_bytes(encode_bytes(data)), data)
                self.assertEqual(
                    decode_bytes(encode_bytes(data, checksum=True), checksum=True), data
                )

    def test_checksum(self) -> None:
        encoded = encode_bytes(b"foobar", checksum=True)
        self.assertEqual(decode_bytes(encoded.lower(), checksum=True), b"foobar")
        self.assertEqual(decode_bytes("0", checksum=True), b"")
        wrong = encoded[:-1] + ("0" if encoded[-1] != "0" else "1")
        with self.assertRaisesRegex(CrockfordDecodeError, "check symbol mismatch"):
            decode_bytes(wrong, checksum=True)

    def test_invalid_lengths_rejected(self) -> None:
        for length in (1, 3, 6, 9):
            with self.subTest(length=length):
                with self.assertRaisesRegex(CrockfordDecodeError, "invalid length"):
                    decode_bytes("0" * length)

    def test_non_zero_padding_bits_rejected(self) -> None:
        with self.assertRaisesRegex(CrockfordDecodeError, "padding bits"):
            decode_bytes("CS")

    def test_invalid_characters_rejected(self) -> None:
        for bad in ("C!", "CU", "C*", "C R"):
            with self.subTest(bad=bad):
                with self.assertRaisesRegex(CrockfordDecodeError, "invalid character"):
                    decode_bytes(bad)

    def test_missing_check_symbol(self) -> None:
        with self.assertRaisesRegex(CrockfordDecodeError, "missing check symbol"):
            decode_bytes("", checksum=True)

    def test_rejects_non_str(self) -> None:
        with self.assertRaises(TypeError):
            decode_bytes(b"CR")  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
