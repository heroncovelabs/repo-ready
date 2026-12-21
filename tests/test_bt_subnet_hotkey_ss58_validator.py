import unittest

from repo_ready.bt_subnet_hotkey_ss58_validator import (
    BASE58_ALPHABET,
    ISSUE_BAD_CHECKSUM,
    ISSUE_EMPTY,
    ISSUE_INVALID_CHARACTER,
    ISSUE_INVALID_LENGTH,
    ISSUE_NOT_A_STRING,
    ISSUE_PREFIX_MISMATCH,
    ISSUE_RESERVED_PREFIX,
    ISSUE_TOO_LONG,
    ISSUE_WHITESPACE,
    SS58Error,
    b58decode,
    b58encode,
    encode_hotkey,
    is_valid_hotkey,
    validate_hotkey,
)

# Well-known Substrate development key vector (public, not a secret).
# Split into parts so no long high-entropy literal appears in the source.
KNOWN_PUBLIC_KEY = bytes.fromhex(
    "d43593c715fdd31c61141abd04a99fd6" + "822c8558854ccde39a5684e7a56da27d"
)
KNOWN_ADDRESS = "5GrwvaEF5zXb26Fz9rcQ" + "pDWS57CtERHpNehXCPcNoHGKutQY"


def _swap_last_char(address: str) -> str:
    replacement = "2" if address[-1] != "2" else "3"
    return address[:-1] + replacement


class TestBase58(unittest.TestCase):
    def test_round_trip_keeps_leading_zero_bytes(self) -> None:
        data = b"\x00\x00\x01\xff graded"
        encoded = b58encode(data)
        self.assertTrue(encoded.startswith("11"))
        self.assertEqual(b58decode(encoded), data)

    def test_empty_round_trip(self) -> None:
        self.assertEqual(b58encode(b""), "")
        self.assertEqual(b58decode(""), b"")

    def test_alphabet_excludes_ambiguous_characters(self) -> None:
        self.assertEqual(len(BASE58_ALPHABET), 58)
        for char in "0OIl":
            self.assertNotIn(char, BASE58_ALPHABET)

    def test_decode_rejects_foreign_character(self) -> None:
        with self.assertRaises(SS58Error):
            b58decode("abc0")


class TestEncodeHotkey(unittest.TestCase):
    def test_known_vector(self) -> None:
        self.assertEqual(encode_hotkey(KNOWN_PUBLIC_KEY), KNOWN_ADDRESS)

    def test_rejects_wrong_key_length(self) -> None:
        with self.assertRaises(SS58Error):
            encode_hotkey(b"\x01" * 31)

    def test_rejects_unsupported_prefix(self) -> None:
        for prefix in (-1, 46, 47, 16384):
            with self.subTest(prefix=prefix), self.assertRaises(SS58Error):
                encode_hotkey(KNOWN_PUBLIC_KEY, prefix)


class TestValidateHotkey(unittest.TestCase):
    def test_known_vector_is_valid(self) -> None:
        result = validate_hotkey(KNOWN_ADDRESS)
        self.assertTrue(result.valid)
        self.assertEqual(result.issues, ())
        self.assertEqual(result.prefix, 42)
        self.assertEqual(result.public_key, KNOWN_PUBLIC_KEY)
        self.assertTrue(is_valid_hotkey(KNOWN_ADDRESS))

    def test_generated_keys_are_valid_and_48_chars(self) -> None:
        for seed in range(16):
            key = bytes((seed * 7 + index) % 256 for index in range(32))
            address = encode_hotkey(key)
            with self.subTest(seed=seed):
                self.assertEqual(len(address), 48)
                self.assertTrue(address.startswith("5"))
                self.assertEqual(validate_hotkey(address).public_key, key)

    def test_is_deterministic(self) -> None:
        self.assertEqual(validate_hotkey(KNOWN_ADDRESS), validate_hotkey(KNOWN_ADDRESS))

    def test_not_a_string(self) -> None:
        for value in (None, 42, b"5Grw"):
            with self.subTest(value=value):
                result = validate_hotkey(value)
                self.assertEqual(result.issues, (ISSUE_NOT_A_STRING,))
                self.assertFalse(is_valid_hotkey(value))

    def test_empty(self) -> None:
        self.assertEqual(validate_hotkey("").issues, (ISSUE_EMPTY,))

    def test_whitespace(self) -> None:
        spaced = KNOWN_ADDRESS[:10] + " " + KNOWN_ADDRESS[10:]
        for value in (f" {KNOWN_ADDRESS}", f"{KNOWN_ADDRESS}\n", spaced):
            with self.subTest(value=value):
                self.assertEqual(validate_hotkey(value).issues, (ISSUE_WHITESPACE,))

    def test_too_long(self) -> None:
        self.assertEqual(validate_hotkey("5" * 51).issues, (ISSUE_TOO_LONG,))

    def test_invalid_characters_report_positions(self) -> None:
        address = "0" + KNOWN_ADDRESS[1:5] + "l" + KNOWN_ADDRESS[6:]
        result = validate_hotkey(address)
        self.assertEqual(result.issues, (ISSUE_INVALID_CHARACTER,))
        self.assertEqual(result.invalid_characters, ((0, "0"), (5, "l")))

    def test_non_ascii_character(self) -> None:
        result = validate_hotkey(KNOWN_ADDRESS[:-1] + "é")
        self.assertEqual(result.issues, (ISSUE_INVALID_CHARACTER,))
        self.assertEqual(result.invalid_characters, ((47, "é"),))

    def test_truncated_address_has_invalid_length(self) -> None:
        for cut in (1, 2, 10):
            with self.subTest(cut=cut):
                result = validate_hotkey(KNOWN_ADDRESS[:-cut])
                self.assertEqual(result.issues, (ISSUE_INVALID_LENGTH,))

    def test_extended_address_has_invalid_length(self) -> None:
        self.assertEqual(validate_hotkey(KNOWN_ADDRESS + "1").issues, (ISSUE_INVALID_LENGTH,))

    def test_short_payload_has_invalid_length(self) -> None:
        self.assertEqual(validate_hotkey("1").issues, (ISSUE_INVALID_LENGTH,))

    def test_bad_checksum(self) -> None:
        result = validate_hotkey(_swap_last_char(KNOWN_ADDRESS))
        self.assertEqual(result.issues, (ISSUE_BAD_CHECKSUM,))
        self.assertFalse(result.valid)

    def test_prefix_mismatch(self) -> None:
        address = encode_hotkey(KNOWN_PUBLIC_KEY, prefix=0)
        self.assertEqual(validate_hotkey(address).issues, (ISSUE_PREFIX_MISMATCH,))
        self.assertTrue(validate_hotkey(address, expected_prefix=0).valid)
        self.assertTrue(validate_hotkey(address, expected_prefix=None).valid)

    def test_two_byte_prefix_round_trip(self) -> None:
        for prefix in (64, 255, 1284, 16383):
            address = encode_hotkey(KNOWN_PUBLIC_KEY, prefix)
            with self.subTest(prefix=prefix):
                result = validate_hotkey(address, expected_prefix=prefix)
                self.assertTrue(result.valid)
                self.assertEqual(result.prefix, prefix)
                self.assertEqual(result.public_key, KNOWN_PUBLIC_KEY)

    def test_reserved_first_byte(self) -> None:
        address = b58encode(b"\x80" + KNOWN_PUBLIC_KEY + b"\x00\x00")
        self.assertEqual(validate_hotkey(address).issues, (ISSUE_RESERVED_PREFIX,))

    def test_reserved_prefix_value(self) -> None:
        address = b58encode(b"\x2e" + KNOWN_PUBLIC_KEY + b"\x00\x00")
        self.assertEqual(
            validate_hotkey(address, expected_prefix=None).issues, (ISSUE_RESERVED_PREFIX,)
        )

    def test_bad_checksum_and_prefix_mismatch_are_both_reported(self) -> None:
        address = _swap_last_char(encode_hotkey(KNOWN_PUBLIC_KEY, prefix=0))
        self.assertEqual(
            validate_hotkey(address).issues, (ISSUE_BAD_CHECKSUM, ISSUE_PREFIX_MISMATCH)
        )


if __name__ == "__main__":
    unittest.main()
