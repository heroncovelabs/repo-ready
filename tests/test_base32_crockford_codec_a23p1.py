import unittest

from repo_ready.base32_crockford_codec_a23p1 import (
    ALPHABET,
    CHECK_ALPHABET,
    decode,
    encode,
)

KNOWN = [
    (0, "0"),
    (1, "1"),
    (10, "A"),
    (18, "J"),
    (31, "Z"),
    (32, "10"),
    (1023, "ZZ"),
    (1024, "100"),
    (1234, "16J"),
]


class TestAlphabet(unittest.TestCase):
    def test_alphabets(self) -> None:
        self.assertEqual(len(ALPHABET), 32)
        self.assertEqual(len(set(ALPHABET)), 32)
        for excluded in "ILOU":
            self.assertNotIn(excluded, ALPHABET)
        self.assertEqual(CHECK_ALPHABET, ALPHABET + "*~$=U")


class TestEncode(unittest.TestCase):
    def test_known_values(self) -> None:
        for value, text in KNOWN:
            with self.subTest(value=value):
                self.assertEqual(encode(value), text)

    def test_check_symbols(self) -> None:
        cases = [
            (0, "00"),
            (31, "ZZ"),
            (32, "10*"),
            (33, "11~"),
            (34, "12$"),
            (35, "13="),
            (36, "14U"),
            (37, "150"),
            (1234, "16JD"),
        ]
        for value, text in cases:
            with self.subTest(value=value):
                self.assertEqual(encode(value, checksum=True), text)

    def test_negative_rejected(self) -> None:
        with self.assertRaises(ValueError):
            encode(-1)

    def test_non_int_rejected(self) -> None:
        for bad in (True, 1.0, "1", None):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    encode(bad)  # type: ignore[arg-type]


class TestDecode(unittest.TestCase):
    def test_known_values(self) -> None:
        for value, text in KNOWN:
            with self.subTest(text=text):
                self.assertEqual(decode(text), value)

    def test_case_insensitive(self) -> None:
        self.assertEqual(decode("16j"), 1234)
        self.assertEqual(decode("zZ"), 1023)

    def test_aliases(self) -> None:
        for char in "IiLl":
            with self.subTest(char=char):
                self.assertEqual(decode(char), 1)
        for char in "Oo":
            with self.subTest(char=char):
                self.assertEqual(decode(char), 0)

    def test_hyphens_and_leading_zeros(self) -> None:
        self.assertEqual(decode("-1-6-J-"), 1234)
        self.assertEqual(decode("00016J"), 1234)
        self.assertEqual(decode("16J-D-", checksum=True), 1234)

    def test_checksum_case_and_aliases(self) -> None:
        self.assertEqual(decode("16jd", checksum=True), 1234)
        self.assertEqual(decode("14u", checksum=True), 36)
        self.assertEqual(decode("oO", checksum=True), 0)
        self.assertEqual(decode("Il", checksum=True), 1)

    def test_round_trip(self) -> None:
        for value in [*range(2000), 2**64 - 1, 2**128 + 12345]:
            self.assertEqual(decode(encode(value)), value)
            self.assertEqual(
                decode(encode(value, checksum=True).lower(), checksum=True),
                value,
            )

    def test_no_data_symbols(self) -> None:
        for text, checksum in (
            ("", False),
            ("---", False),
            ("", True),
            ("-", True),
            ("0", True),
        ):
            with self.subTest(text=text, checksum=checksum):
                with self.assertRaisesRegex(ValueError, "no data symbols"):
                    decode(text, checksum=checksum)

    def test_invalid_characters(self) -> None:
        # The last three are non-ASCII characters whose case mapping is ASCII.
        for char in ["U", "u", "*", "~", "$", "=", " ", "\n", "_", "!",
                     "é", "\u0131", "\u017f", "\u212a"]:
            with self.subTest(char=char):
                with self.assertRaisesRegex(ValueError, "invalid character"):
                    decode("1" + char)

    def test_error_reports_original_index(self) -> None:
        with self.assertRaisesRegex(ValueError, "at index 3"):
            decode("1-2!")

    def test_check_only_symbol_in_data_position(self) -> None:
        with self.assertRaisesRegex(ValueError, "invalid character"):
            decode("*10", checksum=True)

    def test_invalid_check_symbol(self) -> None:
        with self.assertRaisesRegex(ValueError, "invalid check symbol"):
            decode("16J!", checksum=True)

    def test_check_mismatch(self) -> None:
        with self.assertRaisesRegex(ValueError, "mismatch"):
            decode("16JE", checksum=True)

    def test_non_str_rejected(self) -> None:
        for bad in (b"16J", 16, None):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    decode(bad)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
