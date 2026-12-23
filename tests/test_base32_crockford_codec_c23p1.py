import unittest

from repo_ready.base32_crockford_codec_c23p1 import (
    ALPHABET,
    CHECK_ALPHABET,
    check_symbol,
    decode,
    encode,
)

KNOWN_VALUES = (
    (0, "0", "0"),
    (1, "1", "1"),
    (10, "A", "A"),
    (31, "Z", "Z"),
    (32, "10", "*"),
    (33, "11", "~"),
    (34, "12", "$"),
    (35, "13", "="),
    (36, "14", "U"),
    (37, "15", "0"),
    (1234, "16J", "D"),
    (1023, "ZZ", "R"),
    (1024, "100", "S"),
)


class TestAlphabets(unittest.TestCase):
    def test_alphabets_match_specification(self) -> None:
        self.assertEqual(ALPHABET, "0123456789ABCDEFGHJKMNPQRSTVWXYZ")
        self.assertEqual(CHECK_ALPHABET, "0123456789ABCDEFGHJKMNPQRSTVWXYZ*~$=U")


class TestEncode(unittest.TestCase):
    def test_known_values(self) -> None:
        for number, encoded, check in KNOWN_VALUES:
            with self.subTest(number=number):
                self.assertEqual(encode(number), encoded)
                self.assertEqual(check_symbol(number), check)
                self.assertEqual(encode(number, check=True), encoded + check)

    def test_every_single_symbol(self) -> None:
        self.assertEqual("".join(encode(value) for value in range(32)), ALPHABET)

    def test_rejects_invalid_numbers(self) -> None:
        for number in (-1, True, False, 1.0, "1", None):
            for function in (encode, check_symbol):
                with self.subTest(number=number, function=function.__name__):
                    with self.assertRaises(ValueError):
                        function(number)


class TestDecode(unittest.TestCase):
    def test_known_values(self) -> None:
        for number, encoded, check in KNOWN_VALUES:
            with self.subTest(number=number):
                self.assertEqual(decode(encoded), number)
                self.assertEqual(decode(encoded + check, check=True), number)

    def test_round_trip(self) -> None:
        for number in (*range(2000), 2**64 - 1, 2**128, 10**60):
            self.assertEqual(decode(encode(number)), number)
            self.assertEqual(decode(encode(number, check=True), check=True), number)

    def test_case_insensitive(self) -> None:
        self.assertEqual(decode(ALPHABET.lower()), decode(ALPHABET))
        self.assertEqual(decode("16jd", check=True), 1234)
        self.assertEqual(decode("14u", check=True), 36)

    def test_aliases(self) -> None:
        for text in ("I", "i", "L", "l"):
            with self.subTest(text=text):
                self.assertEqual(decode(text), 1)
                self.assertEqual(decode("1" + text, check=True), 1)
        for text in ("O", "o"):
            with self.subTest(text=text):
                self.assertEqual(decode(text), 0)
                self.assertEqual(decode("0" + text, check=True), 0)

    def test_hyphens_are_ignored(self) -> None:
        self.assertEqual(decode("-1-6--J-"), 1234)
        self.assertEqual(decode("16J-D-", check=True), 1234)

    def test_leading_zeros(self) -> None:
        self.assertEqual(decode("0016J"), 1234)
        self.assertEqual(decode("0016JD", check=True), 1234)

    def test_rejects_invalid_characters(self) -> None:
        # Includes non-ASCII characters whose ``upper()`` is a valid symbol.
        for char in ("U", "u", "*", "~", "$", "=", " ", "\n", "\t", "_", "!",
                     "\x00", "é", "\u0131", "\u017f", "\uff11"):
            with self.subTest(char=char):
                with self.assertRaisesRegex(ValueError, "invalid character"):
                    decode("1" + char)

    def test_check_only_symbols_rejected_in_data_position(self) -> None:
        for char in "*~$=Uu":
            with self.subTest(char=char):
                with self.assertRaisesRegex(ValueError, "invalid character"):
                    decode(char + "10", check=True)

    def test_rejects_invalid_check_character(self) -> None:
        for char in (" ", "!", "\n", "\u0131"):
            with self.subTest(char=char):
                with self.assertRaisesRegex(ValueError, "invalid character"):
                    decode("16J" + char, check=True)

    def test_error_position_counts_hyphens(self) -> None:
        with self.assertRaisesRegex(ValueError, "at position 4"):
            decode("1-6-!")

    def test_rejects_wrong_check_symbol(self) -> None:
        for symbol in CHECK_ALPHABET:
            if symbol == "D":
                continue
            with self.subTest(symbol=symbol):
                with self.assertRaisesRegex(ValueError, "does not match"):
                    decode("16J" + symbol, check=True)

    def test_rejects_input_without_data(self) -> None:
        for text, check in (("", False), ("---", False), ("", True), ("0", True), ("-U-", True)):
            with self.subTest(text=text, check=check):
                with self.assertRaisesRegex(ValueError, "no data symbols"):
                    decode(text, check=check)

    def test_rejects_non_strings(self) -> None:
        for text in (None, 16, b"16J", ["1"]):
            with self.subTest(text=text):
                with self.assertRaisesRegex(ValueError, "must be a string"):
                    decode(text)


if __name__ == "__main__":
    unittest.main()
