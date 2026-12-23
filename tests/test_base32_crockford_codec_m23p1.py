import unittest

from repo_ready.base32_crockford_codec_m23p1 import (
    ALPHABET,
    CHECK_ALPHABET,
    decode,
    encode,
)


class TestEncode(unittest.TestCase):
    def test_known_values(self) -> None:
        expected = {
            0: "0",
            1: "1",
            10: "A",
            31: "Z",
            32: "10",
            1234: "16J",
            32**2 - 1: "ZZ",
            32**2: "100",
        }
        for value, text in expected.items():
            with self.subTest(value=value):
                self.assertEqual(encode(value), text)

    def test_check_symbol(self) -> None:
        expected = {0: "00", 1234: "16JD", 32: "10*", 33: "11~", 34: "12$", 35: "13=", 36: "14U", 37: "150"}
        for value, text in expected.items():
            with self.subTest(value=value):
                self.assertEqual(encode(value, check=True), text)

    def test_alphabets(self) -> None:
        self.assertEqual(len(ALPHABET), 32)
        self.assertEqual(len(set(CHECK_ALPHABET)), 37)
        self.assertFalse(set("ILOU") & set(ALPHABET))

    def test_rejects_invalid_values(self) -> None:
        for value in (-1, True, False, 1.0, "1", None):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    encode(value)


class TestDecode(unittest.TestCase):
    def test_round_trip(self) -> None:
        for value in (*range(2000), 2**64 - 1, 2**128, 10**60):
            for check in (False, True):
                with self.subTest(value=value, check=check):
                    text = encode(value, check=check)
                    self.assertEqual(decode(text, check=check), value)
                    self.assertEqual(decode(text.lower(), check=check), value)

    def test_every_data_symbol(self) -> None:
        for value, symbol in enumerate(ALPHABET):
            with self.subTest(symbol=symbol):
                self.assertEqual(decode(symbol), value)
                self.assertEqual(decode(symbol.lower()), value)

    def test_aliases(self) -> None:
        for symbol in "IiLl":
            with self.subTest(symbol=symbol):
                self.assertEqual(decode(symbol), 1)
        for symbol in "Oo":
            with self.subTest(symbol=symbol):
                self.assertEqual(decode(symbol), 0)

    def test_aliases_in_check_position(self) -> None:
        self.assertEqual(decode("Il", check=True), 1)
        self.assertEqual(decode("14u", check=True), 36)

    def test_hyphens_are_ignored(self) -> None:
        self.assertEqual(decode("-1-6--J-"), 1234)
        self.assertEqual(decode("16-J-D-", check=True), 1234)

    def test_leading_zeros(self) -> None:
        self.assertEqual(decode("00016J"), 1234)

    def test_rejects_empty_input(self) -> None:
        for text, check in (("", False), ("---", False), ("", True), ("-", True), ("0", True)):
            with self.subTest(text=text, check=check):
                with self.assertRaisesRegex(ValueError, "no data symbols"):
                    decode(text, check=check)

    def test_rejects_invalid_characters(self) -> None:
        # The last four are non-ASCII: long s, dotless i, Kelvin sign, fullwidth 1.
        for char in ("U", "u", "*", "~", "$", "=", " ", "\n", "\x00", "_", "!", "\u017f", "\u0131", "\u212a", "\uff11"):
            for check in (False, True):
                with self.subTest(char=char, check=check):
                    text = f"1{char}0"
                    with self.assertRaisesRegex(ValueError, "invalid character .* position 1"):
                        decode(text, check=check)

    def test_rejects_invalid_check_character(self) -> None:
        for char in ("!", " ", "\u017f"):
            with self.subTest(char=char):
                with self.assertRaisesRegex(ValueError, "invalid character .* position 3"):
                    decode(f"16J{char}", check=True)

    def test_error_position_counts_hyphens(self) -> None:
        with self.assertRaisesRegex(ValueError, "position 4"):
            decode("1-6-!")

    def test_rejects_wrong_check_symbol(self) -> None:
        for symbol in CHECK_ALPHABET:
            if symbol == "D":
                continue
            with self.subTest(symbol=symbol):
                with self.assertRaisesRegex(ValueError, "check symbol"):
                    decode(f"16J{symbol}", check=True)

    def test_check_detects_transposition(self) -> None:
        with self.assertRaisesRegex(ValueError, "check symbol"):
            decode("61JD", check=True)

    def test_rejects_non_strings(self) -> None:
        for text in (None, 1, b"16J"):
            with self.subTest(text=text):
                with self.assertRaises(ValueError):
                    decode(text)


if __name__ == "__main__":
    unittest.main()
