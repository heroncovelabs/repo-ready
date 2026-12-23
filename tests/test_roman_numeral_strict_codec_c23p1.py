import unittest

from repo_ready.roman_numeral_strict_codec_c23p1 import (
    MAX_VALUE,
    MIN_VALUE,
    RomanNumeralError,
    from_roman,
    is_canonical_roman,
    to_roman,
)


class TestToRoman(unittest.TestCase):
    def test_known_values(self) -> None:
        cases = {
            1: "I",
            2: "II",
            3: "III",
            4: "IV",
            5: "V",
            6: "VI",
            9: "IX",
            10: "X",
            14: "XIV",
            40: "XL",
            44: "XLIV",
            49: "XLIX",
            90: "XC",
            400: "CD",
            499: "CDXCIX",
            500: "D",
            900: "CM",
            994: "CMXCIV",
            1000: "M",
            1666: "MDCLXVI",
            1987: "MCMLXXXVII",
            2024: "MMXXIV",
            3888: "MMMDCCCLXXXVIII",
            3999: "MMMCMXCIX",
        }
        for value, numeral in cases.items():
            with self.subTest(value=value):
                self.assertEqual(to_roman(value), numeral)

    def test_bounds(self) -> None:
        self.assertEqual(MIN_VALUE, 1)
        self.assertEqual(MAX_VALUE, 3999)
        self.assertEqual(to_roman(MIN_VALUE), "I")
        self.assertEqual(to_roman(MAX_VALUE), "MMMCMXCIX")

    def test_is_deterministic(self) -> None:
        first = [to_roman(n) for n in range(MIN_VALUE, MAX_VALUE + 1)]
        second = [to_roman(n) for n in range(MIN_VALUE, MAX_VALUE + 1)]
        self.assertEqual(first, second)

    def test_rejects_zero_and_negative(self) -> None:
        for value in (0, -1, -3999):
            with self.subTest(value=value):
                with self.assertRaises(RomanNumeralError):
                    to_roman(value)

    def test_rejects_above_maximum(self) -> None:
        for value in (4000, 4999, 10**9):
            with self.subTest(value=value):
                with self.assertRaises(RomanNumeralError):
                    to_roman(value)

    def test_rejects_non_integers(self) -> None:
        for value in (True, False, 1.0, 5.5, "V", None, [5]):
            with self.subTest(value=value):
                with self.assertRaises(RomanNumeralError):
                    to_roman(value)  # type: ignore[arg-type]

    def test_error_is_value_error(self) -> None:
        with self.assertRaises(ValueError):
            to_roman(0)


class TestFromRoman(unittest.TestCase):
    def test_known_values(self) -> None:
        cases = {
            "I": 1,
            "IV": 4,
            "IX": 9,
            "XIV": 14,
            "XL": 40,
            "XCIX": 99,
            "CDXLIV": 444,
            "CM": 900,
            "MCMXCIV": 1994,
            "MMXXIV": 2024,
            "MMMCMXCIX": 3999,
        }
        for numeral, value in cases.items():
            with self.subTest(numeral=numeral):
                self.assertEqual(from_roman(numeral), value)

    def test_round_trip_over_full_range(self) -> None:
        for value in range(MIN_VALUE, MAX_VALUE + 1):
            with self.subTest(value=value):
                self.assertEqual(from_roman(to_roman(value)), value)

    def test_all_canonical_numerals_are_unique(self) -> None:
        numerals = {to_roman(n) for n in range(MIN_VALUE, MAX_VALUE + 1)}
        self.assertEqual(len(numerals), MAX_VALUE - MIN_VALUE + 1)

    def test_rejects_empty_string(self) -> None:
        with self.assertRaises(RomanNumeralError):
            from_roman("")

    def test_rejects_non_string(self) -> None:
        for value in (None, 5, b"V", ["V"]):
            with self.subTest(value=value):
                with self.assertRaises(RomanNumeralError):
                    from_roman(value)  # type: ignore[arg-type]

    def test_rejects_lowercase(self) -> None:
        for numeral in ("iv", "Mcm", "x"):
            with self.subTest(numeral=numeral):
                with self.assertRaises(RomanNumeralError):
                    from_roman(numeral)

    def test_rejects_whitespace_and_padding(self) -> None:
        for numeral in (" V", "V ", "X\n", "\tX", "X I"):
            with self.subTest(numeral=numeral):
                with self.assertRaises(RomanNumeralError):
                    from_roman(numeral)

    def test_rejects_foreign_characters(self) -> None:
        for numeral in ("A", "XA", "1", "V1", "X-I", "\u2160"):
            with self.subTest(numeral=numeral):
                with self.assertRaises(RomanNumeralError):
                    from_roman(numeral)

    def test_rejects_too_many_repeats(self) -> None:
        for numeral in ("IIII", "XXXX", "CCCC", "MMMM", "VV", "LL", "DD"):
            with self.subTest(numeral=numeral):
                with self.assertRaises(RomanNumeralError):
                    from_roman(numeral)

    def test_rejects_repeated_fives(self) -> None:
        for numeral in ("VV", "LL", "DD", "VIV"):
            with self.subTest(numeral=numeral):
                with self.assertRaises(RomanNumeralError):
                    from_roman(numeral)

    def test_rejects_malformed_subtractive_pairs(self) -> None:
        for numeral in (
            "IC",   # 99 must be XCIX
            "IM",
            "IL",
            "XD",   # 490 must be CDXC
            "VX",
            "VL",
            "VD",
            "VM",
            "LC",
            "LD",
            "LM",
            "DM",
            "IIX",  # subtractive with a repeated prefix
            "VIX",
            "XXC",  # subtracted value repeated before a larger one
            "IIV",
            "XXL",
        ):
            with self.subTest(numeral=numeral):
                with self.assertRaises(RomanNumeralError):
                    from_roman(numeral)

    def test_rejects_non_canonical_orderings(self) -> None:
        for numeral in ("IIVX", "VIIV", "XIIX", "CMM", "MCDC", "DCD", "LXL"):
            with self.subTest(numeral=numeral):
                with self.assertRaises(RomanNumeralError):
                    from_roman(numeral)

    def test_rejects_more_than_three_thousands(self) -> None:
        with self.assertRaises(RomanNumeralError):
            from_roman("MMMM")
        with self.assertRaises(RomanNumeralError):
            from_roman("MMMMCMXCIX")

    def test_error_is_value_error(self) -> None:
        with self.assertRaises(ValueError):
            from_roman("IIII")


class TestIsCanonicalRoman(unittest.TestCase):
    def test_accepts_canonical(self) -> None:
        for numeral in ("I", "XIV", "MCMXCIV", "MMMCMXCIX"):
            with self.subTest(numeral=numeral):
                self.assertTrue(is_canonical_roman(numeral))

    def test_rejects_non_canonical(self) -> None:
        for numeral in ("", "IIII", "VV", "IC", "iv", " X", "MMMM", None, 4):
            with self.subTest(numeral=numeral):
                self.assertFalse(is_canonical_roman(numeral))

    def test_agrees_with_decoder_on_sample(self) -> None:
        candidates = ["IV", "IIII", "IC", "XC", "XXC", "MMMM", "MMMCMXCIX", "CMXC"]
        for numeral in candidates:
            with self.subTest(numeral=numeral):
                try:
                    from_roman(numeral)
                    expected = True
                except RomanNumeralError:
                    expected = False
                self.assertEqual(is_canonical_roman(numeral), expected)


if __name__ == "__main__":
    unittest.main()
