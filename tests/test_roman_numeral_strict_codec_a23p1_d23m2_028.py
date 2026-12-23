import unittest

from repo_ready.roman_numeral_strict_codec_a23p1_d23m2_028 import (
    MAX_VALUE,
    MIN_VALUE,
    RomanNumeralError,
    int_to_roman,
    roman_to_int,
)


class TestIntToRoman(unittest.TestCase):
    def test_known_values(self) -> None:
        cases = {
            1: "I",
            4: "IV",
            9: "IX",
            14: "XIV",
            40: "XL",
            90: "XC",
            400: "CD",
            900: "CM",
            1994: "MCMXCIV",
            2024: "MMXXIV",
            3888: "MMMDCCCLXXXVIII",
            3999: "MMMCMXCIX",
        }
        for value, numeral in cases.items():
            with self.subTest(value=value):
                self.assertEqual(int_to_roman(value), numeral)

    def test_boundaries(self) -> None:
        self.assertEqual(MIN_VALUE, 1)
        self.assertEqual(MAX_VALUE, 3999)
        self.assertEqual(int_to_roman(MIN_VALUE), "I")
        self.assertEqual(int_to_roman(MAX_VALUE), "MMMCMXCIX")

    def test_out_of_range_rejected(self) -> None:
        for value in (0, -1, 4000, 10**6):
            with self.subTest(value=value):
                with self.assertRaises(RomanNumeralError):
                    int_to_roman(value)

    def test_wrong_type_rejected(self) -> None:
        for value in (True, False, 1.0, "1", None):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    int_to_roman(value)  # type: ignore[arg-type]


class TestRomanToInt(unittest.TestCase):
    def test_known_values(self) -> None:
        cases = {
            "I": 1,
            "IV": 4,
            "IX": 9,
            "XIV": 14,
            "XL": 40,
            "XC": 90,
            "CD": 400,
            "CM": 900,
            "MCMXCIV": 1994,
            "MMXXIV": 2024,
            "MMMDCCCLXXXVIII": 3888,
            "MMMCMXCIX": 3999,
        }
        for numeral, value in cases.items():
            with self.subTest(numeral=numeral):
                self.assertEqual(roman_to_int(numeral), value)

    def test_round_trip_full_range(self) -> None:
        for value in range(MIN_VALUE, MAX_VALUE + 1):
            with self.subTest(value=value):
                self.assertEqual(roman_to_int(int_to_roman(value)), value)

    def test_malformed_subtractive_sequences_rejected(self) -> None:
        for numeral in (
            "IIII",
            "VX",
            "IC",
            "IL",
            "IM",
            "XM",
            "VV",
            "LL",
            "XXXX",
            "IIV",
            "IXIV",
            "IVI",
            "VIX",
            "XCXC",
            "DM",
            "CDD",
            "MMMM",
            "CMCM",
            "IXI",
        ):
            with self.subTest(numeral=numeral):
                with self.assertRaises(RomanNumeralError):
                    roman_to_int(numeral)

    def test_non_canonical_and_invalid_characters_rejected(self) -> None:
        for numeral in ("iv", "Iv", " IV", "IV ", "I V", "IVX", "ABC", "1", "I-V"):
            with self.subTest(numeral=numeral):
                with self.assertRaises(RomanNumeralError):
                    roman_to_int(numeral)

    def test_empty_rejected(self) -> None:
        with self.assertRaises(RomanNumeralError):
            roman_to_int("")

    def test_wrong_type_rejected(self) -> None:
        for value in (None, 4, b"IV", ["I"]):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    roman_to_int(value)  # type: ignore[arg-type]

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(RomanNumeralError, ValueError))


if __name__ == "__main__":
    unittest.main()
