import unittest

from repo_ready.roman_numeral_strict_codec_m23p1 import (
    MAX_VALUE,
    MIN_VALUE,
    RomanNumeralError,
    from_roman,
    is_canonical_roman,
    to_roman,
)

KNOWN_PAIRS = [
    (1, "I"),
    (2, "II"),
    (3, "III"),
    (4, "IV"),
    (5, "V"),
    (9, "IX"),
    (14, "XIV"),
    (40, "XL"),
    (44, "XLIV"),
    (49, "XLIX"),
    (90, "XC"),
    (99, "XCIX"),
    (400, "CD"),
    (444, "CDXLIV"),
    (500, "D"),
    (900, "CM"),
    (1994, "MCMXCIV"),
    (2024, "MMXXIV"),
    (3888, "MMMDCCCLXXXVIII"),
    (3999, "MMMCMXCIX"),
]


class TestToRoman(unittest.TestCase):
    def test_known_values(self) -> None:
        for value, numeral in KNOWN_PAIRS:
            with self.subTest(value=value):
                self.assertEqual(to_roman(value), numeral)

    def test_bounds(self) -> None:
        self.assertEqual((MIN_VALUE, MAX_VALUE), (1, 3999))
        self.assertEqual(to_roman(MIN_VALUE), "I")
        self.assertEqual(to_roman(MAX_VALUE), "MMMCMXCIX")

    def test_deterministic(self) -> None:
        self.assertEqual(to_roman(1987), to_roman(1987))

    def test_out_of_range_rejected(self) -> None:
        for value in (0, -1, 4000, 10**6):
            with self.subTest(value=value):
                with self.assertRaises(RomanNumeralError):
                    to_roman(value)

    def test_non_int_rejected(self) -> None:
        for value in (True, False, 1.0, "1", None, [1]):
            with self.subTest(value=value):
                with self.assertRaises(RomanNumeralError):
                    to_roman(value)  # type: ignore[arg-type]

    def test_error_is_value_error(self) -> None:
        with self.assertRaises(ValueError):
            to_roman(0)


class TestFromRoman(unittest.TestCase):
    def test_known_numerals(self) -> None:
        for value, numeral in KNOWN_PAIRS:
            with self.subTest(numeral=numeral):
                self.assertEqual(from_roman(numeral), value)

    def test_full_round_trip(self) -> None:
        for value in range(MIN_VALUE, MAX_VALUE + 1):
            self.assertEqual(from_roman(to_roman(value)), value)

    def test_malformed_subtractive_rejected(self) -> None:
        for numeral in (
            "IIX", "IIV", "IL", "IC", "ID", "IM", "VX", "VL", "XD", "XM",
            "LC", "DM", "IXI", "IXV", "XCX", "CMC", "IVI", "XLX", "CDC",
            "IXIV", "XCXL", "CMCD", "VIV", "LXL", "DCD", "XIIX",
        ):
            with self.subTest(numeral=numeral):
                with self.assertRaises(RomanNumeralError):
                    from_roman(numeral)

    def test_non_canonical_repetition_rejected(self) -> None:
        for numeral in ("IIII", "XXXX", "CCCC", "MMMM", "VV", "LL", "DD"):
            with self.subTest(numeral=numeral):
                with self.assertRaises(RomanNumeralError):
                    from_roman(numeral)

    def test_wrong_order_rejected(self) -> None:
        for numeral in ("IM", "VM", "XMM", "CMM", "DCM", "LXC", "VIX"):
            with self.subTest(numeral=numeral):
                with self.assertRaises(RomanNumeralError):
                    from_roman(numeral)

    def test_bad_characters_and_formatting_rejected(self) -> None:
        for numeral in (
            "", "iv", "Xiv", " X", "X ", "X\n", "A", "XIIA", "12", "X-I",
            "Ⅻ",
        ):
            with self.subTest(numeral=numeral):
                with self.assertRaises(RomanNumeralError):
                    from_roman(numeral)

    def test_non_str_rejected(self) -> None:
        for numeral in (None, 4, b"IV", ["I", "V"]):
            with self.subTest(numeral=numeral):
                with self.assertRaises(RomanNumeralError):
                    from_roman(numeral)  # type: ignore[arg-type]

    def test_error_message_mentions_input(self) -> None:
        with self.assertRaisesRegex(RomanNumeralError, "IIX"):
            from_roman("IIX")


class TestIsCanonicalRoman(unittest.TestCase):
    def test_accepts_canonical(self) -> None:
        for _, numeral in KNOWN_PAIRS:
            with self.subTest(numeral=numeral):
                self.assertTrue(is_canonical_roman(numeral))

    def test_rejects_invalid(self) -> None:
        for numeral in ("", "IIX", "IIII", "iv", "MMMM"):
            with self.subTest(numeral=numeral):
                self.assertFalse(is_canonical_roman(numeral))

    def test_rejects_non_str(self) -> None:
        self.assertFalse(is_canonical_roman(7))  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
