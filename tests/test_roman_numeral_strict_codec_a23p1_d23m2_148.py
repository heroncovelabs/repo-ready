import unittest

from repo_ready.roman_numeral_strict_codec_a23p1_d23m2_148 import (
    int_to_roman,
    is_valid_roman,
    roman_to_int,
)


class TestRoman(unittest.TestCase):
    def test_known(self) -> None:
        cases = {1: "I", 4: "IV", 9: "IX", 14: "XIV", 40: "XL", 90: "XC",
                 400: "CD", 900: "CM", 1994: "MCMXCIV", 3888: "MMMDCCCLXXXVIII",
                 3999: "MMMCMXCIX"}
        for n, r in cases.items():
            self.assertEqual(int_to_roman(n), r)
            self.assertEqual(roman_to_int(r), n)

    def test_roundtrip_all(self) -> None:
        for n in range(1, 4000):
            self.assertEqual(roman_to_int(int_to_roman(n)), n)

    def test_int_out_of_range(self) -> None:
        for n in (0, -1, 4000):
            with self.assertRaises(ValueError):
                int_to_roman(n)

    def test_int_bad_type(self) -> None:
        for v in (True, 1.0, "1", None):
            with self.assertRaises(TypeError):
                int_to_roman(v)  # type: ignore[arg-type]

    def test_malformed(self) -> None:
        bad = ["", "IIII", "VV", "IC", "IL", "XM", "VX", "IIV", "IXI", "CMC",
               "MMMM", "iv", "XIIII", "LC", "DM", "IVI", "XXXX", " X", "A",
               "CDC", "VIV", "IXX"]
        for s in bad:
            with self.assertRaises(ValueError, msg=s):
                roman_to_int(s)
            self.assertFalse(is_valid_roman(s))

    def test_text_bad_type(self) -> None:
        with self.assertRaises(TypeError):
            roman_to_int(5)  # type: ignore[arg-type]
        self.assertFalse(is_valid_roman(None))  # type: ignore[arg-type]

    def test_valid(self) -> None:
        self.assertTrue(is_valid_roman("MMMCMXCIX"))


if __name__ == "__main__":
    unittest.main()
