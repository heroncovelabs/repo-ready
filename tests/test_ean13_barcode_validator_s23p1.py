import unittest

from repo_ready.ean13_barcode_validator_s23p1 import (
    complete_ean13,
    complete_upc_a,
    ean13_check_digit,
    is_valid_barcode,
    is_valid_ean13,
    is_valid_upc_a,
    upc_a_check_digit,
)

# (function, correct input length)
FUNCTIONS = (
    (ean13_check_digit, 12),
    (complete_ean13, 12),
    (upc_a_check_digit, 11),
    (complete_upc_a, 11),
    (is_valid_ean13, 13),
    (is_valid_upc_a, 12),
    (is_valid_barcode, 13),
    (is_valid_barcode, 12),
)


class CheckDigitTests(unittest.TestCase):
    def test_ean13_known_codes(self) -> None:
        for code in ("4006381333931", "5901234123457", "9780306406157"):
            with self.subTest(code=code):
                self.assertEqual(ean13_check_digit(code[:-1]), code[-1])
                self.assertEqual(complete_ean13(code[:-1]), code)

    def test_upc_a_known_code(self) -> None:
        self.assertEqual(upc_a_check_digit("03600029145"), "2")
        self.assertEqual(complete_upc_a("03600029145"), "036000291452")

    def test_zero_check_digit(self) -> None:
        self.assertEqual(ean13_check_digit("000000000000"), "0")
        self.assertEqual(ean13_check_digit("130000000000"), "0")
        self.assertEqual(upc_a_check_digit("00000000000"), "0")
        self.assertEqual(upc_a_check_digit("31000000000"), "0")


class ValidationTests(unittest.TestCase):
    def test_valid_codes(self) -> None:
        self.assertTrue(is_valid_ean13("4006381333931"))
        self.assertTrue(is_valid_upc_a("036000291452"))
        self.assertTrue(is_valid_barcode("4006381333931"))
        self.assertTrue(is_valid_barcode("036000291452"))

    def test_upc_a_with_leading_zero_is_valid_ean13(self) -> None:
        self.assertTrue(is_valid_ean13("0036000291452"))

    def test_every_wrong_check_digit_is_rejected(self) -> None:
        for digit in "023456789":
            with self.subTest(digit=digit):
                self.assertFalse(is_valid_ean13("400638133393" + digit))
                self.assertFalse(is_valid_barcode("400638133393" + digit))
        for digit in "013456789":
            with self.subTest(digit=digit):
                self.assertFalse(is_valid_upc_a("03600029145" + digit))
                self.assertFalse(is_valid_barcode("03600029145" + digit))


class InvalidInputTests(unittest.TestCase):
    def test_non_string_raises_type_error(self) -> None:
        for function, _ in FUNCTIONS:
            for value in (None, 4006381333931, b"036000291452", ["0"] * 12):
                with self.subTest(function=function.__name__, value=value):
                    with self.assertRaises(TypeError):
                        function(value)

    def test_wrong_length_raises_value_error(self) -> None:
        for function, length in FUNCTIONS:
            if function is is_valid_barcode:
                lengths = (0, 11, 14)
            else:
                lengths = (0, length - 1, length + 1)
            for wrong in lengths:
                with self.subTest(function=function.__name__, length=wrong):
                    with self.assertRaisesRegex(ValueError, f"got {wrong} characters"):
                        function("0" * wrong)

    def test_non_digits_raise_value_error(self) -> None:
        # Includes non-ASCII digits, which str.isdigit() would accept.
        for bad in (" ", "-", "+", "a", "\n", "\u0663", "\uff11", "\u00b2"):
            for function, length in FUNCTIONS:
                with self.subTest(function=function.__name__, bad=bad):
                    with self.assertRaisesRegex(ValueError, "only the digits"):
                        function("0" * (length - 1) + bad)


if __name__ == "__main__":
    unittest.main()
