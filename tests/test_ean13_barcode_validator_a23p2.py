import unittest
from dataclasses import FrozenInstanceError

from repo_ready import ean13_barcode_validator_a23p2 as module
from repo_ready.ean13_barcode_validator_a23p2 import (
    EAN13,
    UPCA,
    BarcodeValidation,
    complete_ean13,
    complete_upca,
    compute_ean13_check_digit,
    compute_upca_check_digit,
    validate_ean13,
    validate_upca,
)


class TestModuleSurface(unittest.TestCase):
    def test_exports(self) -> None:
        for name in module.__all__:
            self.assertTrue(hasattr(module, name), name)

    def test_symbologies(self) -> None:
        self.assertEqual(module.SYMBOLOGIES, ("EAN-13", "UPC-A"))


class TestCheckDigits(unittest.TestCase):
    def test_ean13_known_values(self) -> None:
        self.assertEqual(compute_ean13_check_digit("400638133393"), 1)
        self.assertEqual(compute_ean13_check_digit("590123412345"), 7)
        self.assertEqual(compute_ean13_check_digit("000000000000"), 0)

    def test_upca_known_values(self) -> None:
        self.assertEqual(compute_upca_check_digit("03600029145"), 2)
        self.assertEqual(compute_upca_check_digit("01234567890"), 5)
        self.assertEqual(compute_upca_check_digit("00000000000"), 0)

    def test_check_digit_can_be_nine(self) -> None:
        # Single digit 1 in position 1 gives total 1 -> check 9.
        self.assertEqual(compute_ean13_check_digit("100000000000"), 9)

    def test_complete_ean13(self) -> None:
        self.assertEqual(complete_ean13("400638133393"), "4006381333931")
        self.assertEqual(complete_ean13("000000000000"), "0000000000000")

    def test_complete_upca(self) -> None:
        self.assertEqual(complete_upca("03600029145"), "036000291452")
        self.assertEqual(complete_upca("01234567890"), "012345678905")

    def test_completed_codes_validate(self) -> None:
        self.assertTrue(validate_ean13(complete_ean13("590123412345")).valid)
        self.assertTrue(validate_upca(complete_upca("03600029145")).valid)


class TestValidateEan13(unittest.TestCase):
    def test_valid_code(self) -> None:
        result = validate_ean13("4006381333931")
        self.assertEqual(
            result,
            BarcodeValidation("4006381333931", EAN13, True, 1, "ok"),
        )

    def test_wrong_check_digit(self) -> None:
        result = validate_ean13("4006381333932")
        self.assertFalse(result.valid)
        self.assertEqual(result.expected_check_digit, 1)
        self.assertEqual(result.reason, "check digit mismatch: expected 1")

    def test_every_wrong_check_digit_is_rejected(self) -> None:
        for digit in range(10):
            code = "400638133393" + str(digit)
            with self.subTest(code=code):
                result = validate_ean13(code)
                self.assertEqual(result.valid, digit == 1)
                self.assertEqual(result.expected_check_digit, 1)

    def test_wrong_length_is_invalid_not_raised(self) -> None:
        for code in ["400638133393", "40063813339311", "", "0"]:
            with self.subTest(code=code):
                result = validate_ean13(code)
                self.assertFalse(result.valid)
                self.assertIsNone(result.expected_check_digit)
                self.assertEqual(result.reason, f"expected 13 digits, got {len(code)}")

    def test_non_digit_characters_are_invalid(self) -> None:
        for code in ["40063813339X1", " 4006381333931", "4006381333931\n", "\u06644006381333931"]:
            with self.subTest(code=code):
                result = validate_ean13(code)
                self.assertFalse(result.valid)
                self.assertIsNone(result.expected_check_digit)
                self.assertEqual(result.reason, "contains non-digit characters")

    def test_non_string_raises(self) -> None:
        for value in [4006381333931, None, ["4006381333931"]]:
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    validate_ean13(value)  # type: ignore[arg-type]


class TestValidateUpca(unittest.TestCase):
    def test_valid_code(self) -> None:
        result = validate_upca("036000291452")
        self.assertEqual(result, BarcodeValidation("036000291452", UPCA, True, 2, "ok"))

    def test_wrong_check_digit(self) -> None:
        result = validate_upca("036000291453")
        self.assertFalse(result.valid)
        self.assertEqual(result.expected_check_digit, 2)
        self.assertEqual(result.reason, "check digit mismatch: expected 2")

    def test_thirteen_digits_is_wrong_length(self) -> None:
        result = validate_upca("4006381333931")
        self.assertFalse(result.valid)
        self.assertIsNone(result.expected_check_digit)
        self.assertEqual(result.reason, "expected 12 digits, got 13")

    def test_empty_and_non_digit(self) -> None:
        self.assertEqual(validate_upca("").reason, "expected 12 digits, got 0")
        self.assertEqual(validate_upca("03600029145-").reason, "contains non-digit characters")

    def test_non_string_raises(self) -> None:
        with self.assertRaises(TypeError):
            validate_upca(36000291452)  # type: ignore[arg-type]


class TestCompleteErrors(unittest.TestCase):
    def test_ean13_body_must_be_twelve_digits(self) -> None:
        for body in ["", "40063813339", "4006381333931", "40063813339X", "400638 13339"]:
            with self.subTest(body=body):
                with self.assertRaises(ValueError):
                    complete_ean13(body)
                with self.assertRaises(ValueError):
                    compute_ean13_check_digit(body)

    def test_upca_body_must_be_eleven_digits(self) -> None:
        for body in ["", "0360002914", "036000291452", "0360002914X"]:
            with self.subTest(body=body):
                with self.assertRaises(ValueError):
                    complete_upca(body)
                with self.assertRaises(ValueError):
                    compute_upca_check_digit(body)

    def test_non_string_body_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            complete_ean13(400638133393)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            complete_upca(None)  # type: ignore[arg-type]


class TestRecords(unittest.TestCase):
    def test_validation_is_frozen(self) -> None:
        result = validate_upca("036000291452")
        with self.assertRaises(FrozenInstanceError):
            result.valid = False  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
