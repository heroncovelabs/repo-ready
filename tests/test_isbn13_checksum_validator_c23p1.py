import unittest

from repo_ready.isbn13_checksum_validator_c23p1 import (
    ISBNError,
    clean_isbn,
    is_valid_isbn10,
    is_valid_isbn13,
    isbn10_check_digit,
    isbn10_to_isbn13,
    isbn13_check_digit,
    normalize_isbn,
    validate_isbn10,
    validate_isbn13,
)


class CheckDigitTests(unittest.TestCase):
    def test_isbn10_check_digit_numeric(self) -> None:
        self.assertEqual(isbn10_check_digit("030640615"), "2")
        self.assertEqual(isbn10_check_digit("031103209"), "5")

    def test_isbn10_check_digit_x(self) -> None:
        self.assertEqual(isbn10_check_digit("155860832"), "X")

    def test_isbn10_check_digit_zero(self) -> None:
        self.assertEqual(isbn10_check_digit("000000000"), "0")

    def test_isbn13_check_digit(self) -> None:
        self.assertEqual(isbn13_check_digit("978030640615"), "7")
        self.assertEqual(isbn13_check_digit("978000000000"), "2")

    def test_isbn10_check_digit_rejects_bad_length(self) -> None:
        with self.assertRaises(ISBNError):
            isbn10_check_digit("12345678")
        with self.assertRaises(ISBNError):
            isbn10_check_digit("1234567890")

    def test_isbn10_check_digit_rejects_non_digits(self) -> None:
        with self.assertRaises(ISBNError):
            isbn10_check_digit("12345678X")
        with self.assertRaises(ISBNError):
            isbn10_check_digit("1234-6789")

    def test_isbn13_check_digit_rejects_bad_input(self) -> None:
        with self.assertRaises(ISBNError):
            isbn13_check_digit("97803064061")
        with self.assertRaises(ISBNError):
            isbn13_check_digit("97803064061X")
        with self.assertRaises(ISBNError):
            isbn13_check_digit("")

    def test_check_digit_rejects_non_str(self) -> None:
        with self.assertRaises(TypeError):
            isbn10_check_digit(123456789)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            isbn13_check_digit(None)  # type: ignore[arg-type]

    def test_non_ascii_digits_rejected(self) -> None:
        # Arabic-Indic digits are str.isdigit() but not ASCII.
        with self.assertRaises(ISBNError):
            isbn13_check_digit("\u0660" * 12)


class ValidateIsbn10Tests(unittest.TestCase):
    def test_valid_isbn10_plain(self) -> None:
        self.assertEqual(validate_isbn10("0306406152"), "0306406152")

    def test_valid_isbn10_hyphens_and_spaces(self) -> None:
        self.assertEqual(validate_isbn10("0-306-40615-2"), "0306406152")
        self.assertEqual(validate_isbn10("0 306 40615 2"), "0306406152")

    def test_valid_isbn10_x_check(self) -> None:
        self.assertEqual(validate_isbn10("155860832X"), "155860832X")

    def test_lowercase_x_normalized(self) -> None:
        self.assertEqual(validate_isbn10("155860832x"), "155860832X")

    def test_wrong_check_digit(self) -> None:
        with self.assertRaises(ISBNError):
            validate_isbn10("0306406153")

    def test_wrong_length(self) -> None:
        with self.assertRaises(ISBNError):
            validate_isbn10("030640615")
        with self.assertRaises(ISBNError):
            validate_isbn10("03064061522")

    def test_bad_body_characters(self) -> None:
        with self.assertRaises(ISBNError):
            validate_isbn10("03064061X2")
        with self.assertRaises(ISBNError):
            validate_isbn10("abcdefghi0")

    def test_bad_check_character(self) -> None:
        with self.assertRaises(ISBNError):
            validate_isbn10("030640615Z")

    def test_empty_string(self) -> None:
        with self.assertRaises(ISBNError):
            validate_isbn10("")

    def test_non_str(self) -> None:
        with self.assertRaises(TypeError):
            validate_isbn10(None)  # type: ignore[arg-type]


class ValidateIsbn13Tests(unittest.TestCase):
    def test_valid_isbn13(self) -> None:
        self.assertEqual(validate_isbn13("9780306406157"), "9780306406157")

    def test_valid_isbn13_hyphenated(self) -> None:
        self.assertEqual(validate_isbn13("978-0-306-40615-7"), "9780306406157")

    def test_valid_979_prefix(self) -> None:
        body = "979000000000"
        value = body + isbn13_check_digit(body)
        self.assertEqual(validate_isbn13(value), value)

    def test_wrong_check_digit(self) -> None:
        with self.assertRaises(ISBNError):
            validate_isbn13("9780306406158")

    def test_wrong_prefix(self) -> None:
        body = "977030640615"
        value = body + isbn13_check_digit(body)
        with self.assertRaises(ISBNError):
            validate_isbn13(value)

    def test_wrong_length(self) -> None:
        with self.assertRaises(ISBNError):
            validate_isbn13("978030640615")
        with self.assertRaises(ISBNError):
            validate_isbn13("97803064061577")

    def test_x_not_allowed(self) -> None:
        with self.assertRaises(ISBNError):
            validate_isbn13("978030640615X")

    def test_empty_and_none(self) -> None:
        with self.assertRaises(ISBNError):
            validate_isbn13("")
        with self.assertRaises(TypeError):
            validate_isbn13(None)  # type: ignore[arg-type]


class BooleanHelpersTests(unittest.TestCase):
    def test_is_valid_isbn10(self) -> None:
        self.assertTrue(is_valid_isbn10("0-306-40615-2"))
        self.assertTrue(is_valid_isbn10("155860832X"))
        self.assertFalse(is_valid_isbn10("0306406153"))
        self.assertFalse(is_valid_isbn10("9780306406157"))
        self.assertFalse(is_valid_isbn10(""))

    def test_is_valid_isbn13(self) -> None:
        self.assertTrue(is_valid_isbn13("978-0-306-40615-7"))
        self.assertFalse(is_valid_isbn13("9780306406158"))
        self.assertFalse(is_valid_isbn13("0306406152"))
        self.assertFalse(is_valid_isbn13(""))

    def test_boolean_helpers_still_raise_type_error(self) -> None:
        with self.assertRaises(TypeError):
            is_valid_isbn10(None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            is_valid_isbn13(12)  # type: ignore[arg-type]


class ConversionTests(unittest.TestCase):
    def test_isbn10_to_isbn13(self) -> None:
        self.assertEqual(isbn10_to_isbn13("0306406152"), "9780306406157")

    def test_isbn10_to_isbn13_with_x(self) -> None:
        self.assertEqual(isbn10_to_isbn13("155860832X"), "9781558608320")

    def test_isbn10_to_isbn13_hyphenated(self) -> None:
        self.assertEqual(isbn10_to_isbn13("0-306-40615-2"), "9780306406157")

    def test_isbn10_to_isbn13_invalid(self) -> None:
        with self.assertRaises(ISBNError):
            isbn10_to_isbn13("0306406153")

    def test_isbn10_to_isbn13_is_valid_isbn13(self) -> None:
        converted = isbn10_to_isbn13("155860832X")
        self.assertTrue(is_valid_isbn13(converted))


class NormalizeTests(unittest.TestCase):
    def test_normalize_isbn10(self) -> None:
        self.assertEqual(normalize_isbn("0-306-40615-2"), "9780306406157")

    def test_normalize_isbn13(self) -> None:
        self.assertEqual(normalize_isbn("978 0 306 40615 7"), "9780306406157")

    def test_normalize_invalid_check(self) -> None:
        with self.assertRaises(ISBNError):
            normalize_isbn("0306406153")
        with self.assertRaises(ISBNError):
            normalize_isbn("9780306406158")

    def test_normalize_bad_length(self) -> None:
        with self.assertRaises(ISBNError):
            normalize_isbn("123")
        with self.assertRaises(ISBNError):
            normalize_isbn("")

    def test_normalize_non_str(self) -> None:
        with self.assertRaises(TypeError):
            normalize_isbn(None)  # type: ignore[arg-type]


class CleanTests(unittest.TestCase):
    def test_clean_removes_separators_and_uppercases(self) -> None:
        self.assertEqual(clean_isbn(" 155-860832x "), "155860832X")

    def test_clean_non_str(self) -> None:
        with self.assertRaises(TypeError):
            clean_isbn(0)  # type: ignore[arg-type]

    def test_isbn_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(ISBNError, ValueError))


if __name__ == "__main__":
    unittest.main()
