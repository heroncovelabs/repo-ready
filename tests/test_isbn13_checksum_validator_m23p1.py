import unittest

from repo_ready.isbn13_checksum_validator_m23p1 import (
    clean_isbn,
    is_valid_isbn10,
    is_valid_isbn13,
    isbn10_check_digit,
    isbn10_to_isbn13,
    isbn13_check_digit,
    normalize_isbn13,
)

# Well-known identifiers with correct check digits.
ISBN10_VALID = ["0306406152", "0-306-40615-2", "080442957X", "0-8044-2957-x", "0198526636"]
ISBN13_VALID = ["9780306406157", "978-0-306-40615-7", "978-0-8044-2957-3", "9780198526636"]


class TestCleanIsbn(unittest.TestCase):
    def test_strips_hyphens_and_spaces(self) -> None:
        self.assertEqual(clean_isbn("978-0 306-40615-7"), "9780306406157")

    def test_upper_cases_check_character(self) -> None:
        self.assertEqual(clean_isbn("0-8044-2957-x"), "080442957X")

    def test_rejects_non_string(self) -> None:
        with self.assertRaises(TypeError):
            clean_isbn(9780306406157)  # type: ignore[arg-type]

    def test_rejects_wrong_length(self) -> None:
        for value in ["", "123", "123456789", "12345678901234"]:
            with self.subTest(value=value), self.assertRaises(ValueError):
                clean_isbn(value)

    def test_rejects_non_digit_body(self) -> None:
        with self.assertRaises(ValueError):
            clean_isbn("03064A6152")

    def test_rejects_x_in_isbn10_body(self) -> None:
        with self.assertRaises(ValueError):
            clean_isbn("03X6406152")

    def test_rejects_x_in_isbn13(self) -> None:
        with self.assertRaises(ValueError):
            clean_isbn("978030640615X")

    def test_rejects_non_ascii_digits(self) -> None:
        # Arabic-Indic digit one is a Unicode digit but not an ASCII digit.
        with self.assertRaises(ValueError):
            clean_isbn("\u0661" * 13)


class TestCheckDigits(unittest.TestCase):
    def test_isbn10_check_digit_examples(self) -> None:
        self.assertEqual(isbn10_check_digit("030640615"), "2")
        self.assertEqual(isbn10_check_digit("080442957"), "X")
        self.assertEqual(isbn10_check_digit("000000000"), "0")

    def test_isbn13_check_digit_examples(self) -> None:
        self.assertEqual(isbn13_check_digit("978030640615"), "7")
        self.assertEqual(isbn13_check_digit("978080442957"), "3")
        self.assertEqual(isbn13_check_digit("000000000000"), "0")

    def test_isbn10_check_digit_rejects_bad_input(self) -> None:
        for value in ["", "12345678", "1234567890", "12345678X", "abcdefghi"]:
            with self.subTest(value=value), self.assertRaises(ValueError):
                isbn10_check_digit(value)

    def test_isbn13_check_digit_rejects_bad_input(self) -> None:
        for value in ["", "97803064061", "9780306406157", "97803064061X"]:
            with self.subTest(value=value), self.assertRaises(ValueError):
                isbn13_check_digit(value)

    def test_check_digit_rejects_non_string(self) -> None:
        with self.assertRaises(TypeError):
            isbn10_check_digit(30640615)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            isbn13_check_digit(978030640615)  # type: ignore[arg-type]


class TestIsValidIsbn10(unittest.TestCase):
    def test_valid_identifiers(self) -> None:
        for value in ISBN10_VALID:
            with self.subTest(value=value):
                self.assertTrue(is_valid_isbn10(value))

    def test_wrong_check_character(self) -> None:
        self.assertFalse(is_valid_isbn10("0306406153"))
        self.assertFalse(is_valid_isbn10("080442957x0"))

    def test_malformed_returns_false(self) -> None:
        for value in ["", "030640615", "03064061522", "03X6406152", "abcdefghij"]:
            with self.subTest(value=value):
                self.assertFalse(is_valid_isbn10(value))

    def test_isbn13_is_not_isbn10(self) -> None:
        self.assertFalse(is_valid_isbn10("9780306406157"))

    def test_non_string_raises(self) -> None:
        with self.assertRaises(TypeError):
            is_valid_isbn10(None)  # type: ignore[arg-type]


class TestIsValidIsbn13(unittest.TestCase):
    def test_valid_identifiers(self) -> None:
        for value in ISBN13_VALID:
            with self.subTest(value=value):
                self.assertTrue(is_valid_isbn13(value))

    def test_wrong_check_digit(self) -> None:
        self.assertFalse(is_valid_isbn13("9780306406158"))

    def test_malformed_returns_false(self) -> None:
        for value in ["", "978030640615", "97803064061577", "978030640615X", "978030640615A"]:
            with self.subTest(value=value):
                self.assertFalse(is_valid_isbn13(value))

    def test_isbn10_is_not_isbn13(self) -> None:
        self.assertFalse(is_valid_isbn13("0306406152"))

    def test_non_string_raises(self) -> None:
        with self.assertRaises(TypeError):
            is_valid_isbn13(9780306406157)  # type: ignore[arg-type]


class TestIsbn10ToIsbn13(unittest.TestCase):
    def test_conversion_examples(self) -> None:
        self.assertEqual(isbn10_to_isbn13("0306406152"), "9780306406157")
        self.assertEqual(isbn10_to_isbn13("0-8044-2957-X"), "9780804429573")
        self.assertEqual(isbn10_to_isbn13("080442957x"), "9780804429573")

    def test_converted_value_is_valid_isbn13(self) -> None:
        for value in ISBN10_VALID:
            with self.subTest(value=value):
                self.assertTrue(is_valid_isbn13(isbn10_to_isbn13(value)))

    def test_output_has_978_prefix_and_no_formatting(self) -> None:
        result = isbn10_to_isbn13("0-306-40615-2")
        self.assertTrue(result.startswith("978"))
        self.assertEqual(len(result), 13)
        self.assertTrue(result.isascii() and result.isdigit())

    def test_invalid_isbn10_raises(self) -> None:
        for value in ["0306406153", "9780306406157", "", "03064061X2"]:
            with self.subTest(value=value), self.assertRaises(ValueError):
                isbn10_to_isbn13(value)

    def test_non_string_raises(self) -> None:
        with self.assertRaises(TypeError):
            isbn10_to_isbn13(306406152)  # type: ignore[arg-type]


class TestNormalizeIsbn13(unittest.TestCase):
    def test_isbn13_is_returned_without_formatting(self) -> None:
        self.assertEqual(normalize_isbn13("978-0-306-40615-7"), "9780306406157")

    def test_isbn10_is_converted(self) -> None:
        self.assertEqual(normalize_isbn13("0-306-40615-2"), "9780306406157")
        self.assertEqual(normalize_isbn13("080442957X"), "9780804429573")

    def test_deterministic(self) -> None:
        first = normalize_isbn13("0306406152")
        second = normalize_isbn13("0306406152")
        self.assertEqual(first, second)

    def test_invalid_check_digit_raises(self) -> None:
        for value in ["9780306406158", "0306406153"]:
            with self.subTest(value=value), self.assertRaises(ValueError):
                normalize_isbn13(value)

    def test_malformed_input_raises(self) -> None:
        for value in ["", "12345", "97803064061X7", "abcdefghijklm"]:
            with self.subTest(value=value), self.assertRaises(ValueError):
                normalize_isbn13(value)

    def test_non_string_raises(self) -> None:
        with self.assertRaises(TypeError):
            normalize_isbn13(None)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
