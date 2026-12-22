import unittest

from repo_ready.isbn13_checksum_validator import (
    InvalidISBNError,
    is_valid_isbn,
    is_valid_isbn10,
    is_valid_isbn13,
    isbn10_check_digit,
    isbn10_to_isbn13,
    isbn13_check_digit,
    normalize_isbn,
    to_isbn13,
    validate_isbn,
)


class TestNormalizeIsbn(unittest.TestCase):
    def test_strips_hyphens_and_spaces(self) -> None:
        self.assertEqual(normalize_isbn("0-306-40615-2"), "0306406152")
        self.assertEqual(normalize_isbn("978 0 306 40615 7"), "9780306406157")
        self.assertEqual(normalize_isbn("  978-0-306-40615-7\n"), "9780306406157")

    def test_uppercases_x_check_character(self) -> None:
        self.assertEqual(normalize_isbn("0-8044-2957-x"), "080442957X")

    def test_does_not_verify_check_digit(self) -> None:
        self.assertEqual(normalize_isbn("0306406153"), "0306406153")

    def test_rejects_wrong_length(self) -> None:
        for value in ("030640615", "03064061522", "978030640615", "97803064061577"):
            with self.subTest(value=value):
                with self.assertRaises(InvalidISBNError):
                    normalize_isbn(value)

    def test_rejects_empty_and_separator_only(self) -> None:
        for value in ("", "   ", "-", "--- ---"):
            with self.subTest(value=value):
                with self.assertRaises(InvalidISBNError):
                    normalize_isbn(value)

    def test_rejects_leading_or_trailing_separator(self) -> None:
        for value in ("-0306406152", "0306406152-"):
            with self.subTest(value=value):
                with self.assertRaises(InvalidISBNError):
                    normalize_isbn(value)

    def test_rejects_invalid_characters(self) -> None:
        for value in (
            "03064O6152",  # letter O instead of zero
            "X306406152",  # X outside the check position
            "978030640615X",  # X is never valid in ISBN-13
            "0306.406152",
            "0306_406152",
            "٣306406152",  # non-ASCII digit
        ):
            with self.subTest(value=value):
                with self.assertRaises(InvalidISBNError):
                    normalize_isbn(value)

    def test_rejects_non_string(self) -> None:
        for value in (None, 306406152, 9780306406157, b"0306406152"):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    normalize_isbn(value)  # type: ignore[arg-type]

    def test_invalid_isbn_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(InvalidISBNError, ValueError))


class TestCheckDigits(unittest.TestCase):
    def test_isbn10_check_digit(self) -> None:
        self.assertEqual(isbn10_check_digit("030640615"), "2")
        self.assertEqual(isbn10_check_digit("000000000"), "0")

    def test_isbn10_check_digit_x(self) -> None:
        self.assertEqual(isbn10_check_digit("080442957"), "X")

    def test_isbn13_check_digit(self) -> None:
        self.assertEqual(isbn13_check_digit("978030640615"), "7")
        self.assertEqual(isbn13_check_digit("978080442957"), "3")
        self.assertEqual(isbn13_check_digit("000000000000"), "0")

    def test_check_digit_rejects_bad_body(self) -> None:
        cases = [
            (isbn10_check_digit, "03064061"),
            (isbn10_check_digit, "0306406152"),
            (isbn10_check_digit, "0-306-4061"),
            (isbn10_check_digit, "03064061X"),
            (isbn13_check_digit, "97803064061"),
            (isbn13_check_digit, "9780306406157"),
            (isbn13_check_digit, "97803064061a"),
        ]
        for func, body in cases:
            with self.subTest(func=func.__name__, body=body):
                with self.assertRaises(InvalidISBNError):
                    func(body)

    def test_check_digit_rejects_non_string(self) -> None:
        with self.assertRaises(TypeError):
            isbn10_check_digit(30640615)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            isbn13_check_digit(978030640615)  # type: ignore[arg-type]


class TestValidateIsbn(unittest.TestCase):
    def test_valid_isbn10_and_isbn13(self) -> None:
        self.assertEqual(validate_isbn("0-306-40615-2"), "0306406152")
        self.assertEqual(validate_isbn("080442957x"), "080442957X")
        self.assertEqual(validate_isbn("978-0-306-40615-7"), "9780306406157")

    def test_wrong_check_digit_raises_with_expected_value(self) -> None:
        with self.assertRaisesRegex(InvalidISBNError, "expected '2', got '3'"):
            validate_isbn("0306406153")
        with self.assertRaisesRegex(InvalidISBNError, "expected '7', got '8'"):
            validate_isbn("9780306406158")
        with self.assertRaisesRegex(InvalidISBNError, "expected 'X', got '0'"):
            validate_isbn("0804429570")

    def test_malformed_raises(self) -> None:
        with self.assertRaises(InvalidISBNError):
            validate_isbn("not-an-isbn")

    def test_output_is_deterministic(self) -> None:
        results = {validate_isbn("978 0 306 40615 7") for _ in range(5)}
        self.assertEqual(results, {"9780306406157"})


class TestIsValidPredicates(unittest.TestCase):
    def test_is_valid_isbn(self) -> None:
        self.assertTrue(is_valid_isbn("0-306-40615-2"))
        self.assertTrue(is_valid_isbn("9780306406157"))
        self.assertFalse(is_valid_isbn("0306406153"))
        self.assertFalse(is_valid_isbn(""))
        self.assertFalse(is_valid_isbn("abc"))

    def test_is_valid_isbn10(self) -> None:
        self.assertTrue(is_valid_isbn10("080442957X"))
        self.assertFalse(is_valid_isbn10("9780306406157"))
        self.assertFalse(is_valid_isbn10("0306406153"))

    def test_is_valid_isbn13(self) -> None:
        self.assertTrue(is_valid_isbn13("978-0-306-40615-7"))
        self.assertFalse(is_valid_isbn13("0306406152"))
        self.assertFalse(is_valid_isbn13("9780306406158"))

    def test_predicates_raise_type_error_for_non_string(self) -> None:
        for func in (is_valid_isbn, is_valid_isbn10, is_valid_isbn13):
            with self.subTest(func=func.__name__):
                with self.assertRaises(TypeError):
                    func(None)  # type: ignore[arg-type]


class TestConversion(unittest.TestCase):
    def test_isbn10_to_isbn13(self) -> None:
        self.assertEqual(isbn10_to_isbn13("0-306-40615-2"), "9780306406157")
        self.assertEqual(isbn10_to_isbn13("080442957X"), "9780804429573")
        self.assertEqual(isbn10_to_isbn13("0000000000"), "9780000000002")

    def test_converted_isbn13_is_valid(self) -> None:
        for isbn10 in ("0306406152", "080442957X", "0198534531"):
            with self.subTest(isbn10=isbn10):
                self.assertTrue(is_valid_isbn13(isbn10_to_isbn13(isbn10)))

    def test_isbn10_to_isbn13_rejects_isbn13_input(self) -> None:
        with self.assertRaisesRegex(InvalidISBNError, "expected an ISBN-10"):
            isbn10_to_isbn13("9780306406157")

    def test_isbn10_to_isbn13_rejects_bad_check_digit(self) -> None:
        with self.assertRaises(InvalidISBNError):
            isbn10_to_isbn13("0306406153")

    def test_to_isbn13(self) -> None:
        self.assertEqual(to_isbn13("0-306-40615-2"), "9780306406157")
        self.assertEqual(to_isbn13("978 0 306 40615 7"), "9780306406157")

    def test_to_isbn13_rejects_invalid(self) -> None:
        with self.assertRaises(InvalidISBNError):
            to_isbn13("9780306406158")
        with self.assertRaises(TypeError):
            to_isbn13(None)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
