import unittest

from repo_ready.isbn13_checksum_validator_a23p2 import (
    IsbnError,
    is_valid_isbn,
    is_valid_isbn10,
    is_valid_isbn13,
    isbn10_check_digit,
    isbn10_to_isbn13,
    isbn13_check_digit,
    normalize_isbn,
)


class TestIsbn(unittest.TestCase):
    def test_check_digits(self) -> None:
        self.assertEqual(isbn10_check_digit("030640615"), "2")
        self.assertEqual(isbn10_check_digit("080442957"), "X")
        self.assertEqual(isbn13_check_digit("978030640615"), "7")
        self.assertEqual(isbn13_check_digit("978000000000"), "2")

    def test_check_digit_errors(self) -> None:
        for bad in ("", "12345678", "12345678a", "０３０６４０６１５"):
            with self.assertRaises(IsbnError):
                isbn10_check_digit(bad)
        with self.assertRaises(IsbnError):
            isbn13_check_digit("12345678901")

    def test_valid_isbn10(self) -> None:
        self.assertTrue(is_valid_isbn10("0-306-40615-2"))
        self.assertTrue(is_valid_isbn10("0 8044 2957 X"))
        self.assertFalse(is_valid_isbn10("0306406153"))
        self.assertFalse(is_valid_isbn10("030640615"))
        self.assertFalse(is_valid_isbn10("080442957x"))
        self.assertFalse(is_valid_isbn10("X306406152"))
        self.assertFalse(is_valid_isbn10(""))

    def test_valid_isbn13(self) -> None:
        self.assertTrue(is_valid_isbn13("978-0-306-40615-7"))
        self.assertFalse(is_valid_isbn13("9780306406158"))
        self.assertFalse(is_valid_isbn13("978030640615"))
        self.assertFalse(is_valid_isbn13("978030640615X"))

    def test_non_string(self) -> None:
        self.assertFalse(is_valid_isbn(None))  # type: ignore[arg-type]
        with self.assertRaises(IsbnError):
            normalize_isbn(123)  # type: ignore[arg-type]

    def test_is_valid_isbn(self) -> None:
        self.assertTrue(is_valid_isbn("0306406152"))
        self.assertTrue(is_valid_isbn("9780306406157"))
        self.assertFalse(is_valid_isbn("12345"))

    def test_conversion(self) -> None:
        self.assertEqual(isbn10_to_isbn13("0-306-40615-2"), "9780306406157")
        self.assertEqual(isbn10_to_isbn13("080442957X"), "9780804429573")
        with self.assertRaises(IsbnError):
            isbn10_to_isbn13("0306406153")
        with self.assertRaises(IsbnError):
            isbn10_to_isbn13("9780306406157")

    def test_normalize(self) -> None:
        self.assertEqual(normalize_isbn(" 0-306-40615-2 "), "9780306406157")
        self.assertEqual(normalize_isbn("978-0-306-40615-7"), "9780306406157")
        for bad in ("", "  - ", "123", "9780306406158", "0306406153", "97803064061a7"):
            with self.assertRaises(IsbnError):
                normalize_isbn(bad)

    def test_deterministic(self) -> None:
        self.assertEqual(normalize_isbn("0306406152"), normalize_isbn("0306406152"))


if __name__ == "__main__":
    unittest.main()
