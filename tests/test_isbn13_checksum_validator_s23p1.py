import unittest

from repo_ready.isbn13_checksum_validator_s23p1 import (
    ISBNError,
    is_valid_isbn,
    is_valid_isbn10,
    is_valid_isbn13,
    isbn10_check_digit,
    isbn10_to_isbn13,
    isbn13_check_digit,
    normalize_isbn,
    normalize_to_isbn13,
)


class TestCheckDigits(unittest.TestCase):
    def test_isbn10_check_digit_numeric(self) -> None:
        self.assertEqual(isbn10_check_digit("030640615"), "2")
        self.assertEqual(isbn10_check_digit("000000000"), "0")
        self.assertEqual(isbn10_check_digit("123456789"), "X")
        self.assertEqual(isbn10_check_digit("030640615"), "2")

    def test_isbn10_check_digit_x(self) -> None:
        # 0-8044-2957-X
        self.assertEqual(isbn10_check_digit("080442957"), "X")

    def test_isbn13_check_digit(self) -> None:
        self.assertEqual(isbn13_check_digit("978030640615"), "7")
        self.assertEqual(isbn13_check_digit("978316148410"), "0")
        self.assertEqual(isbn13_check_digit("000000000000"), "0")

    def test_isbn10_check_digit_rejects_bad_body(self) -> None:
        for bad in ["", "12345678", "1234567890", "12345678X", "12345 678", "١٢٣٤٥٦٧٨٩"]:
            with self.subTest(bad=bad):
                with self.assertRaises(ISBNError):
                    isbn10_check_digit(bad)

    def test_isbn13_check_digit_rejects_bad_body(self) -> None:
        for bad in ["", "97803064061", "9780306406157", "97803064061X"]:
            with self.subTest(bad=bad):
                with self.assertRaises(ISBNError):
                    isbn13_check_digit(bad)

    def test_check_digit_rejects_non_string(self) -> None:
        with self.assertRaises(TypeError):
            isbn10_check_digit(123456789)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            isbn13_check_digit(None)  # type: ignore[arg-type]


class TestNormalize(unittest.TestCase):
    def test_plain_isbn10(self) -> None:
        self.assertEqual(normalize_isbn("0306406152"), "0306406152")

    def test_hyphenated_isbn10(self) -> None:
        self.assertEqual(normalize_isbn("0-306-40615-2"), "0306406152")

    def test_spaced_isbn10(self) -> None:
        self.assertEqual(normalize_isbn("0 306 40615 2"), "0306406152")

    def test_isbn10_lowercase_x_is_uppercased(self) -> None:
        self.assertEqual(normalize_isbn("0-8044-2957-x"), "080442957X")

    def test_isbn10_uppercase_x(self) -> None:
        self.assertEqual(normalize_isbn("0-8044-2957-X"), "080442957X")

    def test_hyphenated_isbn13(self) -> None:
        self.assertEqual(normalize_isbn("978-0-306-40615-7"), "9780306406157")

    def test_spaced_isbn13(self) -> None:
        self.assertEqual(normalize_isbn("978 0 306 40615 7"), "9780306406157")

    def test_mixed_separators(self) -> None:
        self.assertEqual(normalize_isbn("978-0 306-40615 7"), "9780306406157")

    def test_bad_checksum_isbn10_raises(self) -> None:
        with self.assertRaises(ISBNError):
            normalize_isbn("0306406153")

    def test_bad_checksum_isbn13_raises(self) -> None:
        with self.assertRaises(ISBNError):
            normalize_isbn("9780306406158")

    def test_wrong_length_raises(self) -> None:
        for bad in ["", "1", "030640615", "03064061522", "97803064061", "978030640615712"]:
            with self.subTest(bad=bad):
                with self.assertRaises(ISBNError):
                    normalize_isbn(bad)

    def test_only_separators_raises(self) -> None:
        with self.assertRaises(ISBNError):
            normalize_isbn("- - -")

    def test_non_digit_characters_raise(self) -> None:
        for bad in ["03064061A2", "978030640615X", "abcdefghij", "978-0-306-4061-5a"]:
            with self.subTest(bad=bad):
                with self.assertRaises(ISBNError):
                    normalize_isbn(bad)

    def test_x_only_allowed_as_isbn10_check(self) -> None:
        # X in the body of an ISBN-10 is never valid.
        with self.assertRaises(ISBNError):
            normalize_isbn("03064X6152")

    def test_non_ascii_digits_rejected(self) -> None:
        # Arabic-Indic digits are str.isdigit() True but not ASCII.
        with self.assertRaises(ISBNError):
            normalize_isbn("٩٧٨٠٣٠٦٤٠٦١٥٧")

    def test_non_string_raises_type_error(self) -> None:
        for bad in [None, 9780306406157, b"9780306406157", ["9780306406157"]]:
            with self.subTest(bad=repr(bad)):
                with self.assertRaises(TypeError):
                    normalize_isbn(bad)  # type: ignore[arg-type]

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(ISBNError, ValueError))


class TestValidity(unittest.TestCase):
    def test_valid_isbn10(self) -> None:
        self.assertTrue(is_valid_isbn10("0306406152"))
        self.assertTrue(is_valid_isbn10("0-306-40615-2"))
        self.assertTrue(is_valid_isbn10("0-8044-2957-X"))
        self.assertTrue(is_valid_isbn10("0-8044-2957-x"))

    def test_invalid_isbn10_checksum(self) -> None:
        self.assertFalse(is_valid_isbn10("0306406153"))
        self.assertFalse(is_valid_isbn10("0-8044-2957-0"))

    def test_isbn10_wrong_length_or_chars(self) -> None:
        for bad in ["", "030640615", "03064061522", "03064X6152", "03064061A2", "978030640615"]:
            with self.subTest(bad=bad):
                self.assertFalse(is_valid_isbn10(bad))

    def test_valid_isbn13(self) -> None:
        self.assertTrue(is_valid_isbn13("9780306406157"))
        self.assertTrue(is_valid_isbn13("978-0-306-40615-7"))
        self.assertTrue(is_valid_isbn13("978-3-16-148410-0"))

    def test_invalid_isbn13_checksum(self) -> None:
        self.assertFalse(is_valid_isbn13("9780306406158"))
        self.assertFalse(is_valid_isbn13("9783161484101"))

    def test_isbn13_wrong_length_or_chars(self) -> None:
        for bad in ["", "978030640615", "97803064061571", "978030640615X", "978-0-306-4061A-7"]:
            with self.subTest(bad=bad):
                self.assertFalse(is_valid_isbn13(bad))

    def test_isbn10_is_not_valid_isbn13_and_vice_versa(self) -> None:
        self.assertFalse(is_valid_isbn13("0306406152"))
        self.assertFalse(is_valid_isbn10("9780306406157"))

    def test_is_valid_isbn_accepts_either(self) -> None:
        self.assertTrue(is_valid_isbn("0306406152"))
        self.assertTrue(is_valid_isbn("9780306406157"))
        self.assertFalse(is_valid_isbn("0306406153"))
        self.assertFalse(is_valid_isbn("9780306406158"))
        self.assertFalse(is_valid_isbn("12345"))

    def test_predicates_return_false_for_non_strings(self) -> None:
        for bad in [None, 306406152, 9780306406157, b"0306406152", [], object()]:
            with self.subTest(bad=repr(bad)):
                self.assertFalse(is_valid_isbn10(bad))
                self.assertFalse(is_valid_isbn13(bad))
                self.assertFalse(is_valid_isbn(bad))

    def test_predicates_never_raise_on_odd_strings(self) -> None:
        for odd in ["", " ", "-", "X", "XXXXXXXXXX", "\n", "٩٧٨٠٣٠٦٤٠٦١٥٧"]:
            with self.subTest(odd=odd):
                self.assertFalse(is_valid_isbn10(odd))
                self.assertFalse(is_valid_isbn13(odd))
                self.assertFalse(is_valid_isbn(odd))


class TestConversion(unittest.TestCase):
    def test_isbn10_to_isbn13_known_value(self) -> None:
        self.assertEqual(isbn10_to_isbn13("0306406152"), "9780306406157")

    def test_isbn10_to_isbn13_with_x_check(self) -> None:
        # 0-8044-2957-X -> 978-0-8044-2957-? (check recomputed)
        result = isbn10_to_isbn13("0-8044-2957-X")
        self.assertEqual(result[:12], "978080442957")
        self.assertTrue(is_valid_isbn13(result))
        self.assertEqual(len(result), 13)

    def test_isbn10_to_isbn13_accepts_hyphens_and_lowercase_x(self) -> None:
        self.assertEqual(isbn10_to_isbn13("0-8044-2957-x"), isbn10_to_isbn13("080442957X"))

    def test_isbn10_to_isbn13_output_is_bare_and_valid(self) -> None:
        for isbn10 in ["0306406152", "0471958697", "0132350882", "080442957X"]:
            with self.subTest(isbn10=isbn10):
                result = isbn10_to_isbn13(isbn10)
                self.assertTrue(result.isdigit())
                self.assertTrue(result.startswith("978"))
                self.assertTrue(is_valid_isbn13(result))

    def test_isbn10_to_isbn13_rejects_bad_checksum(self) -> None:
        with self.assertRaises(ISBNError):
            isbn10_to_isbn13("0306406153")

    def test_isbn10_to_isbn13_rejects_isbn13(self) -> None:
        with self.assertRaises(ISBNError):
            isbn10_to_isbn13("9780306406157")

    def test_isbn10_to_isbn13_rejects_garbage(self) -> None:
        for bad in ["", "123", "abcdefghij", "03064X6152"]:
            with self.subTest(bad=bad):
                with self.assertRaises(ISBNError):
                    isbn10_to_isbn13(bad)

    def test_isbn10_to_isbn13_rejects_non_string(self) -> None:
        with self.assertRaises(TypeError):
            isbn10_to_isbn13(306406152)  # type: ignore[arg-type]

    def test_normalize_to_isbn13_from_isbn10(self) -> None:
        self.assertEqual(normalize_to_isbn13("0-306-40615-2"), "9780306406157")

    def test_normalize_to_isbn13_from_isbn13(self) -> None:
        self.assertEqual(normalize_to_isbn13("978-0-306-40615-7"), "9780306406157")

    def test_normalize_to_isbn13_rejects_invalid(self) -> None:
        with self.assertRaises(ISBNError):
            normalize_to_isbn13("0306406153")
        with self.assertRaises(ISBNError):
            normalize_to_isbn13("9780306406158")
        with self.assertRaises(TypeError):
            normalize_to_isbn13(None)  # type: ignore[arg-type]

    def test_conversion_is_deterministic(self) -> None:
        first = [isbn10_to_isbn13("0306406152") for _ in range(5)]
        self.assertEqual(len(set(first)), 1)


if __name__ == "__main__":
    unittest.main()
