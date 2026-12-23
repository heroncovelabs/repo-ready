import dataclasses
import math
import string
import unittest

from repo_ready.password_entropy_estimator_s23p1 import (
    EntropyEstimate,
    estimate_password_entropy,
)


class TestCharacterClasses(unittest.TestCase):
    def test_single_classes(self) -> None:
        cases = (
            ("abc", "lowercase", 26),
            ("ABC", "uppercase", 26),
            ("123", "digits", 10),
            ("!?#", "punctuation", 32),
        )
        for password, name, size in cases:
            with self.subTest(name=name):
                result = estimate_password_entropy(password)
                self.assertEqual(result.classes, (name,))
                self.assertEqual(result.pool_size, size)

    def test_all_punctuation_is_one_class(self) -> None:
        result = estimate_password_entropy(string.punctuation)
        self.assertEqual(result.classes, ("punctuation",))
        self.assertEqual(result.pool_size, 32)

    def test_classes_are_reported_in_fixed_order(self) -> None:
        result = estimate_password_entropy("é !1Aa")
        self.assertEqual(
            result.classes,
            ("lowercase", "uppercase", "digits", "punctuation", "space", "other"),
        )
        self.assertEqual(result.pool_size, 26 + 26 + 10 + 32 + 1 + 1)

    def test_other_class_counts_distinct_characters(self) -> None:
        result = estimate_password_entropy("ééü")
        self.assertEqual(result.classes, ("other",))
        self.assertEqual(result.pool_size, 2)
        self.assertAlmostEqual(result.pool_bits, 3.0)

    def test_tab_belongs_to_other(self) -> None:
        result = estimate_password_entropy("a\tb")
        self.assertEqual(result.classes, ("lowercase", "other"))
        self.assertEqual(result.pool_size, 27)

    def test_surrounding_whitespace_is_not_stripped(self) -> None:
        result = estimate_password_entropy(" a ")
        self.assertEqual(result.length, 3)
        self.assertEqual(result.classes, ("lowercase", "space"))
        self.assertEqual(result.pool_size, 27)


class TestEntropy(unittest.TestCase):
    def test_distinct_characters(self) -> None:
        result = estimate_password_entropy("abcd")
        self.assertEqual(result.length, 4)
        self.assertAlmostEqual(result.shannon_bits_per_char, 2.0)
        self.assertAlmostEqual(result.shannon_bits, 8.0)
        self.assertAlmostEqual(result.pool_bits, 4 * math.log2(26))

    def test_uneven_frequencies(self) -> None:
        result = estimate_password_entropy("aab")
        expected = 2 * math.log2(3 / 2) + math.log2(3)
        self.assertAlmostEqual(result.shannon_bits, expected)
        self.assertAlmostEqual(result.shannon_bits_per_char, expected / 3)

    def test_repeated_character_has_zero_shannon_entropy(self) -> None:
        result = estimate_password_entropy("aaaa")
        self.assertEqual(result.shannon_bits, 0.0)
        self.assertEqual(result.shannon_bits_per_char, 0.0)
        self.assertAlmostEqual(result.pool_bits, 4 * math.log2(26))

    def test_single_other_character(self) -> None:
        result = estimate_password_entropy("é")
        self.assertEqual(result.pool_size, 1)
        self.assertEqual(result.pool_bits, 0.0)
        self.assertEqual(result.shannon_bits, 0.0)

    def test_result_is_deterministic_and_order_independent(self) -> None:
        first = estimate_password_entropy("aA1!aA1b")
        self.assertEqual(first, estimate_password_entropy("aA1!aA1b"))
        self.assertEqual(first, estimate_password_entropy("b1Aa!1Aa"))

    def test_result_is_frozen(self) -> None:
        result = estimate_password_entropy("abc")
        self.assertIsInstance(result, EntropyEstimate)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            result.pool_size = 1  # type: ignore[misc]


class TestInvalidInput(unittest.TestCase):
    def test_empty_string(self) -> None:
        with self.assertRaisesRegex(ValueError, "empty"):
            estimate_password_entropy("")

    def test_whitespace_only(self) -> None:
        for password in (" ", "   ", "\t", "\n", " \r\n\t", "\u00a0", "\u3000"):
            with self.subTest(password=password):
                with self.assertRaisesRegex(ValueError, "whitespace-only"):
                    estimate_password_entropy(password)

    def test_non_string(self) -> None:
        for value in (None, 123, b"abc", ["a"]):
            with self.subTest(value=value):
                with self.assertRaisesRegex(TypeError, "must be a str"):
                    estimate_password_entropy(value)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
