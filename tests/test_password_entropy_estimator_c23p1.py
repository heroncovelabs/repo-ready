import math
import string
import unittest

from repo_ready.password_entropy_estimator_c23p1 import (
    CLASS_SIZES,
    EntropyEstimate,
    character_pool_size,
    estimate_entropy,
    shannon_entropy_bits,
)


class PoolSizeTests(unittest.TestCase):
    def test_single_classes(self) -> None:
        self.assertEqual(character_pool_size("abc"), 26)
        self.assertEqual(character_pool_size("ABC"), 26)
        self.assertEqual(character_pool_size("123"), 10)
        self.assertEqual(character_pool_size("!@#"), 33)

    def test_space_counts_as_symbol(self) -> None:
        self.assertEqual(character_pool_size("a b"), 26 + 33)

    def test_classes_are_summed(self) -> None:
        self.assertEqual(character_pool_size("aB"), 52)
        self.assertEqual(character_pool_size("aB1"), 62)
        self.assertEqual(character_pool_size("aB1!"), 95)

    def test_full_printable_ascii_pool(self) -> None:
        self.assertEqual(character_pool_size(string.ascii_letters + string.digits + string.punctuation + " "), 95)

    def test_class_sizes_constant(self) -> None:
        self.assertEqual(CLASS_SIZES["lowercase"], 26)
        self.assertEqual(CLASS_SIZES["uppercase"], 26)
        self.assertEqual(CLASS_SIZES["digits"], 10)
        self.assertEqual(CLASS_SIZES["symbols"], len(string.punctuation) + 1)

    def test_leading_and_trailing_spaces_allowed_when_content_present(self) -> None:
        self.assertEqual(character_pool_size("  a  "), 26 + 33)

    def test_deterministic(self) -> None:
        self.assertEqual(character_pool_size("Xy9#"), character_pool_size("Xy9#"))


class ShannonEntropyTests(unittest.TestCase):
    def test_repeated_character_is_zero(self) -> None:
        self.assertEqual(shannon_entropy_bits("aaaa"), 0.0)
        self.assertEqual(shannon_entropy_bits("z"), 0.0)

    def test_two_equal_symbols_is_one_bit_each(self) -> None:
        self.assertAlmostEqual(shannon_entropy_bits("ab"), 2.0)

    def test_four_distinct_characters(self) -> None:
        self.assertAlmostEqual(shannon_entropy_bits("abcd"), 8.0)

    def test_skewed_distribution(self) -> None:
        # p(a)=3/4, p(b)=1/4 -> H = 0.811278... bits/char, times 4 chars.
        expected = 4 * (-(0.75 * math.log2(0.75) + 0.25 * math.log2(0.25)))
        self.assertAlmostEqual(shannon_entropy_bits("aaab"), expected)

    def test_order_does_not_matter(self) -> None:
        self.assertAlmostEqual(shannon_entropy_bits("aabb"), shannon_entropy_bits("abab"))

    def test_non_negative(self) -> None:
        self.assertGreaterEqual(shannon_entropy_bits("Tr0ub4dor&3"), 0.0)


class EstimateEntropyTests(unittest.TestCase):
    def test_returns_dataclass_with_all_figures(self) -> None:
        estimate = estimate_entropy("abcd")
        self.assertIsInstance(estimate, EntropyEstimate)
        self.assertEqual(estimate.length, 4)
        self.assertEqual(estimate.pool_size, 26)
        self.assertAlmostEqual(estimate.shannon_bits_per_char, 2.0)
        self.assertAlmostEqual(estimate.shannon_bits, 8.0)
        self.assertAlmostEqual(estimate.brute_force_bits, 4 * math.log2(26))

    def test_matches_standalone_functions(self) -> None:
        text = "Passw0rd!"
        estimate = estimate_entropy(text)
        self.assertEqual(estimate.pool_size, character_pool_size(text))
        self.assertAlmostEqual(estimate.shannon_bits, shannon_entropy_bits(text))

    def test_zero_entropy_for_repeated_character(self) -> None:
        estimate = estimate_entropy("!!!")
        self.assertEqual(estimate.shannon_bits_per_char, 0.0)
        self.assertEqual(estimate.shannon_bits, 0.0)
        self.assertAlmostEqual(estimate.brute_force_bits, 3 * math.log2(33))

    def test_is_frozen(self) -> None:
        estimate = estimate_entropy("ab")
        with self.assertRaises(Exception):
            estimate.length = 10  # type: ignore[misc]


class InvalidInputTests(unittest.TestCase):
    def _assert_rejected(self, value: object, exc: type[Exception]) -> None:
        with self.assertRaises(exc):
            character_pool_size(value)  # type: ignore[arg-type]
        with self.assertRaises(exc):
            shannon_entropy_bits(value)  # type: ignore[arg-type]
        with self.assertRaises(exc):
            estimate_entropy(value)  # type: ignore[arg-type]

    def test_empty_string_rejected(self) -> None:
        self._assert_rejected("", ValueError)

    def test_whitespace_only_rejected(self) -> None:
        for value in (" ", "   ", "\t", "\n", " \t\r\n "):
            with self.subTest(value=value):
                self._assert_rejected(value, ValueError)

    def test_none_rejected(self) -> None:
        self._assert_rejected(None, TypeError)

    def test_non_string_rejected(self) -> None:
        for value in (b"abc", 123, ["a"], 1.5):
            with self.subTest(value=value):
                self._assert_rejected(value, TypeError)

    def test_unsupported_characters_rejected(self) -> None:
        for value in ("café", "a\tb", "abc\n", "x\x00y", "日本"):
            with self.subTest(value=value):
                self._assert_rejected(value, ValueError)

    def test_error_message_names_character(self) -> None:
        with self.assertRaisesRegex(ValueError, "unsupported character"):
            character_pool_size("é")

    def test_whitespace_message(self) -> None:
        with self.assertRaisesRegex(ValueError, "whitespace-only"):
            shannon_entropy_bits("  ")

    def test_type_message(self) -> None:
        with self.assertRaisesRegex(TypeError, "expected str, got NoneType"):
            estimate_entropy(None)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
