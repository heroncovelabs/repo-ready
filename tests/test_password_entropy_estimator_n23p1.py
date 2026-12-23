import math
import unittest

from repo_ready.password_entropy_estimator_n23p1 import (
    DIGIT_POOL,
    LOWERCASE_POOL,
    SYMBOL_POOL,
    UPPERCASE_POOL,
    EntropyEstimate,
    character_pool_size,
    estimate_entropy,
    shannon_entropy_bits,
)

INVALID_TEXTS = ["", " ", "   ", "\t", "\n", " \t\r\n ", "　"]
NON_STRINGS = [None, 123, 1.5, b"hunter2", ["hunter2"]]


class TestPoolConstants(unittest.TestCase):
    def test_class_sizes(self) -> None:
        self.assertEqual(LOWERCASE_POOL, 26)
        self.assertEqual(UPPERCASE_POOL, 26)
        self.assertEqual(DIGIT_POOL, 10)
        self.assertEqual(SYMBOL_POOL, 33)


class TestCharacterPoolSize(unittest.TestCase):
    def test_single_classes(self) -> None:
        expected = {
            "hunter": 26,
            "HUNTER": 26,
            "2024": 10,
            "!@#$": 33,
        }
        for text, pool in expected.items():
            with self.subTest(text=text):
                self.assertEqual(character_pool_size(text), pool)

    def test_combined_classes(self) -> None:
        expected = {
            "hunter2": 36,
            "Hunter": 52,
            "Hunter2": 62,
            "Hunter2!": 95,
            "a1!": 69,
        }
        for text, pool in expected.items():
            with self.subTest(text=text):
                self.assertEqual(character_pool_size(text), pool)

    def test_space_counts_as_symbol(self) -> None:
        self.assertEqual(character_pool_size("correct horse"), 26 + 33)
        self.assertEqual(character_pool_size("a b!"), 26 + 33)

    def test_class_counted_once_regardless_of_repeats(self) -> None:
        self.assertEqual(character_pool_size("aaaaaaaa"), 26)
        self.assertEqual(character_pool_size("abcxyz"), 26)

    def test_other_characters_add_one_each_distinct(self) -> None:
        self.assertEqual(character_pool_size("é"), 1)
        self.assertEqual(character_pool_size("éé"), 1)
        self.assertEqual(character_pool_size("éü"), 2)
        self.assertEqual(character_pool_size("café"), 26 + 1)
        self.assertEqual(character_pool_size("a\tb"), 26 + 1)
        self.assertEqual(character_pool_size("\U0001F600x"), 26 + 1)

    def test_surrounding_whitespace_is_kept(self) -> None:
        self.assertEqual(character_pool_size(" a "), 26 + 33)

    def test_rejects_empty_or_whitespace(self) -> None:
        for text in INVALID_TEXTS:
            with self.subTest(text=text):
                with self.assertRaises(ValueError):
                    character_pool_size(text)

    def test_rejects_non_strings(self) -> None:
        for value in NON_STRINGS:
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    character_pool_size(value)  # type: ignore[arg-type]


class TestShannonEntropyBits(unittest.TestCase):
    def test_single_character(self) -> None:
        result = shannon_entropy_bits("a")
        self.assertEqual(result, 0.0)
        self.assertEqual(math.copysign(1.0, result), 1.0)

    def test_repeated_character_is_zero(self) -> None:
        result = shannon_entropy_bits("zzzzzz")
        self.assertEqual(result, 0.0)
        self.assertEqual(math.copysign(1.0, result), 1.0)

    def test_uniform_distributions(self) -> None:
        expected = {
            "ab": 1.0,
            "abab": 1.0,
            "abcd": 2.0,
            "abcdefgh": 3.0,
            "0123456789abcdef": 4.0,
        }
        for text, bits in expected.items():
            with self.subTest(text=text):
                self.assertAlmostEqual(shannon_entropy_bits(text), bits, places=12)

    def test_skewed_distribution(self) -> None:
        # p(a) = 3/4, p(b) = 1/4
        expected = -(0.75 * math.log2(0.75) + 0.25 * math.log2(0.25))
        self.assertAlmostEqual(shannon_entropy_bits("aaab"), expected, places=12)
        self.assertAlmostEqual(shannon_entropy_bits("abaa"), expected, places=12)

    def test_known_value(self) -> None:
        # "hello": h, e, o once each and l twice.
        expected = -(3 * (0.2 * math.log2(0.2)) + 0.4 * math.log2(0.4))
        self.assertAlmostEqual(shannon_entropy_bits("hello"), expected, places=12)

    def test_case_sensitive(self) -> None:
        self.assertAlmostEqual(shannon_entropy_bits("aA"), 1.0, places=12)

    def test_order_independent_and_deterministic(self) -> None:
        first = shannon_entropy_bits("Hunter2!")
        self.assertEqual(first, shannon_entropy_bits("!2retnuH"))
        self.assertEqual(first, shannon_entropy_bits("Hunter2!"))

    def test_bounded_by_log2_of_distinct_characters(self) -> None:
        text = "Tr0ub4dor&3"
        bound = math.log2(len(set(text)))
        self.assertLessEqual(shannon_entropy_bits(text), bound + 1e-12)
        self.assertGreater(shannon_entropy_bits(text), 0.0)

    def test_rejects_empty_or_whitespace(self) -> None:
        for text in INVALID_TEXTS:
            with self.subTest(text=text):
                with self.assertRaises(ValueError):
                    shannon_entropy_bits(text)

    def test_rejects_non_strings(self) -> None:
        for value in NON_STRINGS:
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    shannon_entropy_bits(value)  # type: ignore[arg-type]


class TestEstimateEntropy(unittest.TestCase):
    def test_combines_measures(self) -> None:
        result = estimate_entropy("abcd")
        self.assertIsInstance(result, EntropyEstimate)
        self.assertEqual(result.length, 4)
        self.assertEqual(result.pool_size, 26)
        self.assertAlmostEqual(result.pool_bits, 4 * math.log2(26), places=12)
        self.assertAlmostEqual(result.shannon_bits_per_char, 2.0, places=12)
        self.assertAlmostEqual(result.shannon_bits_total, 8.0, places=12)

    def test_full_printable_pool(self) -> None:
        result = estimate_entropy("Hunter2!")
        self.assertEqual(result.length, 8)
        self.assertEqual(result.pool_size, 95)
        self.assertAlmostEqual(result.pool_bits, 8 * math.log2(95), places=12)
        self.assertAlmostEqual(result.shannon_bits_per_char, 3.0, places=12)
        self.assertAlmostEqual(result.shannon_bits_total, 24.0, places=12)

    def test_single_other_character_has_zero_bits(self) -> None:
        result = estimate_entropy("é")
        self.assertEqual(result.pool_size, 1)
        self.assertEqual(result.pool_bits, 0.0)
        self.assertEqual(result.shannon_bits_total, 0.0)

    def test_deterministic_and_immutable(self) -> None:
        first = estimate_entropy("correct horse battery staple")
        self.assertEqual(first, estimate_entropy("correct horse battery staple"))
        with self.assertRaises(AttributeError):
            first.pool_size = 1  # type: ignore[misc]

    def test_rejects_empty_or_whitespace(self) -> None:
        for text in INVALID_TEXTS:
            with self.subTest(text=text):
                with self.assertRaises(ValueError):
                    estimate_entropy(text)

    def test_rejects_non_strings(self) -> None:
        for value in NON_STRINGS:
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    estimate_entropy(value)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
