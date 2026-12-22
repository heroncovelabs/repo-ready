import math
import unittest

from repo_ready.password_entropy_estimator import (
    DIGIT_POOL,
    LOWER_POOL,
    SYMBOL_POOL,
    UPPER_POOL,
    EntropyEstimate,
    character_classes,
    character_pool_size,
    estimate_entropy,
    shannon_entropy_bits,
)

ALL_FUNCTIONS = (character_classes, character_pool_size, shannon_entropy_bits, estimate_entropy)


class TestCharacterClasses(unittest.TestCase):
    def test_single_classes(self) -> None:
        expected = {
            "abc": ("lower",),
            "ABC": ("upper",),
            "123": ("digit",),
            "!@#": ("symbol",),
            "éè": ("other",),
        }
        for text, classes in expected.items():
            with self.subTest(text=text):
                self.assertEqual(character_classes(text), classes)

    def test_fixed_order_regardless_of_input_order(self) -> None:
        self.assertEqual(
            character_classes("é!9Za"),
            ("lower", "upper", "digit", "symbol", "other"),
        )

    def test_space_counts_as_symbol(self) -> None:
        self.assertEqual(character_classes("a b"), ("lower", "symbol"))


class TestCharacterPoolSize(unittest.TestCase):
    def test_class_constants(self) -> None:
        self.assertEqual((LOWER_POOL, UPPER_POOL, DIGIT_POOL, SYMBOL_POOL), (26, 26, 10, 33))

    def test_single_class_pools(self) -> None:
        expected = {
            "hunter": LOWER_POOL,
            "HUNTER": UPPER_POOL,
            "2024": DIGIT_POOL,
            "!?": SYMBOL_POOL,
        }
        for text, pool in expected.items():
            with self.subTest(text=text):
                self.assertEqual(character_pool_size(text), pool)

    def test_combined_classes_add_up(self) -> None:
        self.assertEqual(character_pool_size("hunter2"), 36)
        self.assertEqual(character_pool_size("Hunter2"), 62)
        self.assertEqual(character_pool_size("Hunter2!"), 95)

    def test_pool_does_not_depend_on_repetition(self) -> None:
        self.assertEqual(character_pool_size("a"), character_pool_size("aaaaaaaaaa"))

    def test_non_ascii_adds_one_per_distinct_character(self) -> None:
        self.assertEqual(character_pool_size("é"), 1)
        self.assertEqual(character_pool_size("ééè"), 2)
        self.assertEqual(character_pool_size("aéèé"), LOWER_POOL + 2)

    def test_embedded_non_space_whitespace_is_other(self) -> None:
        self.assertEqual(character_pool_size("a\tb"), LOWER_POOL + 1)


class TestShannonEntropyBits(unittest.TestCase):
    def test_single_repeated_character_is_zero(self) -> None:
        self.assertEqual(shannon_entropy_bits("a"), 0.0)
        self.assertEqual(shannon_entropy_bits("aaaa"), 0.0)

    def test_uniform_distributions(self) -> None:
        self.assertAlmostEqual(shannon_entropy_bits("ab"), 1.0)
        self.assertAlmostEqual(shannon_entropy_bits("abcd"), 2.0)
        self.assertAlmostEqual(shannon_entropy_bits("abcdefgh"), 3.0)

    def test_skewed_distribution(self) -> None:
        expected = -(0.75 * math.log2(0.75) + 0.25 * math.log2(0.25))
        self.assertAlmostEqual(shannon_entropy_bits("aaab"), expected)

    def test_order_does_not_matter(self) -> None:
        self.assertEqual(shannon_entropy_bits("aabbc"), shannon_entropy_bits("cbaba"))

    def test_case_sensitive(self) -> None:
        self.assertAlmostEqual(shannon_entropy_bits("aA"), 1.0)

    def test_surrounding_whitespace_is_counted(self) -> None:
        self.assertAlmostEqual(shannon_entropy_bits(" a"), 1.0)


class TestEstimateEntropy(unittest.TestCase):
    def test_full_estimate(self) -> None:
        estimate = estimate_entropy("Hunter2!")
        self.assertIsInstance(estimate, EntropyEstimate)
        self.assertEqual(estimate.length, 8)
        self.assertEqual(estimate.classes, ("lower", "upper", "digit", "symbol"))
        self.assertEqual(estimate.pool_size, 95)
        self.assertAlmostEqual(estimate.pool_bits, 8 * math.log2(95))
        self.assertAlmostEqual(estimate.shannon_bits_per_char, 3.0)
        self.assertAlmostEqual(estimate.shannon_bits_total, 24.0)

    def test_repeated_character(self) -> None:
        estimate = estimate_entropy("zzzz")
        self.assertEqual(estimate.pool_size, LOWER_POOL)
        self.assertAlmostEqual(estimate.pool_bits, 4 * math.log2(LOWER_POOL))
        self.assertEqual(estimate.shannon_bits_per_char, 0.0)
        self.assertEqual(estimate.shannon_bits_total, 0.0)

    def test_single_non_ascii_character_has_zero_pool_bits(self) -> None:
        estimate = estimate_entropy("é")
        self.assertEqual(estimate.pool_size, 1)
        self.assertEqual(estimate.pool_bits, 0.0)

    def test_deterministic(self) -> None:
        text = "correct horse battery staple 42!"
        self.assertEqual(estimate_entropy(text), estimate_entropy(text))

    def test_estimate_is_immutable(self) -> None:
        estimate = estimate_entropy("hunter2")
        with self.assertRaises(AttributeError):
            estimate.pool_size = 1  # type: ignore[misc]


class TestInvalidInput(unittest.TestCase):
    def test_empty_string_rejected(self) -> None:
        for func in ALL_FUNCTIONS:
            with self.subTest(func=func.__name__):
                with self.assertRaisesRegex(ValueError, "empty"):
                    func("")

    def test_whitespace_only_rejected(self) -> None:
        for func in ALL_FUNCTIONS:
            for text in (" ", "   ", "\t", "\n", " \t\r\n", " ", "　"):
                with self.subTest(func=func.__name__, text=text):
                    with self.assertRaisesRegex(ValueError, "whitespace-only"):
                        func(text)

    def test_non_string_rejected(self) -> None:
        for func in ALL_FUNCTIONS:
            for value in (None, 123, b"hunter2", ["a"]):
                with self.subTest(func=func.__name__, value=value):
                    with self.assertRaisesRegex(TypeError, "must be a str"):
                        func(value)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
