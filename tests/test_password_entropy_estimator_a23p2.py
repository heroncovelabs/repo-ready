import math
import unittest

from repo_ready.password_entropy_estimator_a23p2 import (
    pool_entropy_bits,
    pool_size,
    shannon_entropy_bits,
    shannon_entropy_per_char,
)


class TestPoolSize(unittest.TestCase):
    def test_classes(self) -> None:
        self.assertEqual(pool_size("abc"), 26)
        self.assertEqual(pool_size("ABC"), 26)
        self.assertEqual(pool_size("123"), 10)
        self.assertEqual(pool_size("!!"), 33)
        self.assertEqual(pool_size("é"), 128)

    def test_combined(self) -> None:
        self.assertEqual(pool_size("aA1!"), 26 + 26 + 10 + 33)
        self.assertEqual(pool_size("aA1!é"), 26 + 26 + 10 + 33 + 128)

    def test_space_inside_counts_as_symbol(self) -> None:
        self.assertEqual(pool_size("a b"), 26 + 33)


class TestEntropy(unittest.TestCase):
    def test_single_symbol_zero(self) -> None:
        self.assertEqual(shannon_entropy_per_char("aaaa"), 0.0)
        self.assertEqual(shannon_entropy_bits("aaaa"), 0.0)

    def test_uniform(self) -> None:
        self.assertAlmostEqual(shannon_entropy_per_char("abcd"), 2.0)
        self.assertAlmostEqual(shannon_entropy_bits("abcd"), 8.0)

    def test_skewed(self) -> None:
        expected = -(0.75 * math.log2(0.75) + 0.25 * math.log2(0.25))
        self.assertAlmostEqual(shannon_entropy_per_char("aaab"), expected)

    def test_pool_entropy(self) -> None:
        self.assertAlmostEqual(pool_entropy_bits("abcd"), 4 * math.log2(26))

    def test_deterministic(self) -> None:
        self.assertEqual(shannon_entropy_bits("Hello1!"), shannon_entropy_bits("Hello1!"))


class TestInvalid(unittest.TestCase):
    def test_empty_and_whitespace(self) -> None:
        for fn in (pool_size, shannon_entropy_per_char, shannon_entropy_bits, pool_entropy_bits):
            for bad in ("", " ", "\t\n  "):
                with self.assertRaises(ValueError):
                    fn(bad)

    def test_non_string(self) -> None:
        for fn in (pool_size, shannon_entropy_per_char, shannon_entropy_bits, pool_entropy_bits):
            for bad in (None, 123, b"abc"):
                with self.assertRaises(TypeError):
                    fn(bad)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
