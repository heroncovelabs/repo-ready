import hashlib
import math
import unittest

from repo_ready.bloom_filter_deterministic_a23p1_d23m2_033 import (
    BloomFilter,
    optimal_parameters,
)


class TestSizing(unittest.TestCase):
    def test_known_parameters(self) -> None:
        self.assertEqual(optimal_parameters(1000, 0.01), (9586, 7))
        self.assertEqual(optimal_parameters(1, 0.5), (2, 1))

    def test_at_least_one_hash(self) -> None:
        self.assertEqual(optimal_parameters(100, 0.99), (3, 1))

    def test_byte_array_is_exactly_large_enough(self) -> None:
        for size_bits, size_bytes in ((1, 1), (8, 1), (9, 2), (9586, 1199)):
            bloom = BloomFilter(size_bits, 3)
            self.assertEqual(bloom.size_bits, size_bits)
            self.assertEqual(len(bloom.to_bytes()), size_bytes)

    def test_from_capacity(self) -> None:
        bloom = BloomFilter.from_capacity(1000, 0.01)
        self.assertEqual((bloom.size_bits, bloom.num_hashes), (9586, 7))

    def test_invalid_capacity(self) -> None:
        with self.assertRaises(ValueError):
            optimal_parameters(0, 0.01)
        for capacity in (1.5, True):
            with self.assertRaises(TypeError):
                optimal_parameters(capacity, 0.01)

    def test_invalid_error_rate(self) -> None:
        for rate in (0.0, 1.0, -0.1, 1.5, math.nan):
            with self.assertRaises(ValueError):
                optimal_parameters(10, rate)

    def test_invalid_constructor_arguments(self) -> None:
        for args in ((0, 1), (8, 0), (-8, 1)):
            with self.assertRaises(ValueError):
                BloomFilter(*args)
        for args in ((8.0, 1), (8, True)):
            with self.assertRaises(TypeError):
                BloomFilter(*args)


class TestHashing(unittest.TestCase):
    def test_positions_use_double_hashing_over_double_sha256(self) -> None:
        digest = hashlib.sha256(hashlib.sha256(b"alpha").digest()).digest()
        first = int.from_bytes(digest[:16], "big")
        second = int.from_bytes(digest[16:], "big")
        expected = tuple((first + i * (second % 1009)) % 1009 for i in range(5))
        self.assertEqual(BloomFilter(1009, 5).positions("alpha"), expected)

    def test_zero_step_falls_back_to_one(self) -> None:
        # With m == 1 every step is zero modulo m.
        self.assertEqual(BloomFilter(1, 3).positions("alpha"), (0, 0, 0))
        # With m == 2 roughly half the items have an even second hash.
        bloom = BloomFilter(2, 2)
        for number in range(32):
            self.assertEqual(set(bloom.positions(str(number))), {0, 1})

    def test_text_and_utf8_bytes_are_the_same_item(self) -> None:
        bloom = BloomFilter(256, 4)
        self.assertEqual(bloom.positions("café"), bloom.positions("café".encode()))

    def test_rejects_other_item_types(self) -> None:
        bloom = BloomFilter(64, 2)
        for item in (1, None, bytearray(b"x")):
            with self.assertRaises(TypeError):
                bloom.add(item)
            with self.assertRaises(TypeError):
                item in bloom
        self.assertEqual(bloom.count, 0)


class TestMembership(unittest.TestCase):
    def test_empty_filter_contains_nothing(self) -> None:
        bloom = BloomFilter(64, 3)
        self.assertNotIn("alpha", bloom)
        self.assertEqual(bloom.bits_set, 0)
        self.assertEqual(bloom.to_bytes(), bytes(8))

    def test_no_false_negatives(self) -> None:
        items = [f"item-{number}" for number in range(500)]
        bloom = BloomFilter.from_capacity(500, 0.01)
        bloom.update(items)
        self.assertTrue(all(item in bloom for item in items))
        self.assertEqual(bloom.count, 500)

    def test_empty_item(self) -> None:
        bloom = BloomFilter(64, 3)
        bloom.add(b"")
        self.assertIn("", bloom)

    def test_bits_match_positions(self) -> None:
        bloom = BloomFilter(77, 4)
        bloom.add("alpha")
        value = int.from_bytes(bloom.to_bytes(), "little")
        expected = set(bloom.positions("alpha"))
        self.assertEqual({j for j in range(77) if value >> j & 1}, expected)
        self.assertEqual(bloom.bits_set, len(expected))

    def test_same_input_gives_same_bits(self) -> None:
        first = BloomFilter(512, 5)
        second = BloomFilter(512, 5)
        first.update(["a", "b", "c"])
        second.update(["c", "a", "b"])
        self.assertEqual(first.to_bytes(), second.to_bytes())

    def test_observed_false_positives_are_near_target(self) -> None:
        bloom = BloomFilter.from_capacity(1000, 0.01)
        bloom.update(f"in-{number}" for number in range(1000))
        hits = sum(f"out-{number}" in bloom for number in range(10000))
        self.assertLess(hits, 200)


class TestFalsePositiveEstimate(unittest.TestCase):
    def test_empty_filter(self) -> None:
        self.assertEqual(BloomFilter(64, 3).estimated_false_positive_rate(), 0.0)

    def test_matches_formula(self) -> None:
        bloom = BloomFilter(100, 3)
        bloom.update(["a", "b", "c", "d"])
        self.assertAlmostEqual(
            bloom.estimated_false_positive_rate(),
            (1 - math.exp(-3 * 4 / 100)) ** 3,
        )

    def test_near_target_at_capacity(self) -> None:
        bloom = BloomFilter.from_capacity(1000, 0.01)
        bloom.update(str(number) for number in range(1000))
        self.assertAlmostEqual(
            bloom.estimated_false_positive_rate(), 0.01, delta=0.001
        )

    def test_repeated_items_are_counted(self) -> None:
        bloom = BloomFilter(100, 3)
        bloom.add("a")
        bits, rate = bloom.to_bytes(), bloom.estimated_false_positive_rate()
        bloom.add("a")
        self.assertEqual(bloom.to_bytes(), bits)
        self.assertEqual(bloom.count, 2)
        self.assertGreater(bloom.estimated_false_positive_rate(), rate)


if __name__ == "__main__":
    unittest.main()
