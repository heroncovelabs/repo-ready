import hashlib
import math
import unittest

from repo_ready.bloom_filter_deterministic_a23p1 import (
    BloomFilter,
    estimate_false_positive_rate,
    hash_positions,
    optimal_bit_count,
    optimal_hash_count,
)


class TestSizing(unittest.TestCase):
    def test_optimal_bit_count_known_value(self) -> None:
        self.assertEqual(optimal_bit_count(1000, 0.01), 9586)

    def test_optimal_bit_count_matches_formula(self) -> None:
        for n, p in [(1, 0.5), (10, 0.1), (500, 0.001), (12345, 0.05)]:
            expected = math.ceil(-n * math.log(p) / math.log(2) ** 2)
            self.assertEqual(optimal_bit_count(n, p), expected)

    def test_optimal_bit_count_minimum_is_one(self) -> None:
        self.assertEqual(optimal_bit_count(1, 0.99), 1)

    def test_optimal_hash_count_known_value(self) -> None:
        self.assertEqual(optimal_hash_count(9586, 1000), 7)

    def test_optimal_hash_count_never_below_one(self) -> None:
        self.assertEqual(optimal_hash_count(1, 1000), 1)

    def test_estimate_false_positive_rate_known_value(self) -> None:
        self.assertAlmostEqual(
            estimate_false_positive_rate(9586, 7, 1000), 0.010034531962677978, places=12
        )

    def test_estimate_false_positive_rate_empty_is_zero(self) -> None:
        self.assertEqual(estimate_false_positive_rate(100, 3, 0), 0.0)

    def test_estimate_false_positive_rate_increases_with_items(self) -> None:
        rates = [estimate_false_positive_rate(100, 3, n) for n in range(0, 50, 5)]
        self.assertEqual(rates, sorted(rates))
        self.assertLess(rates[-1], 1.0)


class TestSizingErrors(unittest.TestCase):
    def test_capacity_type_errors(self) -> None:
        for bad in (1.0, "10", None, True):
            with self.assertRaises(TypeError):
                optimal_bit_count(bad, 0.1)  # type: ignore[arg-type]

    def test_capacity_value_errors(self) -> None:
        for bad in (0, -1):
            with self.assertRaises(ValueError):
                optimal_bit_count(bad, 0.1)

    def test_probability_type_errors(self) -> None:
        for bad in ("0.1", None, False):
            with self.assertRaises(TypeError):
                optimal_bit_count(10, bad)  # type: ignore[arg-type]

    def test_probability_value_errors(self) -> None:
        for bad in (0, 0.0, 1, 1.0, -0.5, 1.5, math.nan, math.inf):
            with self.assertRaises(ValueError):
                optimal_bit_count(10, bad)

    def test_hash_count_errors(self) -> None:
        with self.assertRaises(ValueError):
            optimal_hash_count(0, 10)
        with self.assertRaises(ValueError):
            optimal_hash_count(10, 0)
        with self.assertRaises(TypeError):
            optimal_hash_count(10.0, 10)  # type: ignore[arg-type]

    def test_estimate_errors(self) -> None:
        with self.assertRaises(ValueError):
            estimate_false_positive_rate(0, 1, 1)
        with self.assertRaises(ValueError):
            estimate_false_positive_rate(10, 0, 1)
        with self.assertRaises(ValueError):
            estimate_false_positive_rate(10, 1, -1)
        with self.assertRaises(TypeError):
            estimate_false_positive_rate(10, 1, 1.5)  # type: ignore[arg-type]


class TestHashPositions(unittest.TestCase):
    def test_known_positions(self) -> None:
        self.assertEqual(
            hash_positions("apple", 9586, 7), [9045, 3331, 7203, 1489, 5361, 9233, 3519]
        )

    def test_matches_double_sha256_double_hashing(self) -> None:
        first = hashlib.sha256(b"banana").digest()
        second = hashlib.sha256(first).digest()
        h1 = int.from_bytes(first[:8], "big")
        h2 = int.from_bytes(second[:8], "big")
        expected = [(h1 + i * h2) % 1000 for i in range(5)]
        self.assertEqual(hash_positions(b"banana", 1000, 5), expected)

    def test_str_and_bytes_are_equivalent(self) -> None:
        self.assertEqual(hash_positions("café", 777, 4), hash_positions("café".encode(), 777, 4))
        self.assertEqual(hash_positions(bytearray(b"x"), 50, 3), hash_positions(b"x", 50, 3))

    def test_positions_within_range_and_repeatable(self) -> None:
        for m in (1, 2, 7, 64, 1001):
            positions = hash_positions("item", m, 6)
            self.assertEqual(len(positions), 6)
            self.assertTrue(all(0 <= p < m for p in positions))
            self.assertEqual(positions, hash_positions("item", m, 6))

    def test_empty_item_is_allowed(self) -> None:
        self.assertEqual(len(hash_positions("", 100, 3)), 3)

    def test_errors(self) -> None:
        for bad in (1, None, 1.5, ["a"]):
            with self.assertRaises(TypeError):
                hash_positions(bad, 10, 1)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            hash_positions("a", 0, 1)
        with self.assertRaises(ValueError):
            hash_positions("a", 10, 0)


class TestBloomFilter(unittest.TestCase):
    def test_exact_sizing(self) -> None:
        bloom = BloomFilter(10, 0.1)
        self.assertEqual(bloom.capacity, 10)
        self.assertEqual(bloom.target_false_positive_rate, 0.1)
        self.assertEqual(bloom.bit_count, 48)
        self.assertEqual(bloom.hash_count, 3)
        self.assertEqual(bloom.to_hex(), "00" * 6)

    def test_byte_array_rounds_up_to_whole_bytes(self) -> None:
        bloom = BloomFilter(1000, 0.01)
        self.assertEqual(bloom.bit_count, 9586)
        self.assertEqual(len(bloom.to_hex()), 2 * math.ceil(9586 / 8))

    def test_empty_filter(self) -> None:
        bloom = BloomFilter(10, 0.1)
        self.assertEqual(len(bloom), 0)
        self.assertEqual(bloom.item_count, 0)
        self.assertEqual(bloom.set_bit_count(), 0)
        self.assertEqual(bloom.estimated_false_positive_rate(), 0.0)
        self.assertFalse(bloom.might_contain("anything"))
        self.assertNotIn("anything", bloom)

    def test_add_sets_deterministic_bits(self) -> None:
        bloom = BloomFilter(10, 0.1)
        self.assertTrue(bloom.add("a"))
        self.assertEqual(bloom.to_hex(), "400500000000")
        self.assertEqual(bloom.set_bit_count(), 3)
        self.assertEqual(len(bloom), 1)

    def test_add_is_idempotent(self) -> None:
        bloom = BloomFilter(10, 0.1)
        bloom.add("a")
        snapshot = bloom.to_hex()
        self.assertFalse(bloom.add("a"))
        self.assertFalse(bloom.add(b"a"))
        self.assertEqual(bloom.to_hex(), snapshot)
        self.assertEqual(len(bloom), 1)

    def test_no_false_negatives(self) -> None:
        bloom = BloomFilter(200, 0.01)
        items = [f"item-{i}" for i in range(200)]
        for item in items:
            bloom.add(item)
        for item in items:
            self.assertIn(item, bloom)
            self.assertTrue(bloom.might_contain(item.encode()))

    def test_observed_false_positive_rate_near_target(self) -> None:
        bloom = BloomFilter(1000, 0.01)
        for i in range(1000):
            bloom.add(f"member-{i}")
        false_positives = sum(f"absent-{i}" in bloom for i in range(10000))
        self.assertLess(false_positives / 10000, 0.03)
        self.assertAlmostEqual(bloom.estimated_false_positive_rate(), 0.01, delta=0.002)

    def test_identical_inputs_produce_identical_filters(self) -> None:
        first = BloomFilter(50, 0.05)
        second = BloomFilter(50, 0.05)
        for i in range(30):
            first.add(f"k{i}")
        for i in reversed(range(30)):
            second.add(f"k{i}".encode())
        self.assertEqual(first.to_hex(), second.to_hex())

    def test_single_bit_filter(self) -> None:
        bloom = BloomFilter(1, 0.99)
        self.assertEqual(bloom.bit_count, 1)
        self.assertEqual(bloom.hash_count, 1)
        bloom.add("x")
        self.assertEqual(bloom.to_hex(), "01")
        self.assertIn("anything", bloom)

    def test_constructor_errors(self) -> None:
        with self.assertRaises(ValueError):
            BloomFilter(0, 0.1)
        with self.assertRaises(ValueError):
            BloomFilter(10, 1.0)
        with self.assertRaises(TypeError):
            BloomFilter("10", 0.1)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            BloomFilter(10, None)  # type: ignore[arg-type]

    def test_item_type_errors(self) -> None:
        bloom = BloomFilter(10, 0.1)
        with self.assertRaises(TypeError):
            bloom.add(123)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            bloom.might_contain(None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            _ = 1.5 in bloom
        self.assertEqual(bloom.set_bit_count(), 0)


if __name__ == "__main__":
    unittest.main()
