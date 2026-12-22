import hashlib
import math
import unittest

from repo_ready.bloom_filter_deterministic import (
    BloomFilter,
    BloomFilterError,
    bit_indexes,
    estimate_false_positive_rate,
    optimal_bit_count,
    optimal_hash_count,
)


class TestSizing(unittest.TestCase):
    def test_optimal_bit_count_matches_formula(self) -> None:
        self.assertEqual(optimal_bit_count(1000, 0.01), 9586)
        expected = math.ceil(-500 * math.log(0.001) / math.log(2) ** 2)
        self.assertEqual(optimal_bit_count(500, 0.001), expected)

    def test_optimal_bit_count_is_at_least_one(self) -> None:
        self.assertEqual(optimal_bit_count(1, 0.99), 1)

    def test_optimal_bit_count_rejects_out_of_range_rate(self) -> None:
        for rate in (0, 1, 0.0, 1.0, -0.5, 1.5, float("nan")):
            with self.subTest(rate=rate), self.assertRaises(BloomFilterError):
                optimal_bit_count(10, rate)

    def test_optimal_bit_count_rejects_bad_types(self) -> None:
        with self.assertRaises(BloomFilterError):
            optimal_bit_count(10, "0.1")  # type: ignore[arg-type]
        with self.assertRaises(BloomFilterError):
            optimal_bit_count(10, True)  # type: ignore[arg-type]
        with self.assertRaises(BloomFilterError):
            optimal_bit_count(10.0, 0.1)  # type: ignore[arg-type]
        with self.assertRaises(BloomFilterError):
            optimal_bit_count(True, 0.1)  # type: ignore[arg-type]

    def test_optimal_bit_count_rejects_non_positive_capacity(self) -> None:
        for capacity in (0, -1):
            with self.subTest(capacity=capacity), self.assertRaises(BloomFilterError):
                optimal_bit_count(capacity, 0.1)

    def test_optimal_hash_count(self) -> None:
        self.assertEqual(optimal_hash_count(9586, 1000), 7)
        self.assertEqual(optimal_hash_count(1, 1000), 1)
        self.assertEqual(optimal_hash_count(100, 10), round(10 * math.log(2)))

    def test_optimal_hash_count_rejects_invalid(self) -> None:
        for bit_count, capacity in ((0, 1), (1, 0), (-5, 1), (True, 1), (1, 2.5)):
            with self.subTest(bit_count=bit_count, capacity=capacity):
                with self.assertRaises(BloomFilterError):
                    optimal_hash_count(bit_count, capacity)  # type: ignore[arg-type]


class TestFalsePositiveEstimate(unittest.TestCase):
    def test_empty_filter_has_zero_rate(self) -> None:
        self.assertEqual(estimate_false_positive_rate(100, 3, 0), 0.0)

    def test_matches_formula(self) -> None:
        expected = (1 - math.exp(-7 * 1000 / 9586)) ** 7
        self.assertEqual(estimate_false_positive_rate(9586, 7, 1000), expected)
        self.assertAlmostEqual(estimate_false_positive_rate(9586, 7, 1000), 0.01, places=3)

    def test_rate_grows_with_items(self) -> None:
        rates = [estimate_false_positive_rate(64, 3, n) for n in range(0, 50, 5)]
        self.assertEqual(rates, sorted(rates))
        self.assertLess(rates[-1], 1.0)

    def test_rejects_invalid(self) -> None:
        for args in ((0, 1, 1), (1, 0, 1), (1, 1, -1), (1.0, 1, 1), (1, 1, None)):
            with self.subTest(args=args), self.assertRaises(BloomFilterError):
                estimate_false_positive_rate(*args)  # type: ignore[arg-type]


class TestBitIndexes(unittest.TestCase):
    def test_uses_double_sha256(self) -> None:
        first = hashlib.sha256(b"apple").digest()
        second = hashlib.sha256(first).digest()
        h1 = int.from_bytes(first, "big")
        h2 = int.from_bytes(second, "big")
        expected = tuple((h1 + i * h2) % 1000 for i in range(4))
        self.assertEqual(bit_indexes("apple", 1000, 4), expected)

    def test_known_values(self) -> None:
        self.assertEqual(bit_indexes("apple", 100, 5), (27, 25, 23, 21, 19))
        self.assertEqual(bit_indexes(b"", 8, 3), (5, 3, 1))

    def test_str_and_bytes_like_are_equivalent(self) -> None:
        expected = bit_indexes("héllo", 257, 6)
        encoded = "héllo".encode("utf-8")
        self.assertEqual(bit_indexes(encoded, 257, 6), expected)
        self.assertEqual(bit_indexes(bytearray(encoded), 257, 6), expected)
        self.assertEqual(bit_indexes(memoryview(encoded), 257, 6), expected)

    def test_indexes_within_range(self) -> None:
        for item in ("a", "b", "c", ""):
            indexes = bit_indexes(item, 13, 10)
            self.assertEqual(len(indexes), 10)
            self.assertTrue(all(0 <= index < 13 for index in indexes))

    def test_single_bit_array(self) -> None:
        self.assertEqual(bit_indexes("anything", 1, 3), (0, 0, 0))

    def test_rejects_invalid(self) -> None:
        with self.assertRaises(BloomFilterError):
            bit_indexes(123, 10, 1)  # type: ignore[arg-type]
        with self.assertRaises(BloomFilterError):
            bit_indexes(None, 10, 1)  # type: ignore[arg-type]
        with self.assertRaises(BloomFilterError):
            bit_indexes("a", 0, 1)
        with self.assertRaises(BloomFilterError):
            bit_indexes("a", 10, 0)


class TestBloomFilter(unittest.TestCase):
    def test_new_filter_is_empty(self) -> None:
        bloom = BloomFilter(20, 3)
        self.assertEqual(bloom.bit_count, 20)
        self.assertEqual(bloom.hash_count, 3)
        self.assertEqual(bloom.item_count, 0)
        self.assertEqual(bloom.bits_set(), 0)
        self.assertEqual(bloom.false_positive_rate(), 0.0)
        self.assertFalse(bloom.might_contain("a"))

    def test_exact_byte_sizing(self) -> None:
        for bit_count, byte_count in ((1, 1), (7, 1), (8, 1), (9, 2), (16, 2), (17, 3)):
            with self.subTest(bit_count=bit_count):
                self.assertEqual(len(BloomFilter(bit_count, 1).to_bytes()), byte_count)

    def test_padding_bits_stay_zero(self) -> None:
        bloom = BloomFilter(9, 4)
        bloom.update(f"item-{i}" for i in range(50))
        self.assertEqual(bloom.to_bytes()[1] & 0xFE, 0)
        self.assertLessEqual(bloom.bits_set(), 9)

    def test_added_items_are_always_found(self) -> None:
        bloom = BloomFilter.for_capacity(200, 0.01)
        items = [f"user-{i}" for i in range(200)]
        bloom.update(items)
        for item in items:
            self.assertIn(item, bloom)
        self.assertEqual(bloom.item_count, 200)

    def test_known_bit_pattern(self) -> None:
        bloom = BloomFilter(20, 3)
        bloom.update(["a", "b"])
        self.assertEqual(bloom.to_bytes().hex(), "e80008")
        self.assertEqual(bloom.bits_set(), 5)

    def test_deterministic_across_instances(self) -> None:
        first = BloomFilter(128, 5)
        second = BloomFilter(128, 5)
        first.update(["x", "y", "z"])
        second.update(["z", "y", "x"])
        self.assertEqual(first.to_bytes(), second.to_bytes())

    def test_add_sets_expected_bits(self) -> None:
        bloom = BloomFilter(64, 4)
        bloom.add(b"payload")
        data = bloom.to_bytes()
        for index in bit_indexes(b"payload", 64, 4):
            self.assertTrue(data[index // 8] & (1 << (index % 8)))
        self.assertEqual(bloom.bits_set(), len(set(bit_indexes(b"payload", 64, 4))))

    def test_observed_false_positive_rate_is_reasonable(self) -> None:
        bloom = BloomFilter.for_capacity(1000, 0.01)
        bloom.update(f"in-{i}" for i in range(1000))
        false_positives = sum(f"out-{i}" in bloom for i in range(10000))
        self.assertLess(false_positives / 10000, 0.03)
        self.assertAlmostEqual(bloom.false_positive_rate(), 0.01, places=3)

    def test_for_capacity_sizing(self) -> None:
        bloom = BloomFilter.for_capacity(1000, 0.01)
        self.assertEqual(bloom.bit_count, 9586)
        self.assertEqual(bloom.hash_count, 7)
        self.assertEqual(len(bloom.to_bytes()), 1199)

    def test_duplicate_adds_count_but_do_not_change_bits(self) -> None:
        bloom = BloomFilter(32, 3)
        bloom.add("dup")
        snapshot = bloom.to_bytes()
        bloom.add("dup")
        self.assertEqual(bloom.to_bytes(), snapshot)
        self.assertEqual(bloom.item_count, 2)

    def test_saturated_single_bit_filter(self) -> None:
        bloom = BloomFilter(1, 1)
        bloom.add("a")
        self.assertIn("never-added", bloom)
        self.assertEqual(bloom.false_positive_rate(), 1 - math.exp(-1))

    def test_to_bytes_returns_copy(self) -> None:
        bloom = BloomFilter(8, 1)
        data = bloom.to_bytes()
        bloom.add("a")
        self.assertEqual(data, b"\x00")

    def test_constructor_rejects_invalid(self) -> None:
        for args in ((0, 1), (1, 0), (-1, 1), (8.0, 1), (8, True), ("8", 1)):
            with self.subTest(args=args), self.assertRaises(BloomFilterError):
                BloomFilter(*args)  # type: ignore[arg-type]

    def test_for_capacity_rejects_invalid(self) -> None:
        with self.assertRaises(BloomFilterError):
            BloomFilter.for_capacity(0, 0.01)
        with self.assertRaises(BloomFilterError):
            BloomFilter.for_capacity(10, 1.0)

    def test_rejects_non_bytes_items(self) -> None:
        bloom = BloomFilter(16, 2)
        with self.assertRaises(BloomFilterError):
            bloom.add(42)  # type: ignore[arg-type]
        with self.assertRaises(BloomFilterError):
            bloom.update(["ok", 3.5])  # type: ignore[list-item]
        with self.assertRaises(BloomFilterError):
            _ = 7 in bloom
        self.assertEqual(bloom.item_count, 1)

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(BloomFilterError, ValueError))


if __name__ == "__main__":
    unittest.main()
