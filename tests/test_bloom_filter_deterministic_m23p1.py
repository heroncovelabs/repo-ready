import hashlib
import math
import unittest

from repo_ready.bloom_filter_deterministic_m23p1 import (
    BloomFilter,
    bit_positions,
    estimate_false_positive_rate,
    optimal_parameters,
)


class TestOptimalParameters(unittest.TestCase):
    def test_known_values(self) -> None:
        self.assertEqual(optimal_parameters(1000, 0.01), (9586, 7))
        self.assertEqual(optimal_parameters(1, 0.5), (2, 1))

    def test_matches_formula(self) -> None:
        for capacity, rate in [(10, 0.1), (250, 0.001), (5000, 0.02)]:
            with self.subTest(capacity=capacity, rate=rate):
                num_bits, num_hashes = optimal_parameters(capacity, rate)
                expected_bits = math.ceil(-capacity * math.log(rate) / math.log(2) ** 2)
                self.assertEqual(num_bits, expected_bits)
                self.assertEqual(num_hashes, max(1, round(num_bits / capacity * math.log(2))))

    def test_hash_count_never_below_one(self) -> None:
        self.assertEqual(optimal_parameters(1, 0.99)[1], 1)

    def test_invalid_capacity(self) -> None:
        for bad in (0, -5):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                optimal_parameters(bad, 0.01)
        for bad in (1.5, "10", True, None):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                optimal_parameters(bad, 0.01)  # type: ignore[arg-type]

    def test_invalid_error_rate(self) -> None:
        for bad in (0, 0.0, 1, 1.0, -0.1, 1.5, float("nan")):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                optimal_parameters(100, bad)
        for bad in ("0.1", None, False):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                optimal_parameters(100, bad)  # type: ignore[arg-type]


class TestEstimateFalsePositiveRate(unittest.TestCase):
    def test_empty_filter_is_zero(self) -> None:
        self.assertEqual(estimate_false_positive_rate(100, 3, 0), 0.0)

    def test_formula(self) -> None:
        expected = (1.0 - math.exp(-7 * 1000 / 9586)) ** 7
        self.assertAlmostEqual(estimate_false_positive_rate(9586, 7, 1000), expected, places=15)
        self.assertAlmostEqual(estimate_false_positive_rate(9586, 7, 1000), 0.01, delta=0.0005)

    def test_monotonic_in_items(self) -> None:
        rates = [estimate_false_positive_rate(64, 2, n) for n in range(0, 50, 5)]
        self.assertEqual(rates, sorted(rates))
        self.assertLess(rates[-1], 1.0)

    def test_invalid_arguments(self) -> None:
        with self.assertRaises(ValueError):
            estimate_false_positive_rate(0, 1, 0)
        with self.assertRaises(ValueError):
            estimate_false_positive_rate(10, 0, 0)
        with self.assertRaises(ValueError):
            estimate_false_positive_rate(10, 1, -1)
        with self.assertRaises(TypeError):
            estimate_false_positive_rate(10, 1, 2.0)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            estimate_false_positive_rate(True, 1, 0)  # type: ignore[arg-type]


class TestBitPositions(unittest.TestCase):
    def test_double_sha256_scheme(self) -> None:
        first = hashlib.sha256(b"apple").digest()
        h1 = int.from_bytes(first, "big")
        h2 = int.from_bytes(hashlib.sha256(first).digest(), "big")
        expected = tuple((h1 + i * h2) % 1000 for i in range(5))
        self.assertEqual(bit_positions(b"apple", 1000, 5), expected)

    def test_str_is_utf8_encoded(self) -> None:
        self.assertEqual(bit_positions("café", 97, 4), bit_positions("café".encode(), 97, 4))

    def test_deterministic_and_in_range(self) -> None:
        positions = bit_positions("item-42", 13, 20)
        self.assertEqual(positions, bit_positions("item-42", 13, 20))
        self.assertEqual(len(positions), 20)
        self.assertTrue(all(0 <= p < 13 for p in positions))

    def test_empty_item_allowed(self) -> None:
        self.assertEqual(len(bit_positions(b"", 8, 3)), 3)

    def test_single_bit(self) -> None:
        self.assertEqual(bit_positions("x", 1, 3), (0, 0, 0))

    def test_invalid_item_type(self) -> None:
        for bad in (42, None, bytearray(b"a"), ["a"]):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                bit_positions(bad, 10, 2)  # type: ignore[arg-type]

    def test_invalid_sizes(self) -> None:
        with self.assertRaises(ValueError):
            bit_positions("a", 0, 1)
        with self.assertRaises(ValueError):
            bit_positions("a", 10, 0)
        with self.assertRaises(TypeError):
            bit_positions("a", 10.0, 1)  # type: ignore[arg-type]


class TestBloomFilter(unittest.TestCase):
    def test_exact_bit_array_sizing(self) -> None:
        for num_bits, expected_bytes in [(1, 1), (8, 1), (9, 2), (16, 2), (9586, 1199)]:
            with self.subTest(num_bits=num_bits):
                bloom = BloomFilter(num_bits, 3)
                self.assertEqual(bloom.num_bits, num_bits)
                self.assertEqual(len(bloom.to_bytes()), expected_bytes)
                self.assertEqual(bloom.bit_count(), 0)

    def test_padding_bits_never_set(self) -> None:
        bloom = BloomFilter(9, 4)
        for i in range(200):
            bloom.add(f"item-{i}")
        self.assertEqual(bloom.bit_count(), 9)
        self.assertEqual(bloom.to_bytes(), b"\xff\x01")

    def test_add_and_membership(self) -> None:
        bloom = BloomFilter.for_capacity(100, 0.01)
        words = [f"word-{i}" for i in range(100)]
        for word in words:
            bloom.add(word)
        for word in words:
            with self.subTest(word=word):
                self.assertTrue(bloom.might_contain(word))
                self.assertIn(word, bloom)
        self.assertEqual(bloom.num_items, 100)

    def test_empty_filter_contains_nothing(self) -> None:
        bloom = BloomFilter(64, 3)
        self.assertFalse(bloom.might_contain("anything"))
        self.assertNotIn(b"", bloom)
        self.assertEqual(bloom.false_positive_rate(), 0.0)

    def test_sets_expected_bits(self) -> None:
        bloom = BloomFilter(50, 4)
        bloom.add("hello")
        positions = set(bit_positions("hello", 50, 4))
        data = bloom.to_bytes()
        set_bits = {i for i in range(50) if data[i // 8] >> (i % 8) & 1}
        self.assertEqual(set_bits, positions)
        self.assertEqual(bloom.bit_count(), len(positions))

    def test_str_and_bytes_are_equivalent(self) -> None:
        bloom = BloomFilter(128, 3)
        bloom.add("naïve")
        self.assertIn("naïve".encode(), bloom)

    def test_deterministic_across_instances(self) -> None:
        first = BloomFilter.for_capacity(50, 0.05)
        second = BloomFilter.for_capacity(50, 0.05)
        for i in range(50):
            first.add(f"k{i}")
        for i in reversed(range(50)):
            second.add(f"k{i}")
        self.assertEqual(first.to_bytes(), second.to_bytes())

    def test_observed_false_positive_rate_near_target(self) -> None:
        bloom = BloomFilter.for_capacity(1000, 0.01)
        for i in range(1000):
            bloom.add(f"member-{i}")
        false_positives = sum(f"outsider-{i}" in bloom for i in range(10000))
        self.assertLess(false_positives / 10000, 0.02)

    def test_false_positive_rate_tracks_adds(self) -> None:
        bloom = BloomFilter(9586, 7)
        for i in range(1000):
            bloom.add(str(i))
        self.assertEqual(bloom.false_positive_rate(), estimate_false_positive_rate(9586, 7, 1000))

    def test_duplicates_count_as_adds(self) -> None:
        bloom = BloomFilter(64, 2)
        bloom.add("dup")
        snapshot = bloom.to_bytes()
        bloom.add("dup")
        self.assertEqual(bloom.to_bytes(), snapshot)
        self.assertEqual(bloom.num_items, 2)

    def test_to_bytes_is_a_copy(self) -> None:
        bloom = BloomFilter(16, 1)
        snapshot = bloom.to_bytes()
        bloom.add("a")
        self.assertEqual(snapshot, b"\x00\x00")

    def test_for_capacity_uses_optimal_parameters(self) -> None:
        bloom = BloomFilter.for_capacity(1000, 0.01)
        self.assertEqual((bloom.num_bits, bloom.num_hashes), (9586, 7))

    def test_invalid_constructor_arguments(self) -> None:
        for args in [(0, 1), (8, 0), (-1, 1)]:
            with self.subTest(args=args), self.assertRaises(ValueError):
                BloomFilter(*args)
        for args in [(8.0, 1), (8, "2"), (True, 1), (8, None)]:
            with self.subTest(args=args), self.assertRaises(TypeError):
                BloomFilter(*args)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            BloomFilter.for_capacity(0, 0.01)
        with self.assertRaises(ValueError):
            BloomFilter.for_capacity(10, 1.0)

    def test_invalid_item_types(self) -> None:
        bloom = BloomFilter(32, 2)
        for bad in (1, None, 3.5):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    bloom.add(bad)  # type: ignore[arg-type]
                with self.assertRaises(TypeError):
                    bloom.might_contain(bad)  # type: ignore[arg-type]
                with self.assertRaises(TypeError):
                    _ = bad in bloom
        self.assertEqual(bloom.num_items, 0)
        self.assertEqual(bloom.bit_count(), 0)


if __name__ == "__main__":
    unittest.main()
