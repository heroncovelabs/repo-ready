"""Deterministic tests for the double SHA-256 Bloom filter."""

from __future__ import annotations

import hashlib
import math
import unittest

from repo_ready.bloom_filter_deterministic_n23p1 import (
    BloomFilter,
    BloomFilterError,
    optimal_bit_count,
    optimal_hash_count,
)


class SizingTests(unittest.TestCase):
    def test_exact_bit_count(self) -> None:
        self.assertEqual(optimal_bit_count(1000, 0.01), 9586)
        self.assertEqual(optimal_bit_count(100, 0.001), 1438)

    def test_hash_count(self) -> None:
        self.assertEqual(optimal_hash_count(1000, 9586), 7)
        self.assertEqual(optimal_hash_count(1000, 1), 1)

    def test_filter_uses_sizing(self) -> None:
        bf = BloomFilter(1000, 0.01)
        self.assertEqual((bf.bit_count, bf.hash_count), (9586, 7))
        self.assertEqual(len(bf.to_bytes()), (9586 + 7) // 8)

    def test_invalid_parameters(self) -> None:
        for n in (0, -1, 1.5, True, "3"):
            with self.assertRaises(BloomFilterError):
                BloomFilter(n)  # type: ignore[arg-type]
        for p in (0, 1, -0.1, 1.5, float("nan"), True, "x"):
            with self.assertRaises(BloomFilterError):
                BloomFilter(10, p)  # type: ignore[arg-type]
        with self.assertRaises(BloomFilterError):
            optimal_hash_count(10, 0)


class MembershipTests(unittest.TestCase):
    def test_no_false_negatives(self) -> None:
        bf = BloomFilter(200, 0.01)
        items = [f"item-{i}" for i in range(200)]
        bf.update(items)
        for item in items:
            self.assertTrue(bf.might_contain(item))
            self.assertIn(item, bf)
        self.assertEqual(bf.added_count, 200)

    def test_empty_filter_contains_nothing(self) -> None:
        bf = BloomFilter(10)
        self.assertFalse(bf.might_contain("a"))
        self.assertEqual(bf.set_bit_count(), 0)
        self.assertEqual(bf.estimated_false_positive_rate(), 0.0)

    def test_str_and_bytes_equivalent(self) -> None:
        bf = BloomFilter(10)
        bf.add("héllo")
        self.assertTrue(bf.might_contain("héllo".encode("utf-8")))

    def test_empty_item_allowed(self) -> None:
        bf = BloomFilter(10)
        bf.add("")
        self.assertTrue(bf.might_contain(b""))

    def test_invalid_item(self) -> None:
        bf = BloomFilter(10)
        for bad in (1, None, 1.5, ["a"]):
            with self.assertRaises(BloomFilterError):
                bf.add(bad)  # type: ignore[arg-type]
            with self.assertRaises(BloomFilterError):
                bf.might_contain(bad)  # type: ignore[arg-type]

    def test_duplicates_do_not_change_bits(self) -> None:
        bf = BloomFilter(10)
        bf.add("x")
        before = bf.to_bytes()
        bf.add("x")
        self.assertEqual(bf.to_bytes(), before)
        self.assertEqual(bf.added_count, 2)

    def test_tiny_filter(self) -> None:
        bf = BloomFilter(1, 0.9)
        bf.add("a")
        self.assertTrue(bf.might_contain("a"))


class DeterminismTests(unittest.TestCase):
    def test_indexes_match_double_sha256(self) -> None:
        bf = BloomFilter(100, 0.01)
        d1 = hashlib.sha256(b"abc").digest()
        d2 = hashlib.sha256(d1).digest()
        h1 = int.from_bytes(d1[:8], "big")
        h2 = int.from_bytes(d2[:8], "big") | 1
        expected = [(h1 + i * h2) % bf.bit_count for i in range(bf.hash_count)]
        self.assertEqual(bf._indexes("abc"), expected)

    def test_same_input_same_bits(self) -> None:
        a, b = BloomFilter(50), BloomFilter(50)
        for bf in (a, b):
            bf.update(["x", "y", b"z"])
        self.assertEqual(a.to_bytes(), b.to_bytes())

    def test_order_independent(self) -> None:
        a, b = BloomFilter(50), BloomFilter(50)
        a.update(["x", "y", "z"])
        b.update(["z", "y", "x"])
        self.assertEqual(a.to_bytes(), b.to_bytes())

    def test_indexes_in_range(self) -> None:
        bf = BloomFilter(5, 0.5)
        for i in range(100):
            for idx in bf._indexes(str(i)):
                self.assertTrue(0 <= idx < bf.bit_count)


class EstimateTests(unittest.TestCase):
    def test_estimate_formula(self) -> None:
        bf = BloomFilter(1000, 0.01)
        bf.update(str(i) for i in range(1000))
        k, m = bf.hash_count, bf.bit_count
        expected = (1 - math.exp(-k * 1000 / m)) ** k
        self.assertAlmostEqual(bf.estimated_false_positive_rate(), expected)
        self.assertLess(bf.estimated_false_positive_rate(), 0.011)

    def test_estimate_grows(self) -> None:
        bf = BloomFilter(100)
        prev = bf.estimated_false_positive_rate()
        for i in range(100):
            bf.add(i.to_bytes(2, "big"))
            cur = bf.estimated_false_positive_rate()
            self.assertGreaterEqual(cur, prev)
            prev = cur

    def test_observed_rate_is_reasonable(self) -> None:
        bf = BloomFilter(500, 0.05)
        bf.update(f"in-{i}" for i in range(500))
        hits = sum(bf.might_contain(f"out-{i}") for i in range(2000))
        self.assertLess(hits / 2000, 0.10)


if __name__ == "__main__":
    unittest.main()
