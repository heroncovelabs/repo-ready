import hashlib
import math
import unittest

from repo_ready.bloom_filter_deterministic_c23p1 import (
    BloomFilter,
    BloomFilterError,
    optimal_num_bits,
    optimal_num_hashes,
)


class TestSizing(unittest.TestCase):
    def test_known_sizing(self) -> None:
        self.assertEqual(optimal_num_bits(1000, 0.01), 9586)
        self.assertEqual(optimal_num_hashes(1000, 9586), 7)

    def test_exact_bytes(self) -> None:
        f = BloomFilter(9, 2)
        self.assertEqual(f.num_bytes, 2)
        self.assertEqual(BloomFilter(8, 1).num_bytes, 1)

    def test_from_capacity(self) -> None:
        f = BloomFilter.from_capacity(1000, 0.01)
        self.assertEqual((f.num_bits, f.num_hashes), (9586, 7))

    def test_min_one_hash(self) -> None:
        self.assertEqual(optimal_num_hashes(1000, 1), 1)

    def test_invalid(self) -> None:
        for args in [(0, 0.1), (-1, 0.1), (1, 0.0), (1, 1.0), (1, "x"), (True, 0.1), (1.5, 0.1)]:
            with self.assertRaises(BloomFilterError):
                optimal_num_bits(*args)  # type: ignore[arg-type]
        with self.assertRaises(BloomFilterError):
            optimal_num_hashes(0, 5)
        for args in [(0, 1), (1, 0), (True, 1), (8, 1.0)]:
            with self.assertRaises(BloomFilterError):
                BloomFilter(*args)  # type: ignore[arg-type]


class TestBehaviour(unittest.TestCase):
    def test_no_false_negatives(self) -> None:
        f = BloomFilter.from_capacity(200, 0.01)
        items = [f"item-{i}" for i in range(200)]
        f.update(items)
        self.assertTrue(all(i in f for i in items))
        self.assertEqual(len(f), 200)

    def test_empty_contains_nothing(self) -> None:
        f = BloomFilter(64, 3)
        self.assertFalse(f.might_contain("a"))
        self.assertEqual(f.set_bit_count(), 0)
        self.assertEqual(f.estimated_false_positive_rate(), 0.0)

    def test_positions_match_spec(self) -> None:
        f = BloomFilter(1000, 3)
        d1 = hashlib.sha256(b"abc").digest()
        h1 = int.from_bytes(d1, "big")
        h2 = int.from_bytes(hashlib.sha256(d1).digest(), "big") | 1
        self.assertEqual(f.positions("abc"), tuple((h1 + i * h2) % 1000 for i in range(3)))
        self.assertEqual(f.positions("abc"), f.positions(b"abc"))
        self.assertTrue(all(0 <= p < 1000 for p in f.positions("abc")))

    def test_deterministic_serialization(self) -> None:
        a, b = BloomFilter(128, 4), BloomFilter(128, 4)
        a.update(["x", "y", b"z"])
        b.update(["x", "y", b"z"])
        self.assertEqual(a.to_bytes(), b.to_bytes())
        self.assertEqual(len(a.to_bytes()), 16)

    def test_duplicate_add_same_bits(self) -> None:
        f = BloomFilter(128, 4)
        f.add("x")
        bits = f.to_bytes()
        f.add("x")
        self.assertEqual(f.to_bytes(), bits)
        self.assertEqual(f.count, 2)

    def test_single_bit_filter(self) -> None:
        f = BloomFilter(1, 1)
        f.add("a")
        self.assertTrue(f.might_contain("anything"))

    def test_estimate(self) -> None:
        f = BloomFilter(9586, 7)
        expected = (1 - math.exp(-7 * 1000 / 9586)) ** 7
        self.assertAlmostEqual(f.estimated_false_positive_rate(1000), expected)
        self.assertAlmostEqual(expected, 0.01, places=3)
        f.add("a")
        self.assertAlmostEqual(
            f.estimated_false_positive_rate(), (1 - math.exp(-7 / 9586)) ** 7
        )
        with self.assertRaises(BloomFilterError):
            f.estimated_false_positive_rate(-1)

    def test_bad_items(self) -> None:
        f = BloomFilter(64, 2)
        for bad in (1, None, 1.5):
            with self.assertRaises(BloomFilterError):
                f.add(bad)  # type: ignore[arg-type]
            with self.assertRaises(BloomFilterError):
                _ = bad in f
        with self.assertRaises(BloomFilterError):
            f.update("abc")
        self.assertEqual(f.count, 0)

    def test_unicode(self) -> None:
        f = BloomFilter(256, 3)
        f.add("héllo")
        self.assertIn("héllo".encode("utf-8"), f)


if __name__ == "__main__":
    unittest.main()
