import math
import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d28b_rate_window_183 import (
    evaluate_fixed_window,
    evaluate_token_bucket,
    evaluate_token_bucket_sequence,
)


def tb(**kw):
    base = dict(capacity=10, refill_per_s=1, tokens=5, updated_at=0, now=0)
    base.update(kw)
    return evaluate_token_bucket(**base)


def fw(**kw):
    base = dict(limit=3, window_s=60, window_start=0, count=0, now=0)
    base.update(kw)
    return evaluate_fixed_window(**base)


class TestTokenBucket(unittest.TestCase):
    def test_allow_and_deny(self):
        d = tb()
        self.assertTrue(d.allowed)
        self.assertEqual(d.tokens, 4.0)
        d = tb(tokens=0)
        self.assertFalse(d.allowed)
        self.assertEqual(d.retry_after_s, 1.0)

    def test_refill_caps_at_capacity(self):
        d = tb(now=100)
        self.assertEqual(d.tokens, 9.0)

    def test_exact_boundary(self):
        self.assertTrue(tb(tokens=0, now=1).allowed)

    def test_zero_refill(self):
        d = tb(tokens=0, refill_per_s=0, now=5)
        self.assertFalse(d.allowed)
        self.assertEqual(d.retry_after_s, math.inf)

    def test_invalid(self):
        for kw in (
            dict(capacity=0), dict(tokens=11), dict(tokens=-1), dict(now=-1, updated_at=-2) if False else dict(updated_at=5, now=1),
            dict(cost=0), dict(cost=11), dict(refill_per_s=-1),
            dict(now=math.nan), dict(capacity=math.inf),
        ):
            with self.subTest(kw=kw), self.assertRaises(ValueError):
                tb(**kw)
        for kw in (dict(capacity=True), dict(now="1"), dict(tokens=None)):
            with self.subTest(kw=kw), self.assertRaises(TypeError):
                tb(**kw)

    def test_sequence(self):
        res = evaluate_token_bucket_sequence(
            capacity=2, refill_per_s=1, timestamps=[0, 0, 0, 1]
        )
        self.assertEqual([r.allowed for r in res], [True, True, False, True])
        self.assertEqual(evaluate_token_bucket_sequence(capacity=1, refill_per_s=1, timestamps=[]), [])
        with self.assertRaises(ValueError):
            evaluate_token_bucket_sequence(capacity=2, refill_per_s=1, timestamps=[5, 1])

    def test_frozen(self):
        with self.assertRaises(FrozenInstanceError):
            tb().allowed = False  # type: ignore[misc]


class TestFixedWindow(unittest.TestCase):
    def test_counts_up_to_limit(self):
        d = fw(count=2, now=10)
        self.assertTrue(d.allowed)
        self.assertEqual((d.count, d.remaining), (3, 0))
        d = fw(count=3, now=10)
        self.assertFalse(d.allowed)
        self.assertEqual(d.retry_after_s, 50)

    def test_window_boundary_rolls(self):
        d = fw(count=3, now=59.999)
        self.assertFalse(d.allowed)
        d = fw(count=3, now=60)
        self.assertTrue(d.allowed)
        self.assertEqual((d.window_start, d.count), (60, 1))

    def test_skips_multiple_windows(self):
        d = fw(count=3, now=185)
        self.assertEqual(d.window_start, 180)
        self.assertTrue(d.allowed)

    def test_invalid(self):
        for kw in (
            dict(limit=0), dict(window_s=0), dict(count=-1), dict(count=4),
            dict(cost=0), dict(cost=4), dict(window_start=10, now=5),
            dict(now=math.inf),
        ):
            with self.subTest(kw=kw), self.assertRaises(ValueError):
                fw(**kw)
        for kw in (dict(limit=1.5), dict(count=True), dict(now=None)):
            with self.subTest(kw=kw), self.assertRaises(TypeError):
                fw(**kw)


if __name__ == "__main__":
    unittest.main()
