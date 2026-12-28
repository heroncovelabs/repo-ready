import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d28b_rate_window_043 import (
    FixedWindowState,
    TokenBucketState,
    evaluate_fixed_window,
    evaluate_token_bucket,
    replay_fixed_window,
    replay_token_bucket,
)

TB = dict(capacity=2, refill_per_s=1)


class TestTokenBucket(unittest.TestCase):
    def test_first_request_full_bucket(self) -> None:
        r = evaluate_token_bucket(None, now=10, **TB)
        self.assertTrue(r.allowed)
        self.assertEqual(r.state, TokenBucketState(1.0, 10.0))

    def test_deny_and_retry_after(self) -> None:
        self.assertEqual(replay_token_bucket([0, 0, 0], **TB), [True, True, False])
        s = TokenBucketState(0.0, 0.0)
        r = evaluate_token_bucket(s, now=0, **TB)
        self.assertFalse(r.allowed)
        self.assertEqual(r.retry_after, 1.0)
        self.assertEqual(r.state, s)

    def test_refill_capped(self) -> None:
        r = evaluate_token_bucket(TokenBucketState(0.0, 0.0), now=100, **TB)
        self.assertEqual(r.state.tokens, 1.0)

    def test_boundary_exact_cost(self) -> None:
        r = evaluate_token_bucket(TokenBucketState(0.0, 0.0), now=1, **TB)
        self.assertTrue(r.allowed)

    def test_empty_replay(self) -> None:
        self.assertEqual(replay_token_bucket([], **TB), [])

    def test_invalid(self) -> None:
        s = TokenBucketState(1.0, 5.0)
        bad = [
            dict(now=4, **TB),
            dict(now=float("nan"), **TB),
            dict(now=True, **TB),
            dict(now="1", **TB),
            dict(now=-1, **TB),
            dict(now=6, capacity=0, refill_per_s=1),
            dict(now=6, capacity=2, refill_per_s=0),
            dict(now=6, cost=3, **TB),
            dict(now=6, cost=0, **TB),
        ]
        for kw in bad:
            with self.subTest(kw=kw), self.assertRaises(ValueError):
                evaluate_token_bucket(s, **kw)
        with self.assertRaises(ValueError):
            evaluate_token_bucket(TokenBucketState(3.0, 0.0), now=1, **TB)
        with self.assertRaises(ValueError):
            evaluate_token_bucket(object(), now=1, **TB)  # type: ignore[arg-type]

    def test_frozen(self) -> None:
        with self.assertRaises(FrozenInstanceError):
            TokenBucketState(1.0, 0.0).tokens = 2.0  # type: ignore[misc]


class TestFixedWindow(unittest.TestCase):
    FW = dict(limit=2, window_s=10)

    def test_replay(self) -> None:
        self.assertEqual(
            replay_fixed_window([0, 1, 2, 9.99, 10, 11, 12], **self.FW),
            [True, True, False, False, True, True, False],
        )

    def test_result_fields(self) -> None:
        r = evaluate_fixed_window(None, now=13, **self.FW)
        self.assertEqual(r.state, FixedWindowState(10.0, 1))
        self.assertEqual(r.remaining, 1)
        r = evaluate_fixed_window(FixedWindowState(10.0, 2), now=13, **self.FW)
        self.assertFalse(r.allowed)
        self.assertEqual(r.retry_after, 7.0)
        self.assertEqual(r.remaining, 0)

    def test_window_rollover(self) -> None:
        r = evaluate_fixed_window(FixedWindowState(0.0, 2), now=10, **self.FW)
        self.assertTrue(r.allowed)
        self.assertEqual(r.state, FixedWindowState(10.0, 1))

    def test_empty_replay(self) -> None:
        self.assertEqual(replay_fixed_window([], **self.FW), [])

    def test_invalid(self) -> None:
        s = FixedWindowState(10.0, 1)
        bad = [
            dict(now=9, **self.FW),
            dict(now=11, limit=0, window_s=10),
            dict(now=11, limit=1.5, window_s=10),
            dict(now=11, limit=True, window_s=10),
            dict(now=11, limit=2, window_s=0),
            dict(now=11, limit=2, window_s=float("inf")),
            dict(now=11, cost=3, **self.FW),
            dict(now=11, cost=0, **self.FW),
            dict(now=-1, **self.FW),
        ]
        for kw in bad:
            with self.subTest(kw=kw), self.assertRaises(ValueError):
                evaluate_fixed_window(s, **kw)
        with self.assertRaises(ValueError):
            evaluate_fixed_window(FixedWindowState(10.0, 5), now=11, **self.FW)
        with self.assertRaises(ValueError):
            evaluate_fixed_window(FixedWindowState(10.0, -1), now=11, **self.FW)


if __name__ == "__main__":
    unittest.main()
