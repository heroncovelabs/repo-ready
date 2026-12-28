import unittest

from repo_ready.d28b_rate_window_113 import (
    FixedWindowConfig,
    FixedWindowState,
    TokenBucketConfig,
    TokenBucketState,
    evaluate_fixed_window,
    evaluate_fixed_window_events,
    evaluate_token_bucket,
    evaluate_token_bucket_events,
)

NAN = float("nan")
INF = float("inf")


class TestTokenBucket(unittest.TestCase):
    cfg = TokenBucketConfig(capacity=5, refill_per_s=1)

    def test_allow_and_consume(self) -> None:
        d = evaluate_token_bucket(self.cfg, TokenBucketState(5, 0), 0)
        self.assertTrue(d.allowed)
        self.assertEqual(d.remaining, 4)
        self.assertEqual(d.state, TokenBucketState(4, 0))

    def test_deny_with_retry(self) -> None:
        d = evaluate_token_bucket(self.cfg, TokenBucketState(0, 0), 0.5)
        self.assertFalse(d.allowed)
        self.assertEqual(d.retry_after_s, 0.5)
        self.assertEqual(d.state.tokens, 0.5)

    def test_refill_capped(self) -> None:
        d = evaluate_token_bucket(self.cfg, TokenBucketState(0, 0), 1000)
        self.assertEqual(d.remaining, 4)

    def test_exact_boundary(self) -> None:
        d = evaluate_token_bucket(self.cfg, TokenBucketState(0, 0), 1)
        self.assertTrue(d.allowed)
        self.assertEqual(d.remaining, 0)

    def test_events_sorted_and_empty(self) -> None:
        res, st = evaluate_token_bucket_events(
            TokenBucketConfig(1, 1), TokenBucketState(1, 0), [1.5, 0, 0.2]
        )
        self.assertEqual(res, [True, False, True])
        self.assertEqual(st.updated_at, 1.5)
        res, st = evaluate_token_bucket_events(self.cfg, TokenBucketState(1, 0), [])
        self.assertEqual((res, st), ([], TokenBucketState(1, 0)))

    def test_invalid(self) -> None:
        s = TokenBucketState(1, 0)
        for bad in (
            lambda: TokenBucketConfig(0, 1),
            lambda: TokenBucketConfig(True, 1),
            lambda: TokenBucketConfig(1, NAN),
            lambda: TokenBucketConfig(1, "1"),
            lambda: TokenBucketState(-1, 0),
            lambda: TokenBucketState(1, INF),
            lambda: evaluate_token_bucket(self.cfg, s, -1),
            lambda: evaluate_token_bucket(self.cfg, s, None),
            lambda: evaluate_token_bucket(self.cfg, s, 0, 0),
            lambda: evaluate_token_bucket(self.cfg, s, 0, 6),
            lambda: evaluate_token_bucket(self.cfg, TokenBucketState(9, 0), 0),
            lambda: evaluate_token_bucket(self.cfg, None, 0),
            lambda: evaluate_token_bucket(None, s, 0),
            lambda: evaluate_token_bucket_events(self.cfg, s, [0, NAN]),
        ):
            with self.assertRaises(ValueError):
                bad()


class TestFixedWindow(unittest.TestCase):
    cfg = FixedWindowConfig(limit=2, window_s=10)

    def test_allow_until_limit(self) -> None:
        res, st = evaluate_fixed_window_events(
            self.cfg, FixedWindowState(0, 0), [1, 2, 3]
        )
        self.assertEqual(res, [True, True, False])
        self.assertEqual(st, FixedWindowState(0, 2))

    def test_deny_retry_after(self) -> None:
        d = evaluate_fixed_window(self.cfg, FixedWindowState(0, 2), 4)
        self.assertFalse(d.allowed)
        self.assertEqual(d.retry_after_s, 6)
        self.assertEqual(d.remaining, 0)

    def test_window_boundary_rolls(self) -> None:
        d = evaluate_fixed_window(self.cfg, FixedWindowState(0, 2), 10)
        self.assertTrue(d.allowed)
        self.assertEqual(d.state, FixedWindowState(10, 1))
        d = evaluate_fixed_window(self.cfg, FixedWindowState(0, 2), 35)
        self.assertEqual(d.state, FixedWindowState(30, 1))

    def test_just_before_boundary(self) -> None:
        d = evaluate_fixed_window(self.cfg, FixedWindowState(0, 2), 9.999)
        self.assertFalse(d.allowed)

    def test_order_independent_of_input_order(self) -> None:
        a = evaluate_fixed_window_events(self.cfg, FixedWindowState(0, 0), [12, 1, 2, 3])
        b = evaluate_fixed_window_events(self.cfg, FixedWindowState(0, 0), [1, 2, 3, 12])
        self.assertEqual(a, b)

    def test_empty(self) -> None:
        self.assertEqual(
            evaluate_fixed_window_events(self.cfg, FixedWindowState(0, 1), []),
            ([], FixedWindowState(0, 1)),
        )

    def test_invalid(self) -> None:
        s = FixedWindowState(0, 0)
        for bad in (
            lambda: FixedWindowConfig(0, 1),
            lambda: FixedWindowConfig(1.5, 1),
            lambda: FixedWindowConfig(True, 1),
            lambda: FixedWindowConfig(1, 0),
            lambda: FixedWindowConfig(1, INF),
            lambda: FixedWindowState(0, -1),
            lambda: FixedWindowState(NAN, 0),
            lambda: FixedWindowState(0, 1.0),
            lambda: evaluate_fixed_window(self.cfg, s, -1),
            lambda: evaluate_fixed_window(self.cfg, s, "1"),
            lambda: evaluate_fixed_window(self.cfg, s, 0, 0),
            lambda: evaluate_fixed_window(self.cfg, s, 0, 3),
            lambda: evaluate_fixed_window(self.cfg, FixedWindowState(0, 3), 0),
            lambda: evaluate_fixed_window(self.cfg, s, 0, True),
            lambda: evaluate_fixed_window(self.cfg, None, 0),
            lambda: evaluate_fixed_window_events(self.cfg, s, [None]),
        ):
            with self.assertRaises(ValueError):
                bad()


if __name__ == "__main__":
    unittest.main()
