import math
import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d28b_rate_window_103 import (
    TokenBucketState,
    WindowState,
    evaluate_fixed_window,
    evaluate_token_bucket,
    replay_fixed_window,
    replay_token_bucket,
)


def bucket(tokens: float = 2.0) -> TokenBucketState:
    return TokenBucketState(capacity=5.0, refill_per_s=1.0, tokens=tokens, updated_at=10.0)


def window(count: int = 0) -> WindowState:
    return WindowState(limit=3, window_s=10.0, window_start=100.0, count=count)


class TestTokenBucket(unittest.TestCase):
    def test_allow_and_consume(self) -> None:
        d = evaluate_token_bucket(bucket(), now=10.0)
        self.assertTrue(d.allowed)
        self.assertEqual(d.state.tokens, 1.0)
        self.assertEqual(d.retry_after_s, 0.0)

    def test_refill_capped(self) -> None:
        d = evaluate_token_bucket(bucket(), now=1000.0, cost=5)
        self.assertTrue(d.allowed)
        self.assertEqual(d.state.tokens, 0.0)

    def test_deny_with_retry(self) -> None:
        d = evaluate_token_bucket(bucket(0.0), now=10.0, cost=2)
        self.assertFalse(d.allowed)
        self.assertEqual(d.retry_after_s, 2.0)
        self.assertEqual(d.state.tokens, 0.0)

    def test_no_refill_infinite_retry(self) -> None:
        s = TokenBucketState(5, 0, 0, 0)
        self.assertEqual(evaluate_token_bucket(s, now=1).retry_after_s, math.inf)

    def test_invalid(self) -> None:
        with self.assertRaises(ValueError):
            evaluate_token_bucket(bucket(), now=9.0)
        with self.assertRaises(ValueError):
            evaluate_token_bucket(bucket(), now=11.0, cost=6)
        with self.assertRaises(ValueError):
            evaluate_token_bucket(bucket(), now=11.0, cost=0)
        with self.assertRaises(ValueError):
            evaluate_token_bucket(bucket(), now=math.nan)
        with self.assertRaises(ValueError):
            evaluate_token_bucket(bucket(), now=-0.004)
        with self.assertRaises(TypeError):
            evaluate_token_bucket(bucket(), now="1")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            evaluate_token_bucket(bucket(), now=True)
        with self.assertRaises(TypeError):
            evaluate_token_bucket(None, now=1)  # type: ignore[arg-type]

    def test_state_validation(self) -> None:
        for args in ((0, 1, 0, 0), (5, -1, 0, 0), (5, 1, 6, 0), (5, 1, -1, 0), (5, 1, 1, -1)):
            with self.subTest(args=args), self.assertRaises(ValueError):
                TokenBucketState(*args)

    def test_frozen(self) -> None:
        with self.assertRaises(FrozenInstanceError):
            bucket().tokens = 1.0  # type: ignore[misc]

    def test_replay_sorted_and_empty(self) -> None:
        self.assertEqual(replay_token_bucket(bucket(), []), [])
        s = TokenBucketState(2, 0, 2, 0)
        r = replay_token_bucket(s, [3, 1, 2])
        self.assertEqual([d.allowed for d in r], [True, True, False])
        with self.assertRaises(ValueError):
            replay_token_bucket(s, [1, -1])


class TestFixedWindow(unittest.TestCase):
    def test_counts_and_denies(self) -> None:
        s = window()
        results = []
        for t in (100, 101, 102, 103):
            d = evaluate_fixed_window(s, now=t)
            results.append(d.allowed)
            s = d.state
        self.assertEqual(results, [True, True, True, False])

    def test_retry_after(self) -> None:
        d = evaluate_fixed_window(window(3), now=104.0)
        self.assertFalse(d.allowed)
        self.assertEqual(d.retry_after_s, 6.0)

    def test_boundary_rolls_over(self) -> None:
        d = evaluate_fixed_window(window(3), now=110.0)
        self.assertTrue(d.allowed)
        self.assertEqual(d.state.window_start, 110.0)
        self.assertEqual(d.state.count, 1)
        d = evaluate_fixed_window(window(3), now=137.0)
        self.assertEqual(d.state.window_start, 130.0)

    def test_just_before_boundary(self) -> None:
        self.assertFalse(evaluate_fixed_window(window(3), now=109.999).allowed)

    def test_invalid(self) -> None:
        with self.assertRaises(ValueError):
            evaluate_fixed_window(window(), now=99.0)
        with self.assertRaises(ValueError):
            evaluate_fixed_window(window(), now=100.0, cost=4)
        with self.assertRaises(ValueError):
            evaluate_fixed_window(window(), now=100.0, cost=0)
        with self.assertRaises(TypeError):
            evaluate_fixed_window(window(), now=100.0, cost=1.5)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            evaluate_fixed_window(window(), now=math.inf)

    def test_state_validation(self) -> None:
        for args in ((0, 1, 0, 0), (3, 0, 0, 0), (3, 1, 0, -1), (3, 1, 0, 4), (3, 1, -1, 0)):
            with self.subTest(args=args), self.assertRaises(ValueError):
                WindowState(*args)
        with self.assertRaises(TypeError):
            WindowState(3.0, 1, 0, 0)  # type: ignore[arg-type]

    def test_replay(self) -> None:
        self.assertEqual(replay_fixed_window(window(), []), [])
        r = replay_fixed_window(window(), [111, 100, 101, 102, 103])
        self.assertEqual([d.allowed for d in r], [True, True, True, False, True])


if __name__ == "__main__":
    unittest.main()
