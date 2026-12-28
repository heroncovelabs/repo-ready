import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d28b_rate_window_033 import (
    FixedWindowState,
    TokenBucketState,
    evaluate_fixed_window,
    evaluate_token_bucket,
)


def bucket(**overrides):
    args = {
        "capacity": 10,
        "refill_rate": 2.0,
        "tokens": 4.0,
        "last_timestamp": 100.0,
        "now": 100.0,
        "requested": 1,
    }
    args.update(overrides)
    return evaluate_token_bucket(**args)


def window(**overrides):
    args = {
        "limit": 5,
        "window_seconds": 10.0,
        "window_start": 0.0,
        "count": 0,
        "now": 0.0,
        "requested": 1,
    }
    args.update(overrides)
    return evaluate_fixed_window(**args)


class TestTokenBucket(unittest.TestCase):
    def test_allowed_takes_tokens(self) -> None:
        state = bucket(tokens=4.0, requested=1)
        self.assertEqual(
            state,
            TokenBucketState(allowed=True, tokens=3.0, retry_after=0.0, timestamp=100.0),
        )

    def test_refill_over_elapsed_time(self) -> None:
        # 1.0 stored + 1.5 s * 2.0/s = 4.0 available, take 1 -> 3.0
        state = bucket(tokens=1.0, now=101.5, requested=1)
        self.assertTrue(state.allowed)
        self.assertEqual(state.tokens, 3.0)
        self.assertEqual(state.timestamp, 101.5)

    def test_refill_is_capped_at_capacity(self) -> None:
        # 9.0 + 100 s * 2.0 would exceed capacity 10; cap at 10, take 1 -> 9.0
        state = bucket(capacity=10, tokens=9.0, now=200.0, requested=1)
        self.assertEqual(state.tokens, 9.0)
        self.assertTrue(state.allowed)

    def test_denied_takes_nothing_and_reports_retry_after(self) -> None:
        # 0.5 stored, rate 2.0/s, need 3: short by 2.5 -> wait 1.25 s
        state = bucket(tokens=0.5, requested=3)
        self.assertFalse(state.allowed)
        self.assertEqual(state.tokens, 0.5)
        self.assertEqual(state.retry_after, 1.25)

    def test_exact_balance_is_allowed(self) -> None:
        state = bucket(tokens=2.0, requested=2)
        self.assertTrue(state.allowed)
        self.assertEqual(state.tokens, 0.0)
        self.assertEqual(state.retry_after, 0.0)

    def test_request_equal_to_capacity_from_full_bucket(self) -> None:
        state = bucket(capacity=5, tokens=5.0, requested=5)
        self.assertTrue(state.allowed)
        self.assertEqual(state.tokens, 0.0)

    def test_denied_when_empty(self) -> None:
        state = bucket(tokens=0.0, requested=1)
        self.assertFalse(state.allowed)
        self.assertEqual(state.retry_after, 0.5)

    def test_zero_elapsed_time_does_not_refill(self) -> None:
        state = bucket(tokens=0.0, now=100.0, requested=1)
        self.assertFalse(state.allowed)
        self.assertEqual(state.tokens, 0.0)

    def test_result_is_frozen(self) -> None:
        state = bucket()
        with self.assertRaises(FrozenInstanceError):
            state.allowed = False  # type: ignore[misc]

    def test_rejects_invalid_capacity(self) -> None:
        for value in (0, -1, 1.0, True, "10", None):
            with self.subTest(value=value), self.assertRaises(ValueError):
                bucket(capacity=value)

    def test_rejects_invalid_refill_rate(self) -> None:
        for value in (0, 0.0, -1.0, float("nan"), float("inf"), True, "2"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                bucket(refill_rate=value)

    def test_rejects_invalid_tokens(self) -> None:
        for value in (-0.1, 11.0, float("nan"), False, None):
            with self.subTest(value=value), self.assertRaises(ValueError):
                bucket(tokens=value)

    def test_rejects_time_going_backwards(self) -> None:
        with self.assertRaises(ValueError):
            bucket(last_timestamp=100.0, now=99.0)

    def test_rejects_non_finite_timestamps(self) -> None:
        for value in (float("nan"), float("inf")):
            with self.subTest(value=value), self.assertRaises(ValueError):
                bucket(now=value)
            with self.subTest(value=value), self.assertRaises(ValueError):
                bucket(last_timestamp=value)

    def test_rejects_invalid_requested(self) -> None:
        for value in (0, -1, 11, 1.0, True):
            with self.subTest(value=value), self.assertRaises(ValueError):
                bucket(requested=value)


class TestFixedWindow(unittest.TestCase):
    def test_allowed_within_window(self) -> None:
        state = window(count=1, now=3.0)
        self.assertEqual(
            state,
            FixedWindowState(
                allowed=True,
                count=2,
                remaining=3,
                window_start=0.0,
                window_end=10.0,
                retry_after=0.0,
            ),
        )

    def test_limit_boundary_last_allowed(self) -> None:
        state = window(count=4, limit=5)
        self.assertTrue(state.allowed)
        self.assertEqual(state.count, 5)
        self.assertEqual(state.remaining, 0)

    def test_denied_at_limit_does_not_count(self) -> None:
        state = window(count=5, limit=5, now=4.0)
        self.assertFalse(state.allowed)
        self.assertEqual(state.count, 5)
        self.assertEqual(state.remaining, 0)
        self.assertEqual(state.retry_after, 6.0)

    def test_denied_when_request_exceeds_remaining(self) -> None:
        state = window(count=3, limit=5, requested=3, now=2.0)
        self.assertFalse(state.allowed)
        self.assertEqual(state.count, 3)
        self.assertEqual(state.remaining, 2)
        self.assertEqual(state.retry_after, 8.0)

    def test_multi_request_allowed_exact_fill(self) -> None:
        state = window(count=2, limit=5, requested=3)
        self.assertTrue(state.allowed)
        self.assertEqual(state.count, 5)
        self.assertEqual(state.remaining, 0)

    def test_new_window_resets_count(self) -> None:
        # now=12 falls in aligned window [10, 20); stored count is discarded
        state = window(count=5, window_start=0.0, now=12.0)
        self.assertTrue(state.allowed)
        self.assertEqual(state.count, 1)
        self.assertEqual(state.remaining, 4)
        self.assertEqual(state.window_start, 10.0)
        self.assertEqual(state.window_end, 20.0)

    def test_window_boundary_is_exclusive_end(self) -> None:
        # now exactly at window_end starts the next window
        state = window(count=5, window_start=0.0, now=10.0)
        self.assertTrue(state.allowed)
        self.assertEqual(state.window_start, 10.0)
        self.assertEqual(state.count, 1)

    def test_skipped_windows_jump_to_aligned_start(self) -> None:
        state = window(count=4, window_start=0.0, now=35.5)
        self.assertEqual(state.window_start, 30.0)
        self.assertEqual(state.window_end, 40.0)
        self.assertEqual(state.count, 1)

    def test_retry_after_is_time_until_window_end(self) -> None:
        state = window(count=5, window_start=0.0, now=9.25)
        self.assertFalse(state.allowed)
        self.assertEqual(state.retry_after, 0.75)

    def test_result_is_frozen(self) -> None:
        state = window()
        with self.assertRaises(FrozenInstanceError):
            state.count = 9  # type: ignore[misc]

    def test_rejects_invalid_limit(self) -> None:
        for value in (0, -3, 2.0, True, None):
            with self.subTest(value=value), self.assertRaises(ValueError):
                window(limit=value)

    def test_rejects_invalid_window_seconds(self) -> None:
        for value in (0, 0.0, -1.0, float("nan"), float("inf"), True):
            with self.subTest(value=value), self.assertRaises(ValueError):
                window(window_seconds=value)

    def test_rejects_invalid_count(self) -> None:
        for value in (-1, 6, 1.0, False):
            with self.subTest(value=value), self.assertRaises(ValueError):
                window(count=value)

    def test_rejects_now_before_window_start(self) -> None:
        with self.assertRaises(ValueError):
            window(window_start=5.0, now=4.9)

    def test_rejects_invalid_requested(self) -> None:
        for value in (0, 6, -1, True):
            with self.subTest(value=value), self.assertRaises(ValueError):
                window(requested=value)


class TestAwkwardSequences(unittest.TestCase):
    def test_bucket_request_after_refused_one_uses_unchanged_level(self) -> None:
        refused = bucket(tokens=0.5, requested=3)
        self.assertFalse(refused.allowed)
        # Feeding the refused level back at the same time: 0.5 available, 1 needed.
        retry = bucket(tokens=refused.tokens, now=100.0, requested=1)
        self.assertFalse(retry.allowed)
        self.assertEqual(retry.tokens, 0.5)
        self.assertEqual(retry.retry_after, 0.25)

    def test_bucket_request_after_refused_one_succeeds_after_wait(self) -> None:
        refused = bucket(tokens=0.5, requested=3)
        self.assertEqual(refused.retry_after, 1.25)
        later = bucket(tokens=refused.tokens, last_timestamp=100.0, now=101.25, requested=3)
        self.assertTrue(later.allowed)
        self.assertEqual(later.tokens, 0.0)

    def test_window_request_after_refused_one_keeps_count(self) -> None:
        refused = window(count=5, window_start=0.0, now=4.0)
        self.assertFalse(refused.allowed)
        again = window(count=refused.count, window_start=0.0, now=4.0)
        self.assertFalse(again.allowed)
        self.assertEqual(again.count, 5)

    def test_window_negative_window_start_aligns_correctly(self) -> None:
        # window [-10, 0) contains -0.5; next aligned window [0, 10) contains 0.0
        state = window(window_start=-10.0, count=5, now=-0.5)
        self.assertFalse(state.allowed)
        self.assertEqual((state.window_start, state.window_end), (-10.0, 0.0))
        moved = window(window_start=-10.0, count=5, now=0.0)
        self.assertTrue(moved.allowed)
        self.assertEqual((moved.window_start, moved.window_end), (0.0, 10.0))
        self.assertEqual(moved.count, 1)

    def test_window_denied_at_exact_window_start_when_full(self) -> None:
        state = window(count=5, window_start=0.0, now=0.0)
        self.assertFalse(state.allowed)
        self.assertEqual(state.retry_after, 10.0)


if __name__ == "__main__":
    unittest.main()
