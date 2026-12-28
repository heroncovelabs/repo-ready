import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d28b_rate_window_063 import (
    FixedWindowConfig,
    FixedWindowState,
    RateDecision,
    TokenBucketConfig,
    TokenBucketState,
    evaluate_fixed_window,
    evaluate_token_bucket,
)


def allowed(decisions: list[RateDecision]) -> list[bool]:
    return [d.allowed for d in decisions]


class TestTokenBucket(unittest.TestCase):
    def setUp(self) -> None:
        self.config = TokenBucketConfig(capacity=3, refill_tokens=1, refill_interval=10)

    def test_burst_then_deny_until_refill(self) -> None:
        decisions, state = evaluate_token_bucket([100, 100, 100, 100, 105], self.config)
        self.assertEqual(allowed(decisions), [True, True, True, False, False])
        self.assertEqual([d.remaining for d in decisions], [2, 1, 0, 0, 0])
        self.assertEqual([d.retry_after for d in decisions], [0, 0, 0, 10, 5])
        self.assertEqual(state, TokenBucketState(tokens=0, last_refill=100))

    def test_refill_boundary_and_capacity_cap(self) -> None:
        decisions, state = evaluate_token_bucket([0, 0, 0, 9, 10, 1000], self.config)
        self.assertEqual(allowed(decisions), [True, True, True, False, True, True])
        self.assertEqual(decisions[-1].remaining, 2)
        self.assertEqual(state, TokenBucketState(tokens=2, last_refill=1000))

    def test_cost_and_multi_interval_retry(self) -> None:
        config = TokenBucketConfig(capacity=5, refill_tokens=2, refill_interval=4)
        decisions, _ = evaluate_token_bucket([0, 1, 2], config, cost=3)
        self.assertEqual(allowed(decisions), [True, False, False])
        # 2 tokens left, one refill of 2 covers the missing token.
        self.assertEqual([d.retry_after for d in decisions], [0, 3, 2])

    def test_unsorted_input_is_evaluated_chronologically(self) -> None:
        decisions, _ = evaluate_token_bucket([30, 10, 10, 20], self.config)
        self.assertEqual([(d.index, d.timestamp) for d in decisions],
                         [(1, 10), (2, 10), (3, 20), (0, 30)])
        again, _ = evaluate_token_bucket([30, 10, 10, 20], self.config)
        self.assertEqual(decisions, again)

    def test_empty_input_returns_prior_state(self) -> None:
        self.assertEqual(evaluate_token_bucket([], self.config), ([], None))
        prior = TokenBucketState(tokens=1, last_refill=50)
        self.assertEqual(evaluate_token_bucket((), self.config, state=prior), ([], prior))

    def test_incremental_evaluation_matches_single_pass(self) -> None:
        timestamps = [0, 0, 0, 0, 12, 12, 25, 40]
        whole, whole_state = evaluate_token_bucket(timestamps, self.config)
        first, state = evaluate_token_bucket(timestamps[:4], self.config)
        second, final = evaluate_token_bucket(timestamps[4:], self.config, state=state)
        self.assertEqual(allowed(first + second), allowed(whole))
        self.assertEqual(final, whole_state)

    def test_accepts_generator(self) -> None:
        decisions, _ = evaluate_token_bucket((t for t in [1, 2]), self.config)
        self.assertEqual(allowed(decisions), [True, True])

    def test_invalid_config(self) -> None:
        with self.assertRaises(ValueError):
            TokenBucketConfig(capacity=0, refill_tokens=1, refill_interval=1)
        with self.assertRaises(ValueError):
            TokenBucketConfig(capacity=1, refill_tokens=0, refill_interval=1)
        with self.assertRaises(ValueError):
            TokenBucketConfig(capacity=1, refill_tokens=1, refill_interval=0)
        with self.assertRaises(TypeError):
            TokenBucketConfig(capacity=1.5, refill_tokens=1, refill_interval=1)
        with self.assertRaises(TypeError):
            TokenBucketConfig(capacity=True, refill_tokens=1, refill_interval=1)

    def test_invalid_arguments(self) -> None:
        with self.assertRaises(TypeError):
            evaluate_token_bucket([1], {"capacity": 1})
        with self.assertRaises(ValueError):
            evaluate_token_bucket([1], self.config, cost=0)
        with self.assertRaises(ValueError):
            evaluate_token_bucket([1], self.config, cost=4)
        with self.assertRaises(TypeError):
            evaluate_token_bucket([1], self.config, state=(1, 0))
        with self.assertRaises(ValueError):
            evaluate_token_bucket([1], self.config, state=TokenBucketState(4, 0))
        with self.assertRaises(ValueError):
            evaluate_token_bucket([5], self.config, state=TokenBucketState(1, 10))
        with self.assertRaises(ValueError):
            TokenBucketState(tokens=-1, last_refill=0)

    def test_malformed_timestamps(self) -> None:
        for bad in (None, 5, "123", b"12"):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                evaluate_token_bucket(bad, self.config)
        for bad in ([1.0], [None], [False], ["1"]):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                evaluate_token_bucket(bad, self.config)
        with self.assertRaisesRegex(ValueError, r"timestamps\[1\]"):
            evaluate_token_bucket([1, -1], self.config)


class TestFixedWindow(unittest.TestCase):
    def setUp(self) -> None:
        self.config = FixedWindowConfig(limit=2, window=60)

    def test_limit_per_window(self) -> None:
        decisions, state = evaluate_fixed_window([0, 10, 59, 60, 61, 119], self.config)
        self.assertEqual(allowed(decisions), [True, True, False, True, True, False])
        self.assertEqual([d.remaining for d in decisions], [1, 0, 0, 1, 0, 0])
        self.assertEqual([d.retry_after for d in decisions], [0, 0, 1, 0, 0, 1])
        self.assertEqual(state, FixedWindowState(window_start=60, count=2))

    def test_windows_are_aligned_to_zero(self) -> None:
        decisions, state = evaluate_fixed_window([130, 131, 132], self.config)
        self.assertEqual(allowed(decisions), [True, True, False])
        self.assertEqual(decisions[-1].retry_after, 48)
        self.assertEqual(state, FixedWindowState(window_start=120, count=2))

    def test_ties_keep_input_order(self) -> None:
        decisions, _ = evaluate_fixed_window([70, 5, 5, 5], self.config)
        self.assertEqual([d.index for d in decisions], [1, 2, 3, 0])
        self.assertEqual(allowed(decisions), [True, True, False, True])

    def test_empty_input_returns_prior_state(self) -> None:
        self.assertEqual(evaluate_fixed_window([], self.config), ([], None))
        prior = FixedWindowState(window_start=60, count=1)
        self.assertEqual(evaluate_fixed_window([], self.config, state=prior), ([], prior))

    def test_prior_state_carries_count(self) -> None:
        prior = FixedWindowState(window_start=60, count=1)
        decisions, state = evaluate_fixed_window([70, 80, 120], self.config, state=prior)
        self.assertEqual(allowed(decisions), [True, False, True])
        self.assertEqual(state, FixedWindowState(window_start=120, count=1))

    def test_invalid_config_and_state(self) -> None:
        with self.assertRaises(ValueError):
            FixedWindowConfig(limit=0, window=1)
        with self.assertRaises(ValueError):
            FixedWindowConfig(limit=1, window=0)
        with self.assertRaises(TypeError):
            FixedWindowConfig(limit="2", window=1)
        with self.assertRaises(ValueError):
            FixedWindowState(window_start=0, count=-1)
        with self.assertRaises(TypeError):
            evaluate_fixed_window([1], TokenBucketConfig(1, 1, 1))
        with self.assertRaises(TypeError):
            evaluate_fixed_window([1], self.config, state=TokenBucketState(0, 0))
        with self.assertRaises(ValueError):
            evaluate_fixed_window([90], self.config, state=FixedWindowState(30, 0))
        with self.assertRaises(ValueError):
            evaluate_fixed_window([90], self.config, state=FixedWindowState(60, 3))
        with self.assertRaises(ValueError):
            evaluate_fixed_window([59], self.config, state=FixedWindowState(60, 0))

    def test_malformed_timestamps(self) -> None:
        with self.assertRaises(TypeError):
            evaluate_fixed_window("60", self.config)
        with self.assertRaises(TypeError):
            evaluate_fixed_window([1.5], self.config)
        with self.assertRaises(ValueError):
            evaluate_fixed_window([-1], self.config)


class TestDataclasses(unittest.TestCase):
    def test_frozen(self) -> None:
        with self.assertRaises(FrozenInstanceError):
            FixedWindowConfig(1, 1).limit = 2  # type: ignore[misc]
        decision = RateDecision(0, 0, True, 0, 0)
        with self.assertRaises(FrozenInstanceError):
            decision.allowed = False  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
