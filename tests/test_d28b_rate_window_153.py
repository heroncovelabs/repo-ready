import dataclasses
import unittest

from repo_ready.d28b_rate_window_153 import (
    FixedWindowConfig,
    FixedWindowState,
    RateDecision,
    RateWindowError,
    TokenBucketConfig,
    TokenBucketState,
    evaluate_fixed_window,
    evaluate_token_bucket,
    refill_token_bucket,
    replay_fixed_window,
    replay_token_bucket,
)

BUCKET = TokenBucketConfig(capacity=3, refill_tokens=1, refill_interval=10)
WINDOW = FixedWindowConfig(limit=2, window=60)


class TestConfigValidation(unittest.TestCase):
    def test_rejects_invalid_token_bucket_configs(self) -> None:
        for kwargs in (
            {"capacity": 0, "refill_tokens": 1, "refill_interval": 1},
            {"capacity": 1, "refill_tokens": 0, "refill_interval": 1},
            {"capacity": 1, "refill_tokens": 1, "refill_interval": 0},
            {"capacity": -1, "refill_tokens": 1, "refill_interval": 1},
            {"capacity": 1.5, "refill_tokens": 1, "refill_interval": 1},
            {"capacity": True, "refill_tokens": 1, "refill_interval": 1},
            {"capacity": "3", "refill_tokens": 1, "refill_interval": 1},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(RateWindowError):
                TokenBucketConfig(**kwargs)

    def test_rejects_invalid_fixed_window_configs(self) -> None:
        for kwargs in (
            {"limit": 0, "window": 1},
            {"limit": 1, "window": 0},
            {"limit": None, "window": 1},
            {"limit": 1, "window": False},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(RateWindowError):
                FixedWindowConfig(**kwargs)

    def test_rejects_invalid_states(self) -> None:
        with self.assertRaises(RateWindowError):
            TokenBucketState(tokens=-1, last_refill=0)
        with self.assertRaises(RateWindowError):
            TokenBucketState(tokens=0, last_refill=-1)
        with self.assertRaises(RateWindowError):
            FixedWindowState(window_start=-1, count=0)
        with self.assertRaises(RateWindowError):
            FixedWindowState(window_start=0, count=1.0)

    def test_error_is_value_error_and_dataclasses_are_frozen(self) -> None:
        self.assertTrue(issubclass(RateWindowError, ValueError))
        with self.assertRaises(dataclasses.FrozenInstanceError):
            BUCKET.capacity = 5  # type: ignore[misc]


class TestTokenBucket(unittest.TestCase):
    def test_fresh_bucket_is_full(self) -> None:
        self.assertEqual(
            refill_token_bucket(BUCKET, None, 7),
            TokenBucketState(tokens=3, last_refill=7),
        )

    def test_drains_then_denies_with_retry_after(self) -> None:
        state = None
        for expected_remaining in (2, 1, 0):
            decision, state = evaluate_token_bucket(BUCKET, state, 0)
            self.assertEqual(
                decision, RateDecision(allowed=True, remaining=expected_remaining, retry_after=0)
            )
        decision, state = evaluate_token_bucket(BUCKET, state, 4)
        self.assertEqual(decision, RateDecision(allowed=False, remaining=0, retry_after=6))
        self.assertEqual(state, TokenBucketState(tokens=0, last_refill=0))

    def test_refills_whole_intervals_and_keeps_partial_progress(self) -> None:
        state = TokenBucketState(tokens=0, last_refill=0)
        self.assertEqual(
            refill_token_bucket(BUCKET, state, 25),
            TokenBucketState(tokens=2, last_refill=20),
        )
        self.assertEqual(refill_token_bucket(BUCKET, state, 9), state)

    def test_refill_caps_at_capacity_without_banking(self) -> None:
        state = TokenBucketState(tokens=1, last_refill=0)
        self.assertEqual(
            refill_token_bucket(BUCKET, state, 1000),
            TokenBucketState(tokens=3, last_refill=1000),
        )

    def test_refill_boundary_exactly_on_interval(self) -> None:
        state = TokenBucketState(tokens=0, last_refill=0)
        decision, _ = evaluate_token_bucket(BUCKET, state, 9)
        self.assertFalse(decision.allowed)
        self.assertEqual(decision.retry_after, 1)
        decision, next_state = evaluate_token_bucket(BUCKET, state, 10)
        self.assertEqual(decision, RateDecision(allowed=True, remaining=0, retry_after=0))
        self.assertEqual(next_state, TokenBucketState(tokens=0, last_refill=10))

    def test_multi_token_cost_and_retry_after(self) -> None:
        config = TokenBucketConfig(capacity=10, refill_tokens=2, refill_interval=5)
        state = TokenBucketState(tokens=1, last_refill=100)
        decision, next_state = evaluate_token_bucket(config, state, 102, cost=6)
        # Needs 5 more tokens -> 3 intervals -> ready at 115.
        self.assertEqual(decision, RateDecision(allowed=False, remaining=1, retry_after=13))
        self.assertEqual(next_state, state)
        decision, _ = evaluate_token_bucket(config, state, 115, cost=6)
        self.assertEqual(decision, RateDecision(allowed=True, remaining=1, retry_after=0))

    def test_cost_equal_to_capacity_is_allowed(self) -> None:
        decision, _ = evaluate_token_bucket(BUCKET, None, 0, cost=3)
        self.assertEqual(decision, RateDecision(allowed=True, remaining=0, retry_after=0))

    def test_rejects_invalid_inputs(self) -> None:
        state = TokenBucketState(tokens=1, last_refill=50)
        cases = (
            (BUCKET, None, 0, 0),
            (BUCKET, None, 0, 4),
            (BUCKET, None, 0, True),
            (BUCKET, None, -1, 1),
            (BUCKET, None, 1.0, 1),
            (BUCKET, state, 49, 1),
            (BUCKET, TokenBucketState(tokens=4, last_refill=0), 0, 1),
            (WINDOW, None, 0, 1),
            (BUCKET, FixedWindowState(window_start=0, count=0), 0, 1),
        )
        for config, bad_state, now, cost in cases:
            with self.subTest(state=bad_state, now=now, cost=cost):
                with self.assertRaises(RateWindowError):
                    evaluate_token_bucket(config, bad_state, now, cost)


class TestFixedWindow(unittest.TestCase):
    def test_allows_up_to_limit_then_denies_until_next_window(self) -> None:
        decision, state = evaluate_fixed_window(WINDOW, None, 61)
        self.assertEqual(decision, RateDecision(allowed=True, remaining=1, retry_after=0))
        self.assertEqual(state, FixedWindowState(window_start=60, count=1))
        decision, state = evaluate_fixed_window(WINDOW, state, 62)
        self.assertEqual(decision, RateDecision(allowed=True, remaining=0, retry_after=0))
        decision, state = evaluate_fixed_window(WINDOW, state, 100)
        self.assertEqual(decision, RateDecision(allowed=False, remaining=0, retry_after=20))
        self.assertEqual(state, FixedWindowState(window_start=60, count=2))

    def test_window_resets_exactly_at_boundary(self) -> None:
        state = FixedWindowState(window_start=60, count=2)
        decision, _ = evaluate_fixed_window(WINDOW, state, 119)
        self.assertEqual(decision, RateDecision(allowed=False, remaining=0, retry_after=1))
        decision, next_state = evaluate_fixed_window(WINDOW, state, 120)
        self.assertEqual(decision, RateDecision(allowed=True, remaining=1, retry_after=0))
        self.assertEqual(next_state, FixedWindowState(window_start=120, count=1))

    def test_cost_that_does_not_fit_is_denied_without_consuming(self) -> None:
        config = FixedWindowConfig(limit=5, window=10)
        state = FixedWindowState(window_start=0, count=3)
        decision, next_state = evaluate_fixed_window(config, state, 4, cost=3)
        self.assertEqual(decision, RateDecision(allowed=False, remaining=2, retry_after=6))
        self.assertEqual(next_state, state)
        decision, _ = evaluate_fixed_window(config, state, 4, cost=2)
        self.assertEqual(decision, RateDecision(allowed=True, remaining=0, retry_after=0))

    def test_rejects_invalid_inputs(self) -> None:
        cases = (
            (WINDOW, None, 0, 0),
            (WINDOW, None, 0, 3),
            (WINDOW, None, -5, 1),
            (WINDOW, None, "0", 1),
            (WINDOW, FixedWindowState(window_start=30, count=0), 40, 1),
            (WINDOW, FixedWindowState(window_start=0, count=3), 10, 1),
            (WINDOW, FixedWindowState(window_start=120, count=0), 60, 1),
            (BUCKET, None, 0, 1),
            (WINDOW, TokenBucketState(tokens=0, last_refill=0), 0, 1),
        )
        for config, bad_state, now, cost in cases:
            with self.subTest(state=bad_state, now=now, cost=cost):
                with self.assertRaises(RateWindowError):
                    evaluate_fixed_window(config, bad_state, now, cost)


class TestReplay(unittest.TestCase):
    def test_empty_inputs_return_empty_tuple(self) -> None:
        self.assertEqual(replay_token_bucket(BUCKET, []), ())
        self.assertEqual(replay_fixed_window(WINDOW, iter(())), ())

    def test_token_bucket_replay_sorts_timestamps(self) -> None:
        results = replay_token_bucket(BUCKET, [10, 0, 0, 0, 0])
        self.assertEqual([t for t, _ in results], [0, 0, 0, 0, 10])
        self.assertEqual(
            [d.allowed for _, d in results], [True, True, True, False, True]
        )
        self.assertEqual(results, replay_token_bucket(BUCKET, (0, 0, 10, 0, 0)))

    def test_fixed_window_replay_sorts_timestamps(self) -> None:
        results = replay_fixed_window(WINDOW, [61, 5, 1, 2, 59])
        self.assertEqual(
            results,
            (
                (1, RateDecision(allowed=True, remaining=1, retry_after=0)),
                (2, RateDecision(allowed=True, remaining=0, retry_after=0)),
                (5, RateDecision(allowed=False, remaining=0, retry_after=55)),
                (59, RateDecision(allowed=False, remaining=0, retry_after=1)),
                (61, RateDecision(allowed=True, remaining=1, retry_after=0)),
            ),
        )

    def test_replay_rejects_malformed_inputs(self) -> None:
        for replay, config, limit in (
            (replay_token_bucket, BUCKET, 3),
            (replay_fixed_window, WINDOW, 2),
        ):
            for bad in ("012", None, 5, [0, -1], [0, 1.5], [True]):
                with self.subTest(replay=replay.__name__, bad=bad):
                    with self.assertRaises(RateWindowError):
                        replay(config, bad)
            with self.subTest(replay=replay.__name__, cost="too large"):
                with self.assertRaises(RateWindowError):
                    replay(config, [], cost=limit + 1)


if __name__ == "__main__":
    unittest.main()
