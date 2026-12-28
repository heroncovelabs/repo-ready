import unittest

from repo_ready.d28b_rate_window_173 import (
    FixedWindowConfig,
    FixedWindowState,
    RateDecision,
    TokenBucketConfig,
    TokenBucketState,
    evaluate_fixed_window,
    evaluate_token_bucket,
    replay_fixed_window,
    replay_token_bucket,
)

BAD_INTS = (-1, 1.0, True, "1", None)


class TestConfigValidation(unittest.TestCase):
    def test_token_bucket_config_rejects_invalid_fields(self) -> None:
        for field in ("capacity", "refill_tokens", "refill_interval"):
            for value in (0, *BAD_INTS):
                kwargs = {"capacity": 5, "refill_tokens": 1, "refill_interval": 10}
                kwargs[field] = value
                with self.subTest(field=field, value=value):
                    with self.assertRaises(ValueError):
                        TokenBucketConfig(**kwargs)

    def test_fixed_window_config_rejects_invalid_fields(self) -> None:
        for field in ("limit", "window"):
            for value in (0, *BAD_INTS):
                kwargs = {"limit": 3, "window": 60}
                kwargs[field] = value
                with self.subTest(field=field, value=value):
                    with self.assertRaises(ValueError):
                        FixedWindowConfig(**kwargs)

    def test_states_reject_invalid_fields(self) -> None:
        for value in BAD_INTS:
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    TokenBucketState(tokens=value, last_refill=0)
                with self.assertRaises(ValueError):
                    TokenBucketState(tokens=0, last_refill=value)
                with self.assertRaises(ValueError):
                    FixedWindowState(window_start=value, count=0)
                with self.assertRaises(ValueError):
                    FixedWindowState(window_start=0, count=value)

    def test_minimum_values_are_accepted(self) -> None:
        TokenBucketConfig(capacity=1, refill_tokens=1, refill_interval=1)
        FixedWindowConfig(limit=1, window=1)
        TokenBucketState(tokens=0, last_refill=0)
        FixedWindowState(window_start=0, count=0)


class TestTokenBucket(unittest.TestCase):
    def setUp(self) -> None:
        self.config = TokenBucketConfig(capacity=3, refill_tokens=1, refill_interval=10)

    def test_fresh_bucket_starts_full(self) -> None:
        decision = evaluate_token_bucket(self.config, None, 100)
        self.assertEqual(
            decision, RateDecision(True, 2, 0, TokenBucketState(tokens=2, last_refill=100))
        )

    def test_drains_then_denies_with_retry_after(self) -> None:
        state = TokenBucketState(tokens=0, last_refill=100)
        decision = evaluate_token_bucket(self.config, state, 104)
        self.assertFalse(decision.allowed)
        self.assertEqual(decision.remaining, 0)
        self.assertEqual(decision.retry_after, 6)
        self.assertEqual(decision.state, state)

    def test_refill_at_exact_interval_boundary(self) -> None:
        state = TokenBucketState(tokens=0, last_refill=100)
        self.assertFalse(evaluate_token_bucket(self.config, state, 109).allowed)
        decision = evaluate_token_bucket(self.config, state, 110)
        self.assertEqual(
            decision, RateDecision(True, 0, 0, TokenBucketState(tokens=0, last_refill=110))
        )

    def test_refill_keeps_interval_alignment(self) -> None:
        state = TokenBucketState(tokens=0, last_refill=100)
        decision = evaluate_token_bucket(self.config, state, 125)
        self.assertEqual(decision.state, TokenBucketState(tokens=1, last_refill=120))

    def test_refill_is_capped_at_capacity(self) -> None:
        state = TokenBucketState(tokens=1, last_refill=0)
        decision = evaluate_token_bucket(self.config, state, 10_000)
        self.assertEqual(decision.remaining, 2)

    def test_multi_token_cost_and_retry_after(self) -> None:
        config = TokenBucketConfig(capacity=10, refill_tokens=2, refill_interval=5)
        state = TokenBucketState(tokens=1, last_refill=0)
        decision = evaluate_token_bucket(config, state, 3, cost=6)
        # Needs 5 more tokens -> 3 refills of 2 tokens -> ready at t=15.
        self.assertEqual(decision.retry_after, 12)
        self.assertEqual(evaluate_token_bucket(config, state, 15, cost=6).remaining, 1)

    def test_cost_equal_to_capacity_is_allowed(self) -> None:
        decision = evaluate_token_bucket(self.config, None, 0, cost=3)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.remaining, 0)

    def test_rejects_invalid_arguments(self) -> None:
        state = TokenBucketState(tokens=1, last_refill=50)
        cases = [
            ("config", lambda: evaluate_token_bucket(FixedWindowConfig(1, 1), None, 0)),
            ("state", lambda: evaluate_token_bucket(self.config, FixedWindowState(0, 0), 0)),
            ("cost over capacity", lambda: evaluate_token_bucket(self.config, None, 0, cost=4)),
            ("zero cost", lambda: evaluate_token_bucket(self.config, None, 0, cost=0)),
            ("time backwards", lambda: evaluate_token_bucket(self.config, state, 49)),
            (
                "tokens over capacity",
                lambda: evaluate_token_bucket(self.config, TokenBucketState(4, 0), 0),
            ),
        ]
        for value in BAD_INTS:
            cases.append((f"now={value!r}", lambda v=value: evaluate_token_bucket(self.config, None, v)))
        for name, call in cases:
            with self.subTest(name=name):
                with self.assertRaises(ValueError):
                    call()


class TestFixedWindow(unittest.TestCase):
    def setUp(self) -> None:
        self.config = FixedWindowConfig(limit=2, window=60)

    def test_fresh_window_is_aligned(self) -> None:
        decision = evaluate_fixed_window(self.config, None, 75)
        self.assertEqual(
            decision, RateDecision(True, 1, 0, FixedWindowState(window_start=60, count=1))
        )

    def test_denies_when_limit_reached(self) -> None:
        state = FixedWindowState(window_start=60, count=2)
        decision = evaluate_fixed_window(self.config, state, 100)
        self.assertEqual(decision, RateDecision(False, 0, 20, state))

    def test_resets_at_window_boundary(self) -> None:
        state = FixedWindowState(window_start=60, count=2)
        self.assertFalse(evaluate_fixed_window(self.config, state, 119).allowed)
        decision = evaluate_fixed_window(self.config, state, 120)
        self.assertEqual(decision.state, FixedWindowState(window_start=120, count=1))
        self.assertEqual(decision.retry_after, 0)

    def test_partial_cost_denied_without_consuming(self) -> None:
        config = FixedWindowConfig(limit=5, window=10)
        state = FixedWindowState(window_start=0, count=3)
        decision = evaluate_fixed_window(config, state, 4, cost=3)
        self.assertEqual(decision, RateDecision(False, 2, 6, state))
        self.assertTrue(evaluate_fixed_window(config, state, 4, cost=2).allowed)

    def test_rejects_invalid_arguments(self) -> None:
        cases = [
            ("config", lambda: evaluate_fixed_window(TokenBucketConfig(1, 1, 1), None, 0)),
            ("state", lambda: evaluate_fixed_window(self.config, TokenBucketState(0, 0), 0)),
            ("cost over limit", lambda: evaluate_fixed_window(self.config, None, 0, cost=3)),
            ("zero cost", lambda: evaluate_fixed_window(self.config, None, 0, cost=0)),
            (
                "time backwards",
                lambda: evaluate_fixed_window(self.config, FixedWindowState(120, 0), 119),
            ),
            (
                "misaligned state",
                lambda: evaluate_fixed_window(self.config, FixedWindowState(30, 0), 40),
            ),
            (
                "count over limit",
                lambda: evaluate_fixed_window(self.config, FixedWindowState(0, 3), 0),
            ),
        ]
        for value in BAD_INTS:
            cases.append((f"now={value!r}", lambda v=value: evaluate_fixed_window(self.config, None, v)))
        for name, call in cases:
            with self.subTest(name=name):
                with self.assertRaises(ValueError):
                    call()


class TestReplay(unittest.TestCase):
    def test_empty_timestamps_yield_no_decisions(self) -> None:
        bucket = TokenBucketConfig(capacity=1, refill_tokens=1, refill_interval=1)
        window = FixedWindowConfig(limit=1, window=1)
        self.assertEqual(replay_token_bucket(bucket, []), ())
        self.assertEqual(replay_fixed_window(window, ()), ())

    def test_token_bucket_replay_sequence(self) -> None:
        config = TokenBucketConfig(capacity=2, refill_tokens=1, refill_interval=10)
        decisions = replay_token_bucket(config, [0, 0, 0, 5, 10, 10, 30])
        self.assertEqual(
            [d.allowed for d in decisions], [True, True, False, False, True, False, True]
        )
        self.assertEqual([d.retry_after for d in decisions], [0, 0, 10, 5, 0, 10, 0])

    def test_fixed_window_replay_sequence(self) -> None:
        config = FixedWindowConfig(limit=2, window=10)
        decisions = replay_fixed_window(config, [0, 3, 9, 10, 10, 10, 25])
        self.assertEqual(
            [d.allowed for d in decisions], [True, True, False, True, True, False, True]
        )
        self.assertEqual([d.remaining for d in decisions], [1, 0, 0, 1, 0, 0, 1])

    def test_replay_is_deterministic(self) -> None:
        config = TokenBucketConfig(capacity=3, refill_tokens=2, refill_interval=7)
        timestamps = [0, 1, 2, 3, 8, 9, 20, 21, 22, 23]
        self.assertEqual(
            replay_token_bucket(config, timestamps), replay_token_bucket(config, timestamps)
        )

    def test_replay_rejects_malformed_timestamps(self) -> None:
        bucket = TokenBucketConfig(capacity=1, refill_tokens=1, refill_interval=1)
        window = FixedWindowConfig(limit=1, window=1)
        for timestamps in ([3, 2], [0, -1], [0, 1.5], [True], "123", None, {1, 2}):
            with self.subTest(timestamps=timestamps):
                with self.assertRaises(ValueError):
                    replay_token_bucket(bucket, timestamps)
                with self.assertRaises(ValueError):
                    replay_fixed_window(window, timestamps)

    def test_replay_rejects_invalid_config_and_cost_even_when_empty(self) -> None:
        bucket = TokenBucketConfig(capacity=1, refill_tokens=1, refill_interval=1)
        window = FixedWindowConfig(limit=1, window=1)
        with self.assertRaises(ValueError):
            replay_token_bucket(window, [])
        with self.assertRaises(ValueError):
            replay_fixed_window(bucket, [])
        with self.assertRaises(ValueError):
            replay_token_bucket(bucket, [], cost=0)
        with self.assertRaises(ValueError):
            replay_fixed_window(window, [], cost=True)


if __name__ == "__main__":
    unittest.main()
