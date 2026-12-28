import unittest

from repo_ready.d28b_rate_window_193 import (
    Decision,
    FixedWindowConfig,
    FixedWindowState,
    TokenBucketConfig,
    TokenBucketState,
    evaluate_fixed_window,
    evaluate_token_bucket,
    fixed_window_step,
    refill_token_bucket,
    token_bucket_step,
)

INVALID_POSITIVE_INTS = (0, -1, 1.5, True, "3", None)


class TestTokenBucketConfig(unittest.TestCase):
    def test_accepts_minimal_values(self) -> None:
        config = TokenBucketConfig(capacity=1, refill_tokens=1, refill_interval=1)
        self.assertEqual(config.capacity, 1)

    def test_rejects_invalid_fields(self) -> None:
        for field in ("capacity", "refill_tokens", "refill_interval"):
            for value in INVALID_POSITIVE_INTS:
                with self.subTest(field=field, value=value):
                    kwargs = {"capacity": 3, "refill_tokens": 1, "refill_interval": 10, field: value}
                    with self.assertRaises(ValueError):
                        TokenBucketConfig(**kwargs)

    def test_state_rejects_invalid_fields(self) -> None:
        for kwargs in (
            {"tokens": -1, "last_refill": 0},
            {"tokens": 0, "last_refill": -1},
            {"tokens": 1.0, "last_refill": 0},
            {"tokens": 0, "last_refill": False},
        ):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    TokenBucketState(**kwargs)


class TestRefillTokenBucket(unittest.TestCase):
    config = TokenBucketConfig(capacity=5, refill_tokens=2, refill_interval=10)

    def test_no_refill_before_interval(self) -> None:
        state = TokenBucketState(tokens=1, last_refill=100)
        self.assertEqual(refill_token_bucket(self.config, state, 109), state)

    def test_refill_at_interval_boundary(self) -> None:
        state = TokenBucketState(tokens=1, last_refill=100)
        self.assertEqual(refill_token_bucket(self.config, state, 110), TokenBucketState(3, 110))

    def test_partial_interval_keeps_boundary(self) -> None:
        state = TokenBucketState(tokens=0, last_refill=100)
        self.assertEqual(refill_token_bucket(self.config, state, 115), TokenBucketState(2, 110))

    def test_refill_caps_at_capacity(self) -> None:
        state = TokenBucketState(tokens=4, last_refill=0)
        self.assertEqual(refill_token_bucket(self.config, state, 1000), TokenBucketState(5, 1000))

    def test_rejects_time_going_backwards(self) -> None:
        with self.assertRaises(ValueError):
            refill_token_bucket(self.config, TokenBucketState(0, 50), 49)

    def test_rejects_tokens_above_capacity(self) -> None:
        with self.assertRaises(ValueError):
            refill_token_bucket(self.config, TokenBucketState(6, 0), 0)

    def test_rejects_wrong_types(self) -> None:
        with self.assertRaises(ValueError):
            refill_token_bucket(self.config, (1, 0), 0)
        with self.assertRaises(ValueError):
            refill_token_bucket(FixedWindowConfig(1, 1), TokenBucketState(0, 0), 0)
        with self.assertRaises(ValueError):
            refill_token_bucket(self.config, TokenBucketState(0, 0), 1.0)


class TestTokenBucketStep(unittest.TestCase):
    config = TokenBucketConfig(capacity=3, refill_tokens=1, refill_interval=10)

    def test_none_state_starts_full(self) -> None:
        state, decision = token_bucket_step(self.config, None, 7)
        self.assertEqual(state, TokenBucketState(2, 7))
        self.assertEqual(decision, Decision(timestamp=7, allowed=True, remaining=2, retry_after=0))

    def test_denied_request_reports_retry_after(self) -> None:
        state = TokenBucketState(tokens=0, last_refill=100)
        new_state, decision = token_bucket_step(self.config, state, 104)
        self.assertEqual(new_state, state)
        self.assertEqual(decision, Decision(104, False, 0, 6))

    def test_retry_after_covers_multiple_intervals(self) -> None:
        state = TokenBucketState(tokens=0, last_refill=0)
        _, decision = token_bucket_step(self.config, state, 3, cost=3)
        self.assertEqual(decision, Decision(3, False, 0, 27))

    def test_cost_equal_to_capacity_is_allowed(self) -> None:
        state, decision = token_bucket_step(self.config, None, 0, cost=3)
        self.assertEqual(state.tokens, 0)
        self.assertTrue(decision.allowed)

    def test_rejects_invalid_cost(self) -> None:
        for cost in (0, -1, 4, 1.0, True, "1"):
            with self.subTest(cost=cost):
                with self.assertRaises(ValueError):
                    token_bucket_step(self.config, None, 0, cost=cost)

    def test_rejects_invalid_config_and_now(self) -> None:
        with self.assertRaises(ValueError):
            token_bucket_step(None, None, 0)
        for now in (-1, 1.5, True, "0"):
            with self.subTest(now=now):
                with self.assertRaises(ValueError):
                    token_bucket_step(self.config, None, now)


class TestEvaluateTokenBucket(unittest.TestCase):
    config = TokenBucketConfig(capacity=2, refill_tokens=1, refill_interval=10)

    def test_empty_input(self) -> None:
        self.assertEqual(evaluate_token_bucket(self.config, []), [])

    def test_burst_then_refill(self) -> None:
        decisions = evaluate_token_bucket(self.config, [0, 0, 0, 9, 10, 10, 30])
        self.assertEqual(
            decisions,
            [
                Decision(0, True, 1, 0),
                Decision(0, True, 0, 0),
                Decision(0, False, 0, 10),
                Decision(9, False, 0, 1),
                Decision(10, True, 0, 0),
                Decision(10, False, 0, 10),
                Decision(30, True, 1, 0),
            ],
        )

    def test_order_independent(self) -> None:
        timestamps = [30, 0, 10, 0, 9, 0, 10]
        self.assertEqual(
            evaluate_token_bucket(self.config, timestamps),
            evaluate_token_bucket(self.config, sorted(timestamps)),
        )
        self.assertEqual([d.timestamp for d in evaluate_token_bucket(self.config, timestamps)], sorted(timestamps))

    def test_accepts_any_iterable(self) -> None:
        decisions = evaluate_token_bucket(self.config, (t for t in (5, 0)))
        self.assertEqual([d.timestamp for d in decisions], [0, 5])

    def test_cost_applies_to_every_request(self) -> None:
        decisions = evaluate_token_bucket(self.config, [0, 0, 20], cost=2)
        self.assertEqual([d.allowed for d in decisions], [True, False, True])

    def test_rejects_malformed_timestamps(self) -> None:
        for timestamps in (None, 5, "012", b"01", [0, -1], [0, 1.0], [True], [0, None]):
            with self.subTest(timestamps=timestamps):
                with self.assertRaises(ValueError):
                    evaluate_token_bucket(self.config, timestamps)


class TestFixedWindowConfig(unittest.TestCase):
    def test_rejects_invalid_fields(self) -> None:
        for field in ("limit", "window_size"):
            for value in INVALID_POSITIVE_INTS:
                with self.subTest(field=field, value=value):
                    kwargs = {"limit": 3, "window_size": 60, field: value}
                    with self.assertRaises(ValueError):
                        FixedWindowConfig(**kwargs)

    def test_state_rejects_invalid_fields(self) -> None:
        for kwargs in ({"window_start": -1, "count": 0}, {"window_start": 0, "count": -1}, {"window_start": 0, "count": "1"}):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    FixedWindowState(**kwargs)


class TestFixedWindowStep(unittest.TestCase):
    config = FixedWindowConfig(limit=2, window_size=60)

    def test_none_state_opens_aligned_window(self) -> None:
        state, decision = fixed_window_step(self.config, None, 75)
        self.assertEqual(state, FixedWindowState(window_start=60, count=1))
        self.assertEqual(decision, Decision(75, True, 1, 0))

    def test_denied_at_limit_until_window_end(self) -> None:
        state = FixedWindowState(window_start=60, count=2)
        new_state, decision = fixed_window_step(self.config, state, 100)
        self.assertEqual(new_state, state)
        self.assertEqual(decision, Decision(100, False, 0, 20))

    def test_last_tick_of_window_and_next_window(self) -> None:
        state = FixedWindowState(window_start=0, count=2)
        _, decision = fixed_window_step(self.config, state, 59)
        self.assertEqual(decision, Decision(59, False, 0, 1))
        new_state, decision = fixed_window_step(self.config, state, 60)
        self.assertEqual(new_state, FixedWindowState(60, 1))
        self.assertTrue(decision.allowed)

    def test_cost_larger_than_remaining_is_denied(self) -> None:
        state = FixedWindowState(window_start=0, count=1)
        _, decision = fixed_window_step(self.config, state, 10, cost=2)
        self.assertEqual(decision, Decision(10, False, 1, 50))

    def test_rejects_invalid_state(self) -> None:
        for state in (FixedWindowState(5, 0), FixedWindowState(0, 3), FixedWindowState(120, 0), (0, 0)):
            with self.subTest(state=state):
                with self.assertRaises(ValueError):
                    fixed_window_step(self.config, state, 60)

    def test_rejects_invalid_arguments(self) -> None:
        with self.assertRaises(ValueError):
            fixed_window_step(TokenBucketConfig(1, 1, 1), None, 0)
        for now, cost in ((-1, 1), (1.0, 1), (0, 0), (0, 3), (0, False)):
            with self.subTest(now=now, cost=cost):
                with self.assertRaises(ValueError):
                    fixed_window_step(self.config, None, now, cost=cost)


class TestEvaluateFixedWindow(unittest.TestCase):
    config = FixedWindowConfig(limit=2, window_size=10)

    def test_empty_input(self) -> None:
        self.assertEqual(evaluate_fixed_window(self.config, ()), [])

    def test_counts_reset_per_window(self) -> None:
        decisions = evaluate_fixed_window(self.config, [0, 3, 9, 10, 25, 25, 25])
        self.assertEqual(
            decisions,
            [
                Decision(0, True, 1, 0),
                Decision(3, True, 0, 0),
                Decision(9, False, 0, 1),
                Decision(10, True, 1, 0),
                Decision(25, True, 1, 0),
                Decision(25, True, 0, 0),
                Decision(25, False, 0, 5),
            ],
        )

    def test_order_independent_and_deterministic(self) -> None:
        timestamps = [25, 0, 9, 25, 3, 10, 25]
        first = evaluate_fixed_window(self.config, timestamps)
        self.assertEqual(first, evaluate_fixed_window(self.config, sorted(timestamps)))
        self.assertEqual(first, evaluate_fixed_window(self.config, list(reversed(timestamps))))

    def test_rejects_malformed_timestamps(self) -> None:
        for timestamps in (None, 3, "12", [1, "2"], [-5], [2.5]):
            with self.subTest(timestamps=timestamps):
                with self.assertRaises(ValueError):
                    evaluate_fixed_window(self.config, timestamps)


if __name__ == "__main__":
    unittest.main()
