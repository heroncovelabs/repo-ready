import unittest
from fractions import Fraction

from repo_ready.d28b_rate_window_073 import (
    FixedWindowConfig,
    FixedWindowState,
    TokenBucketConfig,
    TokenBucketState,
    evaluate_fixed_window,
    evaluate_token_bucket,
    initial_fixed_window_state,
    initial_token_bucket_state,
)

BUCKET = TokenBucketConfig(capacity=3, refill_tokens=1, refill_period_ms=100)
WINDOW = FixedWindowConfig(limit=2, window_ms=1000)
WINDOW_STATE_FOR_TYPE_TEST = FixedWindowState(window_start_ms=0, count=0)
BUCKET_STATE_FOR_TYPE_TEST = TokenBucketState(tokens=Fraction(1), updated_at_ms=0)


class TestTokenBucketConfigValidation(unittest.TestCase):
    def test_rejects_non_positive_fields(self) -> None:
        for kwargs in (
            {"capacity": 0, "refill_tokens": 1, "refill_period_ms": 1},
            {"capacity": 1, "refill_tokens": 0, "refill_period_ms": 1},
            {"capacity": 1, "refill_tokens": 1, "refill_period_ms": 0},
        ):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    TokenBucketConfig(**kwargs)

    def test_rejects_non_int_and_bool(self) -> None:
        for value in (True, 1.0, "1", None):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    TokenBucketConfig(capacity=value, refill_tokens=1, refill_period_ms=1)


class TestTokenBucketStateValidation(unittest.TestCase):
    def test_rejects_float_tokens(self) -> None:
        with self.assertRaises(ValueError):
            TokenBucketState(tokens=1.0, updated_at_ms=0)  # type: ignore[arg-type]

    def test_rejects_negative_tokens(self) -> None:
        with self.assertRaises(ValueError):
            TokenBucketState(tokens=Fraction(-1), updated_at_ms=0)

    def test_rejects_negative_time(self) -> None:
        with self.assertRaises(ValueError):
            TokenBucketState(tokens=Fraction(0), updated_at_ms=-1)

    def test_rejects_bool_time(self) -> None:
        with self.assertRaises(ValueError):
            TokenBucketState(tokens=Fraction(0), updated_at_ms=False)


class TestTokenBucketEvaluate(unittest.TestCase):
    def test_initial_state_is_full(self) -> None:
        state = initial_token_bucket_state(BUCKET, 50)
        self.assertEqual(state.tokens, Fraction(3))
        self.assertEqual(state.updated_at_ms, 50)

    def test_initial_state_rejects_negative_time(self) -> None:
        with self.assertRaises(ValueError):
            initial_token_bucket_state(BUCKET, -5)

    def test_allows_until_empty_then_denies(self) -> None:
        state = initial_token_bucket_state(BUCKET, 0)
        for _ in range(3):
            decision = evaluate_token_bucket(BUCKET, state, 0)
            self.assertTrue(decision.allowed)
            self.assertEqual(decision.retry_after_ms, 0)
            state = decision.state
        decision = evaluate_token_bucket(BUCKET, state, 0)
        self.assertFalse(decision.allowed)
        self.assertEqual(decision.retry_after_ms, 100)
        self.assertEqual(decision.state.tokens, Fraction(0))

    def test_denied_does_not_consume(self) -> None:
        state = TokenBucketState(tokens=Fraction(0), updated_at_ms=0)
        decision = evaluate_token_bucket(BUCKET, state, 0)
        self.assertFalse(decision.allowed)
        self.assertEqual(decision.state.tokens, Fraction(0))

    def test_partial_refill_is_exact(self) -> None:
        state = TokenBucketState(tokens=Fraction(0), updated_at_ms=0)
        decision = evaluate_token_bucket(BUCKET, state, 50)
        self.assertFalse(decision.allowed)
        self.assertEqual(decision.state.tokens, Fraction(1, 2))
        self.assertEqual(decision.retry_after_ms, 50)
        decision = evaluate_token_bucket(BUCKET, decision.state, 100)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.state.tokens, Fraction(0))

    def test_partial_refill_retry_after_is_exact(self) -> None:
        state = TokenBucketState(tokens=Fraction(1, 2), updated_at_ms=0)
        decision = evaluate_token_bucket(BUCKET, state, 0)
        self.assertFalse(decision.allowed)
        self.assertEqual(decision.retry_after_ms, 50)

    def test_refill_caps_at_capacity(self) -> None:
        state = TokenBucketState(tokens=Fraction(0), updated_at_ms=0)
        decision = evaluate_token_bucket(BUCKET, state, 10_000)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.state.tokens, Fraction(2))

    def test_retry_after_rounds_up(self) -> None:
        config = TokenBucketConfig(capacity=1, refill_tokens=3, refill_period_ms=10)
        state = TokenBucketState(tokens=Fraction(0), updated_at_ms=0)
        decision = evaluate_token_bucket(config, state, 0)
        # deficit 1 token at 3 tokens / 10 ms -> 10/3 ms, rounded up to 4.
        self.assertEqual(decision.retry_after_ms, 4)

    def test_cost_greater_than_one(self) -> None:
        state = initial_token_bucket_state(BUCKET, 0)
        decision = evaluate_token_bucket(BUCKET, state, 0, cost=2)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.state.tokens, Fraction(1))
        decision = evaluate_token_bucket(BUCKET, decision.state, 0, cost=2)
        self.assertFalse(decision.allowed)
        self.assertEqual(decision.retry_after_ms, 100)

    def test_cost_equal_to_capacity_allowed_when_full(self) -> None:
        state = initial_token_bucket_state(BUCKET, 0)
        decision = evaluate_token_bucket(BUCKET, state, 0, cost=3)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.state.tokens, Fraction(0))

    def test_rejects_cost_above_capacity(self) -> None:
        state = initial_token_bucket_state(BUCKET, 0)
        with self.assertRaises(ValueError):
            evaluate_token_bucket(BUCKET, state, 0, cost=4)

    def test_rejects_invalid_cost(self) -> None:
        state = initial_token_bucket_state(BUCKET, 0)
        for cost in (0, -1, 1.0, True, "1"):
            with self.subTest(cost=cost):
                with self.assertRaises(ValueError):
                    evaluate_token_bucket(BUCKET, state, 0, cost=cost)

    def test_rejects_time_going_backwards(self) -> None:
        state = TokenBucketState(tokens=Fraction(1), updated_at_ms=100)
        with self.assertRaises(ValueError):
            evaluate_token_bucket(BUCKET, state, 99)

    def test_rejects_invalid_now(self) -> None:
        state = initial_token_bucket_state(BUCKET, 0)
        for now in (-1, 1.5, None, True):
            with self.subTest(now=now):
                with self.assertRaises(ValueError):
                    evaluate_token_bucket(BUCKET, state, now)  # type: ignore[arg-type]

    def test_rejects_wrong_types_for_config_and_state(self) -> None:
        state = initial_token_bucket_state(BUCKET, 0)
        with self.assertRaises(ValueError):
            evaluate_token_bucket("bucket", state, 0)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            evaluate_token_bucket(BUCKET, WINDOW_STATE_FOR_TYPE_TEST, 0)  # type: ignore[arg-type]

    def test_is_deterministic(self) -> None:
        state = initial_token_bucket_state(BUCKET, 0)
        first = evaluate_token_bucket(BUCKET, state, 37, cost=2)
        second = evaluate_token_bucket(BUCKET, state, 37, cost=2)
        self.assertEqual(first, second)



class TestFixedWindowValidation(unittest.TestCase):
    def test_rejects_non_positive_config(self) -> None:
        with self.assertRaises(ValueError):
            FixedWindowConfig(limit=0, window_ms=1)
        with self.assertRaises(ValueError):
            FixedWindowConfig(limit=1, window_ms=0)

    def test_rejects_non_int_config(self) -> None:
        with self.assertRaises(ValueError):
            FixedWindowConfig(limit=2.0, window_ms=1)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            FixedWindowConfig(limit=True, window_ms=1)

    def test_state_rejects_negative_count_and_start(self) -> None:
        with self.assertRaises(ValueError):
            FixedWindowState(window_start_ms=0, count=-1)
        with self.assertRaises(ValueError):
            FixedWindowState(window_start_ms=-1, count=0)


class TestFixedWindowEvaluate(unittest.TestCase):
    def test_initial_state_aligned_to_window(self) -> None:
        state = initial_fixed_window_state(WINDOW, 2750)
        self.assertEqual(state, FixedWindowState(window_start_ms=2000, count=0))

    def test_allows_up_to_limit_then_denies(self) -> None:
        state = initial_fixed_window_state(WINDOW, 0)
        first = evaluate_fixed_window(WINDOW, state, 10)
        self.assertTrue(first.allowed)
        self.assertEqual(first.remaining, 1)
        second = evaluate_fixed_window(WINDOW, first.state, 20)
        self.assertTrue(second.allowed)
        self.assertEqual(second.remaining, 0)
        third = evaluate_fixed_window(WINDOW, second.state, 30)
        self.assertFalse(third.allowed)
        self.assertEqual(third.remaining, 0)
        self.assertEqual(third.retry_after_ms, 970)
        self.assertEqual(third.state.count, 2)

    def test_denied_does_not_increment(self) -> None:
        state = FixedWindowState(window_start_ms=0, count=2)
        decision = evaluate_fixed_window(WINDOW, state, 500)
        self.assertFalse(decision.allowed)
        self.assertEqual(decision.state.count, 2)

    def test_window_rollover_resets_count(self) -> None:
        state = FixedWindowState(window_start_ms=0, count=2)
        decision = evaluate_fixed_window(WINDOW, state, 1000)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.state, FixedWindowState(window_start_ms=1000, count=1))
        self.assertEqual(decision.remaining, 1)

    def test_boundary_last_ms_of_window_still_same_window(self) -> None:
        state = FixedWindowState(window_start_ms=0, count=2)
        decision = evaluate_fixed_window(WINDOW, state, 999)
        self.assertFalse(decision.allowed)
        self.assertEqual(decision.retry_after_ms, 1)

    def test_cost_units(self) -> None:
        state = initial_fixed_window_state(WINDOW, 0)
        decision = evaluate_fixed_window(WINDOW, state, 0, cost=2)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.remaining, 0)
        decision = evaluate_fixed_window(WINDOW, decision.state, 0, cost=1)
        self.assertFalse(decision.allowed)

    def test_rejects_cost_above_limit(self) -> None:
        state = initial_fixed_window_state(WINDOW, 0)
        with self.assertRaises(ValueError):
            evaluate_fixed_window(WINDOW, state, 0, cost=3)

    def test_rejects_invalid_cost(self) -> None:
        state = initial_fixed_window_state(WINDOW, 0)
        for cost in (0, -2, 1.0, False):
            with self.subTest(cost=cost):
                with self.assertRaises(ValueError):
                    evaluate_fixed_window(WINDOW, state, 0, cost=cost)

    def test_rejects_time_going_backwards(self) -> None:
        state = FixedWindowState(window_start_ms=1000, count=0)
        with self.assertRaises(ValueError):
            evaluate_fixed_window(WINDOW, state, 999)

    def test_rejects_invalid_now(self) -> None:
        state = initial_fixed_window_state(WINDOW, 0)
        for now in (-1, 0.5, None):
            with self.subTest(now=now):
                with self.assertRaises(ValueError):
                    evaluate_fixed_window(WINDOW, state, now)  # type: ignore[arg-type]

    def test_rejects_wrong_types_for_config_and_state(self) -> None:
        with self.assertRaises(ValueError):
            evaluate_fixed_window(BUCKET, initial_fixed_window_state(WINDOW, 0), 0)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            evaluate_fixed_window(WINDOW, BUCKET_STATE_FOR_TYPE_TEST, 0)  # type: ignore[arg-type]

    def test_is_deterministic(self) -> None:
        state = FixedWindowState(window_start_ms=0, count=1)
        self.assertEqual(
            evaluate_fixed_window(WINDOW, state, 400),
            evaluate_fixed_window(WINDOW, state, 400),
        )



if __name__ == "__main__":
    unittest.main()
