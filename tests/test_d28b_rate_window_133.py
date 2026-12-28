import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d28b_rate_window_133 import (
    FixedWindowConfig,
    FixedWindowDecision,
    FixedWindowState,
    TokenBucketConfig,
    TokenBucketDecision,
    TokenBucketState,
    evaluate_fixed_window,
    evaluate_token_bucket,
    initial_fixed_window_state,
    initial_token_bucket_state,
    replay_fixed_window,
    replay_token_bucket,
)

BUCKET = TokenBucketConfig(capacity=3, refill_amount=1, refill_interval_ms=100)
WINDOW = FixedWindowConfig(limit=2, window_ms=1000)


class TestTokenBucketConfigValidation(unittest.TestCase):
    def test_accepts_minimum_values(self) -> None:
        cfg = TokenBucketConfig(capacity=1, refill_amount=1, refill_interval_ms=1)
        self.assertEqual(cfg.capacity, 1)

    def test_rejects_non_int_fields(self) -> None:
        for bad in (1.0, "1", None, True, [1]):
            with self.subTest(value=bad):
                with self.assertRaises(TypeError):
                    TokenBucketConfig(capacity=bad, refill_amount=1, refill_interval_ms=1)
                with self.assertRaises(TypeError):
                    TokenBucketConfig(capacity=1, refill_amount=bad, refill_interval_ms=1)
                with self.assertRaises(TypeError):
                    TokenBucketConfig(capacity=1, refill_amount=1, refill_interval_ms=bad)

    def test_rejects_zero_and_negative(self) -> None:
        with self.assertRaises(ValueError):
            TokenBucketConfig(capacity=0, refill_amount=1, refill_interval_ms=1)
        with self.assertRaises(ValueError):
            TokenBucketConfig(capacity=1, refill_amount=0, refill_interval_ms=1)
        with self.assertRaises(ValueError):
            TokenBucketConfig(capacity=1, refill_amount=1, refill_interval_ms=-5)


class TestTokenBucketStateValidation(unittest.TestCase):
    def test_rejects_bad_fields(self) -> None:
        with self.assertRaises(ValueError):
            TokenBucketState(tokens=-1, last_refill_ms=0)
        with self.assertRaises(ValueError):
            TokenBucketState(tokens=0, last_refill_ms=-1)
        with self.assertRaises(TypeError):
            TokenBucketState(tokens=0.5, last_refill_ms=0)
        with self.assertRaises(TypeError):
            TokenBucketState(tokens=True, last_refill_ms=0)

    def test_dataclasses_are_frozen(self) -> None:
        state = TokenBucketState(tokens=1, last_refill_ms=0)
        with self.assertRaises(FrozenInstanceError):
            state.tokens = 2  # type: ignore[misc]


class TestInitialTokenBucketState(unittest.TestCase):
    def test_starts_full_at_now(self) -> None:
        self.assertEqual(
            initial_token_bucket_state(BUCKET, 50),
            TokenBucketState(tokens=3, last_refill_ms=50),
        )

    def test_rejects_wrong_types(self) -> None:
        with self.assertRaises(TypeError):
            initial_token_bucket_state({"capacity": 3}, 0)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            initial_token_bucket_state(BUCKET, 1.0)
        with self.assertRaises(ValueError):
            initial_token_bucket_state(BUCKET, -1)


class TestEvaluateTokenBucket(unittest.TestCase):
    def test_allows_until_empty_then_denies(self) -> None:
        state = initial_token_bucket_state(BUCKET, 0)
        results: list[TokenBucketDecision] = []
        for _ in range(4):
            decision = evaluate_token_bucket(state, BUCKET, 0)
            results.append(decision)
            state = decision.state
        self.assertEqual([d.allowed for d in results], [True, True, True, False])
        self.assertEqual(results[3].state, TokenBucketState(tokens=0, last_refill_ms=0))
        self.assertEqual(results[3].retry_after_ms, 100)

    def test_refills_whole_intervals_only(self) -> None:
        state = TokenBucketState(tokens=0, last_refill_ms=0)
        partial = evaluate_token_bucket(state, BUCKET, 99)
        self.assertFalse(partial.allowed)
        self.assertEqual(partial.retry_after_ms, 1)
        self.assertEqual(partial.state.last_refill_ms, 0)
        full = evaluate_token_bucket(state, BUCKET, 100)
        self.assertTrue(full.allowed)
        self.assertEqual(full.state, TokenBucketState(tokens=0, last_refill_ms=100))

    def test_refill_clock_keeps_remainder(self) -> None:
        state = TokenBucketState(tokens=0, last_refill_ms=0)
        decision = evaluate_token_bucket(state, BUCKET, 250)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.state, TokenBucketState(tokens=1, last_refill_ms=200))

    def test_full_bucket_resets_clock_to_now(self) -> None:
        state = TokenBucketState(tokens=2, last_refill_ms=0)
        decision = evaluate_token_bucket(state, BUCKET, 1000)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.state, TokenBucketState(tokens=2, last_refill_ms=1000))

    def test_never_exceeds_capacity(self) -> None:
        state = TokenBucketState(tokens=0, last_refill_ms=0)
        decision = evaluate_token_bucket(state, BUCKET, 10**12)
        self.assertEqual(decision.state.tokens, 2)

    def test_multi_token_cost(self) -> None:
        state = initial_token_bucket_state(BUCKET, 0)
        ok = evaluate_token_bucket(state, BUCKET, 0, cost=3)
        self.assertTrue(ok.allowed)
        self.assertEqual(ok.state.tokens, 0)
        denied = evaluate_token_bucket(state.__class__(tokens=1, last_refill_ms=0), BUCKET, 0, cost=3)
        self.assertFalse(denied.allowed)
        self.assertEqual(denied.retry_after_ms, 200)
        self.assertEqual(denied.state.tokens, 1)

    def test_retry_after_uses_refill_amount(self) -> None:
        cfg = TokenBucketConfig(capacity=10, refill_amount=4, refill_interval_ms=100)
        state = TokenBucketState(tokens=0, last_refill_ms=0)
        decision = evaluate_token_bucket(state, cfg, 0, cost=9)
        self.assertFalse(decision.allowed)
        self.assertEqual(decision.retry_after_ms, 300)

    def test_retry_after_is_exact_wait(self) -> None:
        state = TokenBucketState(tokens=0, last_refill_ms=0)
        denied = evaluate_token_bucket(state, BUCKET, 40)
        self.assertEqual(denied.retry_after_ms, 60)
        ok = evaluate_token_bucket(state, BUCKET, 40 + denied.retry_after_ms)
        self.assertTrue(ok.allowed)

    def test_rejects_time_going_backwards(self) -> None:
        state = TokenBucketState(tokens=1, last_refill_ms=500)
        with self.assertRaises(ValueError):
            evaluate_token_bucket(state, BUCKET, 499)

    def test_rejects_tokens_above_capacity(self) -> None:
        state = TokenBucketState(tokens=4, last_refill_ms=0)
        with self.assertRaises(ValueError):
            evaluate_token_bucket(state, BUCKET, 0)

    def test_rejects_cost_above_capacity(self) -> None:
        state = initial_token_bucket_state(BUCKET, 0)
        with self.assertRaises(ValueError):
            evaluate_token_bucket(state, BUCKET, 0, cost=4)

    def test_rejects_invalid_arguments(self) -> None:
        state = initial_token_bucket_state(BUCKET, 0)
        with self.assertRaises(TypeError):
            evaluate_token_bucket(None, BUCKET, 0)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            evaluate_token_bucket(state, None, 0)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            evaluate_token_bucket(state, BUCKET, "0")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            evaluate_token_bucket(state, BUCKET, 0, cost=1.0)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            evaluate_token_bucket(state, BUCKET, 0, cost=0)
        with self.assertRaises(ValueError):
            evaluate_token_bucket(state, BUCKET, -1)

    def test_huge_integers_do_not_overflow(self) -> None:
        huge = 10**400
        state = TokenBucketState(tokens=0, last_refill_ms=0)
        decision = evaluate_token_bucket(state, BUCKET, huge)
        self.assertEqual(decision.state.tokens, 2)
        self.assertEqual(decision.state.last_refill_ms, huge)


class TestFixedWindowValidation(unittest.TestCase):
    def test_config_rejects_bad_values(self) -> None:
        with self.assertRaises(TypeError):
            FixedWindowConfig(limit=2.0, window_ms=10)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            FixedWindowConfig(limit=0, window_ms=10)
        with self.assertRaises(ValueError):
            FixedWindowConfig(limit=1, window_ms=0)

    def test_state_rejects_bad_values(self) -> None:
        with self.assertRaises(ValueError):
            FixedWindowState(window_start_ms=-1, count=0)
        with self.assertRaises(ValueError):
            FixedWindowState(window_start_ms=0, count=-1)
        with self.assertRaises(TypeError):
            FixedWindowState(window_start_ms=0, count=None)  # type: ignore[arg-type]

    def test_initial_state_is_aligned(self) -> None:
        self.assertEqual(
            initial_fixed_window_state(WINDOW, 2500),
            FixedWindowState(window_start_ms=2000, count=0),
        )
        with self.assertRaises(TypeError):
            initial_fixed_window_state(None, 0)  # type: ignore[arg-type]


class TestEvaluateFixedWindow(unittest.TestCase):
    def test_allows_up_to_limit_then_denies(self) -> None:
        state = initial_fixed_window_state(WINDOW, 0)
        first = evaluate_fixed_window(state, WINDOW, 0)
        self.assertEqual(first, FixedWindowDecision(True, FixedWindowState(0, 1), 1, 0))
        second = evaluate_fixed_window(first.state, WINDOW, 10)
        self.assertEqual(second, FixedWindowDecision(True, FixedWindowState(0, 2), 0, 0))
        third = evaluate_fixed_window(second.state, WINDOW, 999)
        self.assertEqual(third, FixedWindowDecision(False, FixedWindowState(0, 2), 0, 1))

    def test_window_boundary_resets_count(self) -> None:
        full = FixedWindowState(window_start_ms=0, count=2)
        still = evaluate_fixed_window(full, WINDOW, 999)
        self.assertFalse(still.allowed)
        reset = evaluate_fixed_window(full, WINDOW, 1000)
        self.assertTrue(reset.allowed)
        self.assertEqual(reset.state, FixedWindowState(window_start_ms=1000, count=1))

    def test_skipping_many_windows_resets(self) -> None:
        full = FixedWindowState(window_start_ms=0, count=2)
        decision = evaluate_fixed_window(full, WINDOW, 10**9 + 5)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.state.window_start_ms, 10**9)

    def test_multi_unit_cost(self) -> None:
        state = initial_fixed_window_state(WINDOW, 0)
        ok = evaluate_fixed_window(state, WINDOW, 0, cost=2)
        self.assertTrue(ok.allowed)
        self.assertEqual(ok.remaining, 0)
        partial = FixedWindowState(window_start_ms=0, count=1)
        denied = evaluate_fixed_window(partial, WINDOW, 0, cost=2)
        self.assertFalse(denied.allowed)
        self.assertEqual(denied.state.count, 1)
        self.assertEqual(denied.remaining, 1)

    def test_rejects_misaligned_state(self) -> None:
        state = FixedWindowState(window_start_ms=500, count=0)
        with self.assertRaises(ValueError):
            evaluate_fixed_window(state, WINDOW, 600)

    def test_rejects_count_above_limit(self) -> None:
        state = FixedWindowState(window_start_ms=0, count=3)
        with self.assertRaises(ValueError):
            evaluate_fixed_window(state, WINDOW, 0)

    def test_rejects_time_going_backwards(self) -> None:
        state = FixedWindowState(window_start_ms=1000, count=0)
        with self.assertRaises(ValueError):
            evaluate_fixed_window(state, WINDOW, 999)

    def test_rejects_cost_above_limit(self) -> None:
        state = initial_fixed_window_state(WINDOW, 0)
        with self.assertRaises(ValueError):
            evaluate_fixed_window(state, WINDOW, 0, cost=3)

    def test_rejects_invalid_arguments(self) -> None:
        state = initial_fixed_window_state(WINDOW, 0)
        with self.assertRaises(TypeError):
            evaluate_fixed_window([], WINDOW, 0)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            evaluate_fixed_window(state, {}, 0)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            evaluate_fixed_window(state, WINDOW, None)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            evaluate_fixed_window(state, WINDOW, 0, cost=0)
        with self.assertRaises(TypeError):
            evaluate_fixed_window(state, WINDOW, 0, cost=False)  # type: ignore[arg-type]


class TestReplay(unittest.TestCase):
    def test_token_bucket_replay_matches_manual_steps(self) -> None:
        decisions = replay_token_bucket(BUCKET, [0, 0, 0, 0, 100])
        self.assertEqual(tuple(d.allowed for d in decisions), (True, True, True, False, True))
        self.assertEqual(decisions[3].retry_after_ms, 100)

    def test_fixed_window_replay(self) -> None:
        decisions = replay_fixed_window(WINDOW, [0, 500, 900, 1000])
        self.assertEqual(tuple(d.allowed for d in decisions), (True, True, False, True))

    def test_empty_sequence_returns_empty_tuple(self) -> None:
        self.assertEqual(replay_token_bucket(BUCKET, []), ())
        self.assertEqual(replay_fixed_window(WINDOW, ()), ())

    def test_empty_sequence_still_validates_state(self) -> None:
        with self.assertRaises(TypeError):
            replay_fixed_window(WINDOW, [], state="bad")  # type: ignore[arg-type]

    def test_replay_accepts_explicit_state(self) -> None:
        state = TokenBucketState(tokens=0, last_refill_ms=0)
        decisions = replay_token_bucket(BUCKET, [100], state=state)
        self.assertTrue(decisions[0].allowed)

    def test_rejects_out_of_order_timestamps(self) -> None:
        with self.assertRaises(ValueError):
            replay_token_bucket(BUCKET, [100, 99])
        with self.assertRaises(ValueError):
            replay_fixed_window(WINDOW, [5, 4])

    def test_equal_timestamps_are_allowed(self) -> None:
        decisions = replay_fixed_window(WINDOW, [7, 7, 7])
        self.assertEqual(tuple(d.allowed for d in decisions), (True, True, False))

    def test_rejects_non_sequence_and_bad_elements(self) -> None:
        with self.assertRaises(TypeError):
            replay_token_bucket(BUCKET, None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            replay_token_bucket(BUCKET, {0: 1})  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            replay_fixed_window(WINDOW, [0, 1.5])  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            replay_fixed_window(WINDOW, [0, [1]])  # type: ignore[list-item]
        with self.assertRaises(ValueError):
            replay_fixed_window(WINDOW, [0, -1])

    def test_rejects_wrong_config_type(self) -> None:
        with self.assertRaises(TypeError):
            replay_token_bucket(WINDOW, [0])  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            replay_fixed_window(BUCKET, [0])  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
