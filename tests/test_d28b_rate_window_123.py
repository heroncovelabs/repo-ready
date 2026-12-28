import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d28b_rate_window_123 import (
    FixedWindowConfig,
    FixedWindowState,
    TokenBucketConfig,
    TokenBucketState,
    evaluate_fixed_window,
    evaluate_token_bucket,
    replay_fixed_window,
    replay_token_bucket,
)

BUCKET = TokenBucketConfig(capacity=3, refill_amount=1, refill_interval=10)
WINDOW = FixedWindowConfig(limit=3, window=60)


class TestTokenBucket(unittest.TestCase):
    def test_new_bucket_starts_full(self) -> None:
        decision = evaluate_token_bucket(BUCKET, None, now=100)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.remaining, 2)
        self.assertEqual(decision.retry_after, 0)
        self.assertEqual(decision.state, TokenBucketState(tokens=2, last_refill=100))

    def test_exhausts_then_denies_with_retry_after(self) -> None:
        state = TokenBucketState(tokens=0, last_refill=0)
        decision = evaluate_token_bucket(BUCKET, state, now=4)
        self.assertFalse(decision.allowed)
        self.assertEqual(decision.remaining, 0)
        self.assertEqual(decision.retry_after, 6)
        self.assertEqual(decision.state, state)

    def test_refills_whole_intervals_only(self) -> None:
        state = TokenBucketState(tokens=0, last_refill=0)
        decision = evaluate_token_bucket(BUCKET, state, now=25)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.remaining, 1)
        self.assertEqual(decision.state, TokenBucketState(tokens=1, last_refill=20))

    def test_refill_is_capped_at_capacity(self) -> None:
        state = TokenBucketState(tokens=1, last_refill=0)
        decision = evaluate_token_bucket(BUCKET, state, now=1_000)
        self.assertEqual(decision.remaining, 2)
        self.assertEqual(decision.state, TokenBucketState(tokens=2, last_refill=1_000))

    def test_exact_interval_boundary_refills(self) -> None:
        state = TokenBucketState(tokens=0, last_refill=0)
        self.assertFalse(evaluate_token_bucket(BUCKET, state, now=9).allowed)
        self.assertTrue(evaluate_token_bucket(BUCKET, state, now=10).allowed)

    def test_retry_after_covers_multi_token_cost(self) -> None:
        state = TokenBucketState(tokens=0, last_refill=0)
        decision = evaluate_token_bucket(BUCKET, state, now=3, cost=3)
        self.assertFalse(decision.allowed)
        self.assertEqual(decision.retry_after, 27)
        self.assertTrue(evaluate_token_bucket(BUCKET, state, now=30, cost=3).allowed)

    def test_cost_equal_to_capacity_allowed(self) -> None:
        decision = evaluate_token_bucket(BUCKET, None, now=0, cost=3)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.remaining, 0)

    def test_replay_orders_events_and_chains_state(self) -> None:
        events = [(10, 1), (0, 1), (0, 1), (0, 1), (5, 1)]
        decisions = replay_token_bucket(BUCKET, events)
        self.assertEqual(
            [d.allowed for d in decisions], [True, True, True, False, True]
        )
        self.assertEqual([d.retry_after for d in decisions], [0, 0, 0, 5, 0])

    def test_replay_empty_events(self) -> None:
        self.assertEqual(replay_token_bucket(BUCKET, []), [])

    def test_replay_is_independent_of_input_order(self) -> None:
        events = [(7, 2), (0, 1), (3, 1), (21, 3)]
        self.assertEqual(
            replay_token_bucket(BUCKET, events),
            replay_token_bucket(BUCKET, sorted(events, reverse=True)),
        )

    def test_dataclasses_are_frozen(self) -> None:
        with self.assertRaises(FrozenInstanceError):
            BUCKET.capacity = 5  # type: ignore[misc]

    def test_invalid_config(self) -> None:
        with self.assertRaises(ValueError):
            TokenBucketConfig(capacity=0, refill_amount=1, refill_interval=1)
        with self.assertRaises(ValueError):
            TokenBucketConfig(capacity=1, refill_amount=0, refill_interval=1)
        with self.assertRaises(ValueError):
            TokenBucketConfig(capacity=1, refill_amount=1, refill_interval=-1)
        with self.assertRaises(TypeError):
            TokenBucketConfig(capacity=True, refill_amount=1, refill_interval=1)
        with self.assertRaises(TypeError):
            TokenBucketConfig(capacity=1.5, refill_amount=1, refill_interval=1)  # type: ignore[arg-type]

    def test_invalid_state(self) -> None:
        with self.assertRaises(ValueError):
            TokenBucketState(tokens=-1, last_refill=0)
        with self.assertRaises(TypeError):
            TokenBucketState(tokens="1", last_refill=0)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            evaluate_token_bucket(BUCKET, TokenBucketState(tokens=4, last_refill=0), now=0)
        with self.assertRaises(TypeError):
            evaluate_token_bucket(BUCKET, {"tokens": 1}, now=0)  # type: ignore[arg-type]

    def test_invalid_call_arguments(self) -> None:
        state = TokenBucketState(tokens=1, last_refill=50)
        with self.assertRaises(ValueError):
            evaluate_token_bucket(BUCKET, state, now=49)
        with self.assertRaises(ValueError):
            evaluate_token_bucket(BUCKET, None, now=-1)
        with self.assertRaises(ValueError):
            evaluate_token_bucket(BUCKET, None, now=0, cost=0)
        with self.assertRaises(ValueError):
            evaluate_token_bucket(BUCKET, None, now=0, cost=4)
        with self.assertRaises(TypeError):
            evaluate_token_bucket(BUCKET, None, now=1.0)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            evaluate_token_bucket(WINDOW, None, now=0)  # type: ignore[arg-type]

    def test_replay_rejects_malformed_events(self) -> None:
        with self.assertRaises(TypeError):
            replay_token_bucket(BUCKET, [(0, 1, 2)])  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            replay_token_bucket(BUCKET, [[0, 1]])  # type: ignore[list-item]
        with self.assertRaises(ValueError):
            replay_token_bucket(BUCKET, [(0, 0)])


class TestFixedWindow(unittest.TestCase):
    def test_new_window_counts_request(self) -> None:
        decision = evaluate_fixed_window(WINDOW, None, now=75)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.remaining, 2)
        self.assertEqual(decision.retry_after, 0)
        self.assertEqual(decision.state, FixedWindowState(window_start=60, count=1))

    def test_denies_over_limit_until_window_ends(self) -> None:
        state = FixedWindowState(window_start=60, count=3)
        decision = evaluate_fixed_window(WINDOW, state, now=100)
        self.assertFalse(decision.allowed)
        self.assertEqual(decision.remaining, 0)
        self.assertEqual(decision.retry_after, 20)
        self.assertEqual(decision.state, state)

    def test_window_boundary_resets_count(self) -> None:
        state = FixedWindowState(window_start=60, count=3)
        self.assertFalse(evaluate_fixed_window(WINDOW, state, now=119).allowed)
        decision = evaluate_fixed_window(WINDOW, state, now=120)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.state, FixedWindowState(window_start=120, count=1))

    def test_cost_filling_exactly_to_limit(self) -> None:
        state = FixedWindowState(window_start=0, count=1)
        decision = evaluate_fixed_window(WINDOW, state, now=0, cost=2)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.remaining, 0)
        self.assertFalse(evaluate_fixed_window(WINDOW, decision.state, now=59).allowed)

    def test_replay_orders_events_and_chains_state(self) -> None:
        events = [(61, 1), (1, 1), (2, 1), (3, 1), (4, 1)]
        decisions = replay_fixed_window(WINDOW, events)
        self.assertEqual(
            [d.allowed for d in decisions], [True, True, True, False, True]
        )
        self.assertEqual([d.retry_after for d in decisions], [0, 0, 0, 56, 0])
        self.assertEqual(decisions[-1].state, FixedWindowState(window_start=60, count=1))

    def test_replay_empty_events(self) -> None:
        self.assertEqual(replay_fixed_window(WINDOW, ()), [])

    def test_replay_from_existing_state(self) -> None:
        state = FixedWindowState(window_start=0, count=2)
        decisions = replay_fixed_window(WINDOW, [(10, 1), (20, 1)], state)
        self.assertEqual([d.allowed for d in decisions], [True, False])

    def test_invalid_config(self) -> None:
        with self.assertRaises(ValueError):
            FixedWindowConfig(limit=0, window=60)
        with self.assertRaises(ValueError):
            FixedWindowConfig(limit=1, window=0)
        with self.assertRaises(TypeError):
            FixedWindowConfig(limit=1, window=False)
        with self.assertRaises(TypeError):
            FixedWindowConfig(limit=None, window=60)  # type: ignore[arg-type]

    def test_invalid_state(self) -> None:
        with self.assertRaises(ValueError):
            FixedWindowState(window_start=-60, count=0)
        with self.assertRaises(ValueError):
            evaluate_fixed_window(WINDOW, FixedWindowState(window_start=30, count=0), now=40)
        with self.assertRaises(ValueError):
            evaluate_fixed_window(WINDOW, FixedWindowState(window_start=0, count=4), now=10)
        with self.assertRaises(ValueError):
            evaluate_fixed_window(WINDOW, FixedWindowState(window_start=120, count=0), now=60)
        with self.assertRaises(TypeError):
            evaluate_fixed_window(WINDOW, (0, 0), now=0)  # type: ignore[arg-type]

    def test_invalid_call_arguments(self) -> None:
        with self.assertRaises(ValueError):
            evaluate_fixed_window(WINDOW, None, now=0, cost=4)
        with self.assertRaises(ValueError):
            evaluate_fixed_window(WINDOW, None, now=0, cost=-1)
        with self.assertRaises(TypeError):
            evaluate_fixed_window(WINDOW, None, now="0")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            evaluate_fixed_window(BUCKET, None, now=0)  # type: ignore[arg-type]

    def test_replay_rejects_malformed_events(self) -> None:
        with self.assertRaises(TypeError):
            replay_fixed_window(WINDOW, [5])  # type: ignore[list-item]
        with self.assertRaises(ValueError):
            replay_fixed_window(WINDOW, [(-1, 1)])


if __name__ == "__main__":
    unittest.main()
