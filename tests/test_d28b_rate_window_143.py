import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d28b_rate_window_143 import (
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

BUCKET = TokenBucketConfig(capacity=3, refill_tokens=1, refill_interval=10)
WINDOW = FixedWindowConfig(limit=2, window=60)


class TestTokenBucket(unittest.TestCase):
    def test_no_state_starts_full(self) -> None:
        decision = evaluate_token_bucket(BUCKET, None, now=100)
        self.assertEqual(decision, RateDecision(True, 2, 0, TokenBucketState(2, 100)))

    def test_drains_then_denies_with_retry_after(self) -> None:
        decisions = replay_token_bucket(BUCKET, [0, 0, 0, 4])
        self.assertEqual([d.allowed for d in decisions], [True, True, True, False])
        self.assertEqual([d.remaining for d in decisions], [2, 1, 0, 0])
        self.assertEqual(decisions[-1].retry_after, 6)

    def test_refills_whole_intervals_only(self) -> None:
        empty = TokenBucketState(tokens=0, last_refill=0)
        self.assertFalse(evaluate_token_bucket(BUCKET, empty, now=9).allowed)
        decision = evaluate_token_bucket(BUCKET, empty, now=25)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.remaining, 1)
        # Partial progress toward the next token is kept.
        self.assertEqual(decision.state, TokenBucketState(1, 20))

    def test_refill_is_capped_at_capacity(self) -> None:
        decision = evaluate_token_bucket(BUCKET, TokenBucketState(1, 0), now=10_000)
        self.assertEqual(decision.remaining, 2)

    def test_multi_token_cost_and_retry_after(self) -> None:
        config = TokenBucketConfig(capacity=10, refill_tokens=2, refill_interval=5)
        decision = evaluate_token_bucket(config, TokenBucketState(1, 0), now=3, cost=6)
        self.assertFalse(decision.allowed)
        self.assertEqual(decision.remaining, 1)
        # Needs 5 more tokens -> 3 intervals -> available at t=15.
        self.assertEqual(decision.retry_after, 12)
        self.assertTrue(evaluate_token_bucket(config, decision.state, now=15, cost=6).allowed)
        self.assertFalse(evaluate_token_bucket(config, decision.state, now=14, cost=6).allowed)

    def test_cost_equal_to_capacity_boundary(self) -> None:
        decision = evaluate_token_bucket(BUCKET, None, now=0, cost=3)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.remaining, 0)

    def test_denied_request_does_not_consume(self) -> None:
        state = TokenBucketState(tokens=1, last_refill=0)
        decision = evaluate_token_bucket(BUCKET, state, now=0, cost=2)
        self.assertFalse(decision.allowed)
        self.assertEqual(decision.state, state)

    def test_invalid_config(self) -> None:
        for kwargs in (
            {"capacity": 0, "refill_tokens": 1, "refill_interval": 1},
            {"capacity": 1, "refill_tokens": 0, "refill_interval": 1},
            {"capacity": 1, "refill_tokens": 1, "refill_interval": 0},
            {"capacity": 1.5, "refill_tokens": 1, "refill_interval": 1},
            {"capacity": True, "refill_tokens": 1, "refill_interval": 1},
            {"capacity": "3", "refill_tokens": 1, "refill_interval": 1},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                TokenBucketConfig(**kwargs)  # type: ignore[arg-type]

    def test_invalid_state(self) -> None:
        for tokens, last_refill in ((-1, 0), (0, -1), (None, 0)):
            with self.subTest(tokens=tokens, last_refill=last_refill), self.assertRaises(ValueError):
                TokenBucketState(tokens, last_refill)  # type: ignore[arg-type]

    def test_invalid_evaluation_arguments(self) -> None:
        cases = (
            lambda: evaluate_token_bucket(BUCKET, None, now=-1),
            lambda: evaluate_token_bucket(BUCKET, None, now=1.0),  # type: ignore[arg-type]
            lambda: evaluate_token_bucket(BUCKET, None, now=0, cost=0),
            lambda: evaluate_token_bucket(BUCKET, None, now=0, cost=4),
            lambda: evaluate_token_bucket(BUCKET, TokenBucketState(4, 0), now=0),
            lambda: evaluate_token_bucket(BUCKET, TokenBucketState(1, 50), now=49),
            lambda: evaluate_token_bucket(BUCKET, FixedWindowState(0, 0), now=0),  # type: ignore[arg-type]
            lambda: evaluate_token_bucket(WINDOW, None, now=0),  # type: ignore[arg-type]
        )
        for index, call in enumerate(cases):
            with self.subTest(case=index), self.assertRaises(ValueError):
                call()

    def test_now_and_cost_are_keyword_only(self) -> None:
        with self.assertRaises(TypeError):
            evaluate_token_bucket(BUCKET, None, 0)  # type: ignore[misc]


class TestFixedWindow(unittest.TestCase):
    def test_counts_within_window_and_resets(self) -> None:
        decisions = replay_fixed_window(WINDOW, [0, 30, 59, 60, 119, 120])
        self.assertEqual(
            [(d.allowed, d.remaining, d.retry_after) for d in decisions],
            [(True, 1, 0), (True, 0, 0), (False, 0, 1), (True, 1, 0), (True, 0, 0), (True, 1, 0)],
        )
        self.assertEqual(decisions[-1].state, FixedWindowState(120, 1))

    def test_windows_are_aligned(self) -> None:
        decision = evaluate_fixed_window(WINDOW, None, now=125)
        self.assertEqual(decision.state, FixedWindowState(120, 1))

    def test_denied_request_does_not_count(self) -> None:
        state = FixedWindowState(window_start=0, count=2)
        decision = evaluate_fixed_window(WINDOW, state, now=10)
        self.assertFalse(decision.allowed)
        self.assertEqual(decision.retry_after, 50)
        self.assertEqual(decision.state, state)

    def test_cost_boundaries(self) -> None:
        self.assertTrue(evaluate_fixed_window(WINDOW, None, now=0, cost=2).allowed)
        state = FixedWindowState(window_start=0, count=1)
        self.assertFalse(evaluate_fixed_window(WINDOW, state, now=0, cost=2).allowed)

    def test_invalid_config_and_state(self) -> None:
        for build in (
            lambda: FixedWindowConfig(limit=0, window=1),
            lambda: FixedWindowConfig(limit=1, window=0),
            lambda: FixedWindowConfig(limit=False, window=1),  # type: ignore[arg-type]
            lambda: FixedWindowState(window_start=-1, count=0),
            lambda: FixedWindowState(window_start=0, count=-1),
        ):
            with self.subTest(build=build), self.assertRaises(ValueError):
                build()

    def test_invalid_evaluation_arguments(self) -> None:
        cases = (
            lambda: evaluate_fixed_window(WINDOW, None, now=-5),
            lambda: evaluate_fixed_window(WINDOW, None, now=0, cost=0),
            lambda: evaluate_fixed_window(WINDOW, None, now=0, cost=3),
            lambda: evaluate_fixed_window(WINDOW, FixedWindowState(30, 0), now=40),
            lambda: evaluate_fixed_window(WINDOW, FixedWindowState(0, 3), now=0),
            lambda: evaluate_fixed_window(WINDOW, FixedWindowState(120, 0), now=60),
            lambda: evaluate_fixed_window(WINDOW, TokenBucketState(0, 0), now=0),  # type: ignore[arg-type]
            lambda: evaluate_fixed_window(BUCKET, None, now=0),  # type: ignore[arg-type]
        )
        for index, call in enumerate(cases):
            with self.subTest(case=index), self.assertRaises(ValueError):
                call()


class TestReplay(unittest.TestCase):
    def test_empty_input(self) -> None:
        self.assertEqual(replay_token_bucket(BUCKET, []), [])
        self.assertEqual(replay_fixed_window(WINDOW, iter(())), [])

    def test_order_independent(self) -> None:
        timestamps = [65, 0, 59, 30, 10, 0]
        self.assertEqual(
            replay_token_bucket(BUCKET, timestamps),
            replay_token_bucket(BUCKET, sorted(timestamps)),
        )
        self.assertEqual(
            replay_fixed_window(WINDOW, timestamps),
            replay_fixed_window(WINDOW, reversed(timestamps)),
        )

    def test_continues_from_given_state(self) -> None:
        decisions = replay_fixed_window(WINDOW, [70], state=FixedWindowState(60, 2))
        self.assertFalse(decisions[0].allowed)

    def test_malformed_timestamps(self) -> None:
        for bad in ("123", [1, "2"], [1, -1], [True], None):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                replay_token_bucket(BUCKET, bad)  # type: ignore[arg-type]

    def test_results_are_frozen(self) -> None:
        (decision,) = replay_token_bucket(BUCKET, [0])
        with self.assertRaises(FrozenInstanceError):
            decision.allowed = False  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
