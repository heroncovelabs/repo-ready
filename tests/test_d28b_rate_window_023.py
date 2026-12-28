import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d28b_rate_window_023 import (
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
WINDOW = FixedWindowConfig(limit=2, window=60)


class TestTokenBucket(unittest.TestCase):
    def test_fresh_bucket_starts_full(self) -> None:
        decision = evaluate_token_bucket(BUCKET, None, 100)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.remaining, 2)
        self.assertEqual(decision.retry_after, 0)
        self.assertEqual(decision.state, TokenBucketState(tokens=2, last_refill=100))

    def test_denies_when_empty_with_retry_after(self) -> None:
        state = TokenBucketState(tokens=0, last_refill=100)
        decision = evaluate_token_bucket(BUCKET, state, 104)
        self.assertFalse(decision.allowed)
        self.assertEqual(decision.remaining, 0)
        self.assertEqual(decision.retry_after, 6)
        self.assertEqual(decision.state, state)

    def test_refill_boundary(self) -> None:
        state = TokenBucketState(tokens=0, last_refill=100)
        self.assertFalse(evaluate_token_bucket(BUCKET, state, 109).allowed)
        decision = evaluate_token_bucket(BUCKET, state, 110)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.state, TokenBucketState(tokens=0, last_refill=110))

    def test_partial_interval_progress_is_kept(self) -> None:
        state = TokenBucketState(tokens=0, last_refill=100)
        decision = evaluate_token_bucket(BUCKET, state, 115)
        self.assertEqual(decision.state, TokenBucketState(tokens=0, last_refill=110))
        self.assertTrue(evaluate_token_bucket(BUCKET, decision.state, 120).allowed)

    def test_refill_caps_at_capacity(self) -> None:
        state = TokenBucketState(tokens=1, last_refill=0)
        decision = evaluate_token_bucket(BUCKET, state, 1000)
        self.assertEqual(decision.remaining, 2)
        self.assertEqual(decision.state, TokenBucketState(tokens=2, last_refill=1000))

    def test_cost_and_multi_interval_retry(self) -> None:
        config = TokenBucketConfig(capacity=10, refill_amount=2, refill_interval=5)
        state = TokenBucketState(tokens=1, last_refill=0)
        decision = evaluate_token_bucket(config, state, 3, cost=6)
        self.assertFalse(decision.allowed)
        self.assertEqual(decision.retry_after, 12)
        self.assertTrue(evaluate_token_bucket(config, state, 15, cost=6).allowed)
        self.assertTrue(evaluate_token_bucket(config, None, 0, cost=10).allowed)

    def test_replay_sorts_timestamps(self) -> None:
        forward = replay_token_bucket(BUCKET, [0, 1, 2, 3, 10, 11])
        shuffled = replay_token_bucket(BUCKET, [11, 3, 0, 10, 2, 1])
        self.assertEqual(forward, shuffled)
        self.assertEqual([d.at for d in forward], [0, 1, 2, 3, 10, 11])
        self.assertEqual([d.allowed for d in forward], [True, True, True, False, True, False])

    def test_replay_empty_and_generator(self) -> None:
        self.assertEqual(replay_token_bucket(BUCKET, []), [])
        decisions = replay_token_bucket(BUCKET, (t for t in (5, 0)))
        self.assertEqual([d.at for d in decisions], [0, 5])

    def test_replay_continues_from_state(self) -> None:
        state = TokenBucketState(tokens=0, last_refill=0)
        decisions = replay_token_bucket(BUCKET, [5, 10], state=state)
        self.assertEqual([d.allowed for d in decisions], [False, True])

    def test_invalid_config(self) -> None:
        for kwargs in (
            {"capacity": 0, "refill_amount": 1, "refill_interval": 1},
            {"capacity": 1, "refill_amount": 0, "refill_interval": 1},
            {"capacity": 1, "refill_amount": 1, "refill_interval": 0},
            {"capacity": 1.5, "refill_amount": 1, "refill_interval": 1},
            {"capacity": True, "refill_amount": 1, "refill_interval": 1},
            {"capacity": "3", "refill_amount": 1, "refill_interval": 1},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                TokenBucketConfig(**kwargs)  # type: ignore[arg-type]

    def test_invalid_state(self) -> None:
        for tokens, last in ((-1, 0), (0, -1), (None, 0)):
            with self.subTest(tokens=tokens, last=last), self.assertRaises(ValueError):
                TokenBucketState(tokens=tokens, last_refill=last)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            evaluate_token_bucket(BUCKET, TokenBucketState(tokens=4, last_refill=0), 0)

    def test_invalid_request(self) -> None:
        state = TokenBucketState(tokens=1, last_refill=50)
        for now, cost in ((-1, 1), (1.0, 1), (60, 0), (60, 4), (60, False)):
            with self.subTest(now=now, cost=cost), self.assertRaises(ValueError):
                evaluate_token_bucket(BUCKET, state, now, cost=cost)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            evaluate_token_bucket(BUCKET, state, 49)
        with self.assertRaises(ValueError):
            replay_token_bucket(BUCKET, [1, "2"])  # type: ignore[list-item]

    def test_cost_is_keyword_only(self) -> None:
        with self.assertRaises(TypeError):
            evaluate_token_bucket(BUCKET, None, 0, 1)  # type: ignore[misc]


class TestFixedWindow(unittest.TestCase):
    def test_fresh_window(self) -> None:
        decision = evaluate_fixed_window(WINDOW, None, 125)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.remaining, 1)
        self.assertEqual(decision.retry_after, 0)
        self.assertEqual(decision.state, FixedWindowState(window_start=120, count=1))

    def test_denies_over_limit_until_next_window(self) -> None:
        state = FixedWindowState(window_start=120, count=2)
        decision = evaluate_fixed_window(WINDOW, state, 150)
        self.assertFalse(decision.allowed)
        self.assertEqual(decision.remaining, 0)
        self.assertEqual(decision.retry_after, 30)
        self.assertEqual(decision.state, state)

    def test_window_boundaries(self) -> None:
        state = FixedWindowState(window_start=120, count=2)
        self.assertFalse(evaluate_fixed_window(WINDOW, state, 179).allowed)
        decision = evaluate_fixed_window(WINDOW, state, 180)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.state, FixedWindowState(window_start=180, count=1))
        self.assertEqual(evaluate_fixed_window(WINDOW, None, 0).state.window_start, 0)

    def test_cost_fills_window_exactly(self) -> None:
        decision = evaluate_fixed_window(WINDOW, None, 10, cost=2)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.remaining, 0)
        denied = evaluate_fixed_window(WINDOW, FixedWindowState(window_start=0, count=1), 10, cost=2)
        self.assertFalse(denied.allowed)
        self.assertEqual(denied.remaining, 1)

    def test_replay_sorts_timestamps(self) -> None:
        forward = replay_fixed_window(WINDOW, [0, 10, 59, 60, 61, 119])
        shuffled = replay_fixed_window(WINDOW, [119, 61, 60, 59, 10, 0])
        self.assertEqual(forward, shuffled)
        self.assertEqual([d.allowed for d in forward], [True, True, False, True, True, False])
        self.assertEqual([d.retry_after for d in forward], [0, 0, 1, 0, 0, 1])

    def test_replay_empty(self) -> None:
        self.assertEqual(replay_fixed_window(WINDOW, []), [])

    def test_invalid_config(self) -> None:
        for limit, window in ((0, 60), (1, 0), (1, -5), (2.0, 60), (True, 60)):
            with self.subTest(limit=limit, window=window), self.assertRaises(ValueError):
                FixedWindowConfig(limit=limit, window=window)  # type: ignore[arg-type]

    def test_invalid_state(self) -> None:
        for start, count in ((-60, 0), (0, -1), (0, "1")):
            with self.subTest(start=start, count=count), self.assertRaises(ValueError):
                FixedWindowState(window_start=start, count=count)  # type: ignore[arg-type]
        for state in (
            FixedWindowState(window_start=30, count=0),
            FixedWindowState(window_start=0, count=3),
        ):
            with self.subTest(state=state), self.assertRaises(ValueError):
                evaluate_fixed_window(WINDOW, state, 30)

    def test_invalid_request(self) -> None:
        for now, cost in ((-1, 1), ("5", 1), (5, 0), (5, 3), (5, None)):
            with self.subTest(now=now, cost=cost), self.assertRaises(ValueError):
                evaluate_fixed_window(WINDOW, None, now, cost=cost)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            evaluate_fixed_window(WINDOW, FixedWindowState(window_start=120, count=0), 119)

    def test_dataclasses_are_frozen(self) -> None:
        decision = evaluate_fixed_window(WINDOW, None, 0)
        with self.assertRaises(FrozenInstanceError):
            decision.allowed = False  # type: ignore[misc]
        with self.assertRaises(FrozenInstanceError):
            BUCKET.capacity = 9  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
