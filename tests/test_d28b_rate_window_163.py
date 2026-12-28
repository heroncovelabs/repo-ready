import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d28b_rate_window_163 import (
    FixedWindowConfig,
    FixedWindowState,
    RateDecision,
    RateRequest,
    TokenBucketConfig,
    TokenBucketState,
    evaluate_fixed_window,
    evaluate_token_bucket,
    fixed_window_step,
    token_bucket_step,
)


def requests(*timestamps: int) -> list[RateRequest]:
    return [RateRequest(t) for t in timestamps]


class TestValidation(unittest.TestCase):
    def test_request_rejects_bad_values(self) -> None:
        for kwargs in (
            {"timestamp": -1},
            {"timestamp": 1.5},
            {"timestamp": True},
            {"timestamp": "0"},
            {"timestamp": 0, "cost": 0},
            {"timestamp": 0, "cost": None},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                RateRequest(**kwargs)  # type: ignore[arg-type]

    def test_configs_reject_non_positive_values(self) -> None:
        for args in ((0, 1, 1), (1, 0, 1), (1, 1, 0), (1, 1, -5), (1.0, 1, 1)):
            with self.subTest(args=args), self.assertRaises(ValueError):
                TokenBucketConfig(*args)  # type: ignore[arg-type]
        for args in ((0, 1), (1, 0), (False, 1), (1, "10")):
            with self.subTest(args=args), self.assertRaises(ValueError):
                FixedWindowConfig(*args)  # type: ignore[arg-type]

    def test_states_reject_negative_values(self) -> None:
        with self.assertRaises(ValueError):
            TokenBucketState(-1, 0)
        with self.assertRaises(ValueError):
            TokenBucketState(0, -1)
        with self.assertRaises(ValueError):
            FixedWindowState(-1, 0)
        with self.assertRaises(ValueError):
            FixedWindowState(0, -1)

    def test_wrong_argument_types_raise(self) -> None:
        bucket = TokenBucketConfig(1, 1, 1)
        window = FixedWindowConfig(1, 1)
        with self.assertRaises(ValueError):
            token_bucket_step(bucket, TokenBucketState(1, 0), 5)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            token_bucket_step(window, TokenBucketState(1, 0), RateRequest(0))  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            fixed_window_step(window, (0, 0), RateRequest(0))  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            evaluate_token_bucket(bucket, [0])  # type: ignore[list-item]
        with self.assertRaises(ValueError):
            evaluate_fixed_window(window, [(0, 1)])  # type: ignore[list-item]

    def test_values_are_frozen(self) -> None:
        with self.assertRaises(FrozenInstanceError):
            RateRequest(0).cost = 2  # type: ignore[misc]
        with self.assertRaises(FrozenInstanceError):
            TokenBucketState(1, 0).tokens = 2  # type: ignore[misc]


class TestTokenBucket(unittest.TestCase):
    config = TokenBucketConfig(capacity=3, refill_tokens=1, refill_interval=10)

    def test_burst_then_deny(self) -> None:
        decisions, state = evaluate_token_bucket(self.config, requests(0, 0, 0, 0))
        self.assertEqual([d.allowed for d in decisions], [True, True, True, False])
        self.assertEqual([d.remaining for d in decisions], [2, 1, 0, 0])
        self.assertEqual(decisions[-1], RateDecision(0, 1, False, 0, 10))
        self.assertEqual(state, TokenBucketState(0, 0))

    def test_refill_boundaries(self) -> None:
        initial = TokenBucketState(0, 0)
        decisions, state = evaluate_token_bucket(self.config, requests(9, 10, 19, 20), initial=initial)
        self.assertEqual([d.allowed for d in decisions], [False, True, False, True])
        self.assertEqual([d.retry_after for d in decisions], [1, 0, 1, 0])
        self.assertEqual(state, TokenBucketState(0, 20))

    def test_refill_caps_at_capacity(self) -> None:
        state, decision = token_bucket_step(self.config, TokenBucketState(1, 0), RateRequest(1000))
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.remaining, 2)
        self.assertEqual(state, TokenBucketState(2, 1000))

    def test_partial_interval_is_kept(self) -> None:
        state, _ = token_bucket_step(self.config, TokenBucketState(0, 0), RateRequest(25))
        self.assertEqual(state, TokenBucketState(1, 20))
        state, decision = token_bucket_step(self.config, state, RateRequest(25, cost=2))
        self.assertFalse(decision.allowed)
        self.assertEqual(decision.retry_after, 5)
        self.assertEqual(state, TokenBucketState(1, 20))

    def test_multi_token_cost_retry_after(self) -> None:
        config = TokenBucketConfig(capacity=10, refill_tokens=2, refill_interval=5)
        state, decision = token_bucket_step(config, TokenBucketState(1, 0), RateRequest(3, cost=6))
        self.assertEqual(decision, RateDecision(3, 6, False, 1, 12))
        self.assertEqual(state, TokenBucketState(1, 0))
        _, decision = token_bucket_step(config, state, RateRequest(15, cost=6))
        self.assertTrue(decision.allowed)

    def test_denied_request_does_not_consume(self) -> None:
        state = TokenBucketState(1, 0)
        next_state, decision = token_bucket_step(self.config, state, RateRequest(0, cost=2))
        self.assertFalse(decision.allowed)
        self.assertEqual(next_state, state)

    def test_empty_requests(self) -> None:
        self.assertEqual(evaluate_token_bucket(self.config, []), ([], None))
        initial = TokenBucketState(2, 5)
        self.assertEqual(evaluate_token_bucket(self.config, [], initial=initial), ([], initial))

    def test_generator_input_and_determinism(self) -> None:
        items = requests(0, 1, 2, 3, 15, 40)
        first = evaluate_token_bucket(self.config, iter(items))
        second = evaluate_token_bucket(self.config, list(items))
        self.assertEqual(first, second)
        self.assertEqual([d.allowed for d in first[0]], [True, True, True, False, True, True])

    def test_invalid_step_inputs(self) -> None:
        with self.assertRaises(ValueError):
            token_bucket_step(self.config, TokenBucketState(4, 0), RateRequest(0))
        with self.assertRaises(ValueError):
            token_bucket_step(self.config, TokenBucketState(1, 10), RateRequest(9))
        with self.assertRaises(ValueError):
            token_bucket_step(self.config, TokenBucketState(3, 0), RateRequest(0, cost=4))

    def test_out_of_order_requests_raise(self) -> None:
        with self.assertRaises(ValueError):
            evaluate_token_bucket(self.config, requests(20, 5))

    def test_initial_is_keyword_only(self) -> None:
        with self.assertRaises(TypeError):
            evaluate_token_bucket(self.config, [], TokenBucketState(1, 0))  # type: ignore[misc]


class TestFixedWindow(unittest.TestCase):
    config = FixedWindowConfig(limit=2, window=10)

    def test_limit_within_window(self) -> None:
        decisions, state = evaluate_fixed_window(self.config, requests(0, 3, 9))
        self.assertEqual([d.allowed for d in decisions], [True, True, False])
        self.assertEqual([d.remaining for d in decisions], [1, 0, 0])
        self.assertEqual(decisions[-1].retry_after, 1)
        self.assertEqual(state, FixedWindowState(0, 2))

    def test_window_boundary_resets(self) -> None:
        decisions, state = evaluate_fixed_window(self.config, requests(9, 9, 10, 10, 10))
        self.assertEqual([d.allowed for d in decisions], [True, True, True, True, False])
        self.assertEqual(decisions[-1].retry_after, 10)
        self.assertEqual(state, FixedWindowState(10, 2))

    def test_skipped_windows_reset(self) -> None:
        state, decision = fixed_window_step(self.config, FixedWindowState(0, 2), RateRequest(57))
        self.assertTrue(decision.allowed)
        self.assertEqual(state, FixedWindowState(50, 1))

    def test_cost_and_denial_keep_state(self) -> None:
        state, decision = fixed_window_step(self.config, None, RateRequest(4, cost=2))
        self.assertEqual(decision, RateDecision(4, 2, True, 0, 0))
        next_state, decision = fixed_window_step(self.config, state, RateRequest(5))
        self.assertEqual(decision, RateDecision(5, 1, False, 0, 5))
        self.assertEqual(next_state, state)

    def test_empty_requests(self) -> None:
        self.assertEqual(evaluate_fixed_window(self.config, []), ([], None))
        initial = FixedWindowState(20, 1)
        self.assertEqual(evaluate_fixed_window(self.config, [], initial=initial), ([], initial))

    def test_resumes_from_initial_state(self) -> None:
        decisions, _ = evaluate_fixed_window(self.config, requests(25, 26), initial=FixedWindowState(20, 1))
        self.assertEqual([d.allowed for d in decisions], [True, False])

    def test_deterministic(self) -> None:
        items = requests(0, 1, 2, 11, 12, 13)
        self.assertEqual(evaluate_fixed_window(self.config, items), evaluate_fixed_window(self.config, iter(items)))

    def test_invalid_step_inputs(self) -> None:
        with self.assertRaises(ValueError):
            fixed_window_step(self.config, FixedWindowState(5, 0), RateRequest(6))
        with self.assertRaises(ValueError):
            fixed_window_step(self.config, FixedWindowState(0, 3), RateRequest(1))
        with self.assertRaises(ValueError):
            fixed_window_step(self.config, FixedWindowState(20, 0), RateRequest(19))
        with self.assertRaises(ValueError):
            fixed_window_step(self.config, None, RateRequest(0, cost=3))

    def test_out_of_order_requests_raise(self) -> None:
        with self.assertRaises(ValueError):
            evaluate_fixed_window(self.config, requests(30, 5))


if __name__ == "__main__":
    unittest.main()
