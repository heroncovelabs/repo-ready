import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d28b_rate_window_083 import (
    Decision,
    FixedWindowConfig,
    FixedWindowState,
    Request,
    TokenBucketConfig,
    TokenBucketState,
    evaluate_fixed_window,
    evaluate_token_bucket,
)


def allowed(decisions: tuple[Decision, ...]) -> list[bool]:
    return [d.allowed for d in decisions]


class TestRequest(unittest.TestCase):
    def test_defaults_cost_to_one(self) -> None:
        self.assertEqual(Request(5), Request(timestamp=5, cost=1))

    def test_is_frozen(self) -> None:
        with self.assertRaises(FrozenInstanceError):
            Request(0).cost = 2  # type: ignore[misc]

    def test_rejects_malformed_fields(self) -> None:
        for kwargs, error in [
            ({"timestamp": -1}, ValueError),
            ({"timestamp": 0, "cost": 0}, ValueError),
            ({"timestamp": 1.5}, TypeError),
            ({"timestamp": "1"}, TypeError),
            ({"timestamp": True}, TypeError),
            ({"timestamp": 0, "cost": False}, TypeError),
        ]:
            with self.subTest(kwargs=kwargs), self.assertRaises(error):
                Request(**kwargs)  # type: ignore[arg-type]


class TestConfigValidation(unittest.TestCase):
    def test_token_bucket_config(self) -> None:
        for args, error in [
            ((0, 1, 1), ValueError),
            ((1, 0, 1), ValueError),
            ((1, 1, 0), ValueError),
            ((1.0, 1, 1), TypeError),
            ((1, None, 1), TypeError),
        ]:
            with self.subTest(args=args), self.assertRaises(error):
                TokenBucketConfig(*args)  # type: ignore[arg-type]

    def test_fixed_window_config(self) -> None:
        for args, error in [
            ((0, 10), ValueError),
            ((1, 0), ValueError),
            ((True, 10), TypeError),
            ((1, "10"), TypeError),
        ]:
            with self.subTest(args=args), self.assertRaises(error):
                FixedWindowConfig(*args)  # type: ignore[arg-type]

    def test_state_validation(self) -> None:
        with self.assertRaises(ValueError):
            TokenBucketState(tokens=-1, updated_at=0)
        with self.assertRaises(TypeError):
            FixedWindowState(window_start=0, used=1.0)  # type: ignore[arg-type]


class TestTokenBucket(unittest.TestCase):
    config = TokenBucketConfig(capacity=3, refill_tokens=1, refill_interval=10)

    def test_empty_requests(self) -> None:
        result = evaluate_token_bucket(self.config, [])
        self.assertEqual(result.decisions, ())
        self.assertIsNone(result.state)
        initial = TokenBucketState(tokens=2, updated_at=4)
        self.assertEqual(evaluate_token_bucket(self.config, [], initial).state, initial)

    def test_burst_then_deny(self) -> None:
        result = evaluate_token_bucket(self.config, [Request(0)] * 4)
        self.assertEqual(allowed(result.decisions), [True, True, True, False])
        self.assertEqual([d.remaining for d in result.decisions], [2, 1, 0, 0])
        self.assertEqual(result.state, TokenBucketState(tokens=0, updated_at=0))

    def test_refills_per_full_interval(self) -> None:
        requests = [Request(0, 3), Request(9), Request(10), Request(29), Request(30)]
        result = evaluate_token_bucket(self.config, requests)
        self.assertEqual(allowed(result.decisions), [True, False, True, True, True])
        self.assertEqual([d.remaining for d in result.decisions], [0, 0, 0, 0, 0])
        self.assertEqual(result.state, TokenBucketState(tokens=0, updated_at=30))

    def test_refill_caps_at_capacity(self) -> None:
        result = evaluate_token_bucket(self.config, [Request(0, 3), Request(1000)])
        self.assertEqual(result.decisions[1].remaining, 2)
        self.assertEqual(result.state, TokenBucketState(tokens=2, updated_at=1000))

    def test_cost_boundaries(self) -> None:
        result = evaluate_token_bucket(self.config, [Request(0, 4), Request(0, 3)])
        self.assertEqual(allowed(result.decisions), [False, True])
        self.assertEqual(result.decisions[0].remaining, 3)

    def test_initial_state(self) -> None:
        initial = TokenBucketState(tokens=0, updated_at=5)
        result = evaluate_token_bucket(self.config, [Request(14), Request(15)], initial)
        self.assertEqual(allowed(result.decisions), [False, True])
        self.assertEqual(result.state, TokenBucketState(tokens=0, updated_at=15))

    def test_orders_chronologically_and_keeps_ties_stable(self) -> None:
        requests = [Request(10, 2), Request(0, 2), Request(10, 1), Request(10, 1)]
        result = evaluate_token_bucket(self.config, requests)
        self.assertEqual([d.index for d in result.decisions], [1, 0, 2, 3])
        self.assertEqual(allowed(result.decisions), [True, True, False, False])
        self.assertEqual(result, evaluate_token_bucket(self.config, requests))

    def test_accepts_generators(self) -> None:
        result = evaluate_token_bucket(self.config, (Request(t) for t in range(2)))
        self.assertEqual(len(result.decisions), 2)

    def test_invalid_inputs(self) -> None:
        with self.assertRaises(TypeError):
            evaluate_token_bucket(FixedWindowConfig(1, 1), [])  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            evaluate_token_bucket(self.config, [(0, 1)])  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            evaluate_token_bucket(self.config, "abc")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            evaluate_token_bucket(self.config, [], FixedWindowState(0, 0))  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            evaluate_token_bucket(self.config, [], TokenBucketState(tokens=4, updated_at=0))
        with self.assertRaises(ValueError):
            evaluate_token_bucket(
                self.config, [Request(4)], TokenBucketState(tokens=1, updated_at=5)
            )


class TestFixedWindow(unittest.TestCase):
    config = FixedWindowConfig(limit=2, window=60)

    def test_empty_requests(self) -> None:
        result = evaluate_fixed_window(self.config, [])
        self.assertEqual(result.decisions, ())
        self.assertIsNone(result.state)

    def test_limit_within_window(self) -> None:
        result = evaluate_fixed_window(self.config, [Request(0), Request(30), Request(59)])
        self.assertEqual(allowed(result.decisions), [True, True, False])
        self.assertEqual([d.remaining for d in result.decisions], [1, 0, 0])
        self.assertEqual(result.state, FixedWindowState(window_start=0, used=2))

    def test_resets_at_window_boundary(self) -> None:
        requests = [Request(59, 2), Request(60), Request(119), Request(120)]
        result = evaluate_fixed_window(self.config, requests)
        self.assertEqual(allowed(result.decisions), [True, True, True, True])
        self.assertEqual([d.remaining for d in result.decisions], [0, 1, 0, 1])
        self.assertEqual(result.state, FixedWindowState(window_start=120, used=1))

    def test_cost_above_limit_is_denied(self) -> None:
        result = evaluate_fixed_window(self.config, [Request(0, 3), Request(0, 2)])
        self.assertEqual(allowed(result.decisions), [False, True])

    def test_initial_state(self) -> None:
        initial = FixedWindowState(window_start=60, used=2)
        result = evaluate_fixed_window(self.config, [Request(61), Request(120)], initial)
        self.assertEqual(allowed(result.decisions), [False, True])

    def test_orders_chronologically_and_keeps_ties_stable(self) -> None:
        requests = [Request(61), Request(5), Request(5), Request(5)]
        result = evaluate_fixed_window(self.config, requests)
        self.assertEqual([d.index for d in result.decisions], [1, 2, 3, 0])
        self.assertEqual(allowed(result.decisions), [True, True, False, True])

    def test_invalid_inputs(self) -> None:
        with self.assertRaises(TypeError):
            evaluate_fixed_window(TokenBucketConfig(1, 1, 1), [])  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            evaluate_fixed_window(self.config, [Request(0), 5])  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            evaluate_fixed_window(self.config, None)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            evaluate_fixed_window(self.config, [], FixedWindowState(window_start=30, used=0))
        with self.assertRaises(ValueError):
            evaluate_fixed_window(self.config, [], FixedWindowState(window_start=0, used=3))
        with self.assertRaises(ValueError):
            evaluate_fixed_window(
                self.config, [Request(59)], FixedWindowState(window_start=60, used=0)
            )


if __name__ == "__main__":
    unittest.main()
