import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d28b_rate_window_003 import (
    FixedWindowConfig,
    RateDecision,
    RateRequest,
    TokenBucketConfig,
    evaluate_fixed_window,
    evaluate_token_bucket,
)


def req(timestamp_ms: int, key: str = "client", cost: int = 1) -> RateRequest:
    return RateRequest(key=key, timestamp_ms=timestamp_ms, cost=cost)


def allowed(decisions: tuple[RateDecision, ...]) -> list[bool]:
    return [d.allowed for d in decisions]


class TestRateRequest(unittest.TestCase):
    def test_defaults_and_frozen(self) -> None:
        request = RateRequest(key="a", timestamp_ms=0)
        self.assertEqual(request.cost, 1)
        with self.assertRaises(FrozenInstanceError):
            request.cost = 2  # type: ignore[misc]

    def test_invalid_key(self) -> None:
        with self.assertRaises(TypeError):
            RateRequest(key=1, timestamp_ms=0)  # type: ignore[arg-type]
        for key in ("", "   "):
            with self.assertRaises(ValueError):
                RateRequest(key=key, timestamp_ms=0)

    def test_invalid_numbers(self) -> None:
        for bad in (1.0, "1", None, True):
            with self.assertRaises(TypeError):
                RateRequest(key="a", timestamp_ms=bad)  # type: ignore[arg-type]
            with self.assertRaises(TypeError):
                RateRequest(key="a", timestamp_ms=0, cost=bad)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            RateRequest(key="a", timestamp_ms=-1)
        with self.assertRaises(ValueError):
            RateRequest(key="a", timestamp_ms=0, cost=0)


class TestConfigs(unittest.TestCase):
    def test_token_bucket_config_validation(self) -> None:
        TokenBucketConfig(capacity=1, refill_tokens=1, refill_interval_ms=1)
        for field in ("capacity", "refill_tokens", "refill_interval_ms"):
            values = {"capacity": 1, "refill_tokens": 1, "refill_interval_ms": 1}
            with self.subTest(field=field):
                with self.assertRaises(ValueError):
                    TokenBucketConfig(**{**values, field: 0})
                with self.assertRaises(TypeError):
                    TokenBucketConfig(**{**values, field: 1.5})
                with self.assertRaises(TypeError):
                    TokenBucketConfig(**{**values, field: False})

    def test_fixed_window_config_validation(self) -> None:
        FixedWindowConfig(limit=1, window_ms=1)
        with self.assertRaises(ValueError):
            FixedWindowConfig(limit=0, window_ms=10)
        with self.assertRaises(ValueError):
            FixedWindowConfig(limit=1, window_ms=-5)
        with self.assertRaises(TypeError):
            FixedWindowConfig(limit="3", window_ms=10)  # type: ignore[arg-type]


class TestTokenBucket(unittest.TestCase):
    config = TokenBucketConfig(capacity=3, refill_tokens=1, refill_interval_ms=100)

    def test_empty_requests(self) -> None:
        self.assertEqual(evaluate_token_bucket(self.config, []), ())

    def test_burst_then_deny_with_retry_after(self) -> None:
        decisions = evaluate_token_bucket(self.config, [req(0), req(0), req(0), req(40)])
        self.assertEqual(allowed(decisions), [True, True, True, False])
        self.assertEqual([d.remaining for d in decisions], [2, 1, 0, 0])
        self.assertEqual([d.retry_after_ms for d in decisions], [0, 0, 0, 60])

    def test_refill_interval_boundary(self) -> None:
        requests = [req(0, cost=3), req(99), req(100), req(199), req(200)]
        decisions = evaluate_token_bucket(self.config, requests)
        self.assertEqual(allowed(decisions), [True, False, True, False, True])
        self.assertEqual([d.retry_after_ms for d in decisions], [0, 1, 0, 1, 0])

    def test_refill_caps_at_capacity(self) -> None:
        decisions = evaluate_token_bucket(self.config, [req(0, cost=3), req(10_000, cost=3)])
        self.assertEqual(allowed(decisions), [True, True])
        self.assertEqual(decisions[1].remaining, 0)

    def test_partial_intervals_carry_over(self) -> None:
        # 150ms elapsed refills one token and keeps 50ms towards the next.
        requests = [req(0, cost=3), req(150), req(200)]
        decisions = evaluate_token_bucket(self.config, requests)
        self.assertEqual(allowed(decisions), [True, True, True])

    def test_retry_after_for_multi_token_cost(self) -> None:
        config = TokenBucketConfig(capacity=10, refill_tokens=2, refill_interval_ms=50)
        decisions = evaluate_token_bucket(config, [req(0, cost=10), req(20, cost=5)])
        self.assertFalse(decisions[1].allowed)
        # 5 missing tokens need 3 intervals of 2 tokens: ready at 150ms.
        self.assertEqual(decisions[1].retry_after_ms, 130)
        later = evaluate_token_bucket(config, [req(0, cost=10), req(150, cost=5)])
        self.assertTrue(later[1].allowed)
        self.assertEqual(later[1].remaining, 1)

    def test_denied_request_consumes_nothing(self) -> None:
        decisions = evaluate_token_bucket(self.config, [req(0, cost=2), req(0, cost=2), req(0)])
        self.assertEqual(allowed(decisions), [True, False, True])
        self.assertEqual(decisions[2].remaining, 0)

    def test_keys_are_independent(self) -> None:
        requests = [req(0, "a", 3), req(0, "b", 3), req(1, "a"), req(1, "b")]
        decisions = evaluate_token_bucket(self.config, requests)
        self.assertEqual(allowed(decisions), [True, True, False, False])

    def test_ordering_is_by_timestamp_then_input_order(self) -> None:
        requests = [req(100, "late"), req(0, "x", 3), req(0, "y"), req(50, "x")]
        decisions = evaluate_token_bucket(self.config, requests)
        self.assertEqual(
            [(d.timestamp_ms, d.key) for d in decisions],
            [(0, "x"), (0, "y"), (50, "x"), (100, "late")],
        )
        self.assertEqual(decisions, evaluate_token_bucket(self.config, tuple(requests)))

    def test_invalid_inputs(self) -> None:
        with self.assertRaises(TypeError):
            evaluate_token_bucket(FixedWindowConfig(limit=1, window_ms=1), [])  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            evaluate_token_bucket(self.config, iter([req(0)]))  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            evaluate_token_bucket(self.config, "abc")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            evaluate_token_bucket(self.config, [{"key": "a", "timestamp_ms": 0}])  # type: ignore[list-item]
        with self.assertRaisesRegex(ValueError, "exceeds capacity"):
            evaluate_token_bucket(self.config, [req(0, cost=4)])


class TestFixedWindow(unittest.TestCase):
    config = FixedWindowConfig(limit=2, window_ms=1000)

    def test_empty_requests(self) -> None:
        self.assertEqual(evaluate_fixed_window(self.config, []), ())

    def test_limit_and_retry_after(self) -> None:
        decisions = evaluate_fixed_window(self.config, [req(100), req(200), req(300)])
        self.assertEqual(allowed(decisions), [True, True, False])
        self.assertEqual([d.remaining for d in decisions], [1, 0, 0])
        self.assertEqual([d.retry_after_ms for d in decisions], [0, 0, 700])

    def test_window_boundaries_are_aligned(self) -> None:
        requests = [req(998), req(999), req(999), req(1000), req(1999), req(2000)]
        decisions = evaluate_fixed_window(self.config, requests)
        self.assertEqual(allowed(decisions), [True, True, False, True, True, True])
        self.assertEqual(decisions[2].retry_after_ms, 1)

    def test_cost_and_denied_request_consumes_nothing(self) -> None:
        config = FixedWindowConfig(limit=5, window_ms=10)
        decisions = evaluate_fixed_window(config, [req(0, cost=4), req(1, cost=2), req(2, cost=1)])
        self.assertEqual(allowed(decisions), [True, False, True])
        self.assertEqual([d.remaining for d in decisions], [1, 1, 0])

    def test_skipped_windows_reset(self) -> None:
        decisions = evaluate_fixed_window(self.config, [req(0, cost=2), req(5000, cost=2)])
        self.assertEqual(allowed(decisions), [True, True])

    def test_keys_are_independent_and_ordered(self) -> None:
        requests = [req(10, "b"), req(0, "a", 2), req(10, "a"), req(5, "b")]
        decisions = evaluate_fixed_window(self.config, requests)
        self.assertEqual(
            [(d.key, d.timestamp_ms, d.allowed) for d in decisions],
            [("a", 0, True), ("b", 5, True), ("b", 10, True), ("a", 10, False)],
        )

    def test_invalid_inputs(self) -> None:
        with self.assertRaises(TypeError):
            evaluate_fixed_window(None, [])  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            evaluate_fixed_window(self.config, None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            evaluate_fixed_window(self.config, [req(0), (0, "a")])  # type: ignore[list-item]
        with self.assertRaisesRegex(ValueError, r"requests\[1\] cost 3 exceeds limit 2"):
            evaluate_fixed_window(self.config, [req(0), req(1, cost=3)])


if __name__ == "__main__":
    unittest.main()
