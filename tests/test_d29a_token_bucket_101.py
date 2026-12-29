import unittest

from repo_ready.d29a_token_bucket_101 import (
    AcquireResult,
    RatePolicy,
    Request,
    TokenBucketLimiter,
    simulate,
)


def _limiter(rate: float = 1.0, burst: int = 2, overrides=None) -> TokenBucketLimiter:
    return TokenBucketLimiter(RatePolicy(rate=rate, burst=burst), overrides)


class TestRatePolicy(unittest.TestCase):
    def test_valid_policy_stores_values(self) -> None:
        policy = RatePolicy(rate=2, burst=5)
        self.assertEqual(policy.rate, 2.0)
        self.assertIsInstance(policy.rate, float)
        self.assertEqual(policy.burst, 5)

    def test_rejects_non_positive_rate(self) -> None:
        for rate in (0, -1, -0.5):
            with self.subTest(rate=rate):
                with self.assertRaises(ValueError):
                    RatePolicy(rate=rate, burst=1)

    def test_rejects_non_finite_rate(self) -> None:
        for rate in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(rate=rate):
                with self.assertRaises(ValueError):
                    RatePolicy(rate=rate, burst=1)

    def test_rejects_huge_int_rate_with_value_error(self) -> None:
        with self.assertRaises(ValueError):
            RatePolicy(rate=10**400, burst=1)

    def test_rejects_wrong_rate_type(self) -> None:
        for rate in ("1", None, True, [1]):
            with self.subTest(rate=rate):
                with self.assertRaises(TypeError):
                    RatePolicy(rate=rate, burst=1)

    def test_rejects_invalid_burst(self) -> None:
        for burst in (0, -3):
            with self.subTest(burst=burst):
                with self.assertRaises(ValueError):
                    RatePolicy(rate=1, burst=burst)

    def test_rejects_wrong_burst_type(self) -> None:
        for burst in (1.0, "2", True, None):
            with self.subTest(burst=burst):
                with self.assertRaises(TypeError):
                    RatePolicy(rate=1, burst=burst)


class TestRequestRecord(unittest.TestCase):
    def test_defaults_cost_to_one(self) -> None:
        self.assertEqual(Request(key="a", at=0).cost, 1)

    def test_rejects_malformed_fields(self) -> None:
        cases = [
            ({"key": "", "at": 0}, ValueError),
            ({"key": 1, "at": 0}, TypeError),
            ({"key": "a", "at": -1}, ValueError),
            ({"key": "a", "at": "0"}, TypeError),
            ({"key": "a", "at": float("nan")}, ValueError),
            ({"key": "a", "at": 0, "cost": 0}, ValueError),
            ({"key": "a", "at": 0, "cost": 1.5}, TypeError),
            ({"key": "a", "at": 0, "cost": True}, TypeError),
        ]
        for kwargs, exc in cases:
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(exc):
                    Request(**kwargs)


class TestLimiterConstruction(unittest.TestCase):
    def test_rejects_wrong_default_policy(self) -> None:
        with self.assertRaises(TypeError):
            TokenBucketLimiter({"rate": 1, "burst": 1})  # type: ignore[arg-type]

    def test_rejects_non_mapping_overrides(self) -> None:
        with self.assertRaises(TypeError):
            TokenBucketLimiter(RatePolicy(1, 1), overrides=[("a", RatePolicy(1, 1))])  # type: ignore[arg-type]

    def test_rejects_bad_override_entries(self) -> None:
        with self.assertRaises(TypeError):
            TokenBucketLimiter(RatePolicy(1, 1), {"a": (1, 1)})  # type: ignore[dict-item]
        with self.assertRaises(ValueError):
            TokenBucketLimiter(RatePolicy(1, 1), {"": RatePolicy(1, 1)})
        with self.assertRaises(TypeError):
            TokenBucketLimiter(RatePolicy(1, 1), {1: RatePolicy(1, 1)})  # type: ignore[dict-item]

    def test_policy_for_uses_override_then_default(self) -> None:
        special = RatePolicy(rate=5, burst=9)
        limiter = _limiter(overrides={"vip": special})
        self.assertIs(limiter.policy_for("vip"), special)
        self.assertEqual(limiter.policy_for("other").burst, 2)

    def test_policy_for_validates_key(self) -> None:
        limiter = _limiter()
        with self.assertRaises(TypeError):
            limiter.policy_for(None)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            limiter.policy_for("")


class TestAcquire(unittest.TestCase):
    def test_new_bucket_starts_full(self) -> None:
        limiter = _limiter(burst=3)
        self.assertEqual(limiter.peek("a", 0), 3.0)

    def test_burst_ceiling_limits_consecutive_requests(self) -> None:
        limiter = _limiter(rate=1, burst=2)
        self.assertTrue(limiter.try_acquire("a", 0).allowed)
        self.assertTrue(limiter.try_acquire("a", 0).allowed)
        denied = limiter.try_acquire("a", 0)
        self.assertFalse(denied.allowed)
        self.assertEqual(denied.remaining, 0.0)
        self.assertEqual(denied.retry_after, 1.0)

    def test_refill_math_is_linear(self) -> None:
        limiter = _limiter(rate=2, burst=10)
        limiter.try_acquire("a", 0, cost=10)
        self.assertEqual(limiter.peek("a", 1.5), 3.0)

    def test_refill_is_capped_at_burst(self) -> None:
        limiter = _limiter(rate=1, burst=3)
        limiter.try_acquire("a", 0, cost=3)
        self.assertEqual(limiter.peek("a", 1000), 3.0)

    def test_cost_consumes_multiple_tokens(self) -> None:
        limiter = _limiter(rate=1, burst=5)
        result = limiter.try_acquire("a", 0, cost=4)
        self.assertEqual(result, AcquireResult("a", True, 4, 1.0, 0.0))

    def test_denied_request_does_not_consume(self) -> None:
        limiter = _limiter(rate=1, burst=2)
        limiter.try_acquire("a", 0, cost=2)
        denied = limiter.try_acquire("a", 0, cost=1)
        self.assertFalse(denied.allowed)
        self.assertEqual(limiter.peek("a", 1), 1.0)

    def test_retry_after_for_partial_refill(self) -> None:
        limiter = _limiter(rate=4, burst=4)
        limiter.try_acquire("a", 0, cost=4)
        result = limiter.try_acquire("a", 0.5, cost=3)
        self.assertFalse(result.allowed)
        self.assertEqual(result.retry_after, 0.25)

    def test_keys_are_independent(self) -> None:
        limiter = _limiter(rate=1, burst=1)
        self.assertTrue(limiter.try_acquire("a", 0).allowed)
        self.assertFalse(limiter.try_acquire("a", 0).allowed)
        self.assertTrue(limiter.try_acquire("b", 0).allowed)

    def test_per_key_override_applies(self) -> None:
        limiter = _limiter(rate=1, burst=1, overrides={"vip": RatePolicy(1, 3)})
        self.assertEqual(limiter.peek("vip", 0), 3.0)
        self.assertEqual(limiter.peek("plain", 0), 1.0)

    def test_cost_above_burst_is_rejected(self) -> None:
        limiter = _limiter(burst=2)
        with self.assertRaises(ValueError):
            limiter.try_acquire("a", 0, cost=3)

    def test_invalid_cost_is_rejected(self) -> None:
        limiter = _limiter()
        with self.assertRaises(ValueError):
            limiter.try_acquire("a", 0, cost=0)
        with self.assertRaises(TypeError):
            limiter.try_acquire("a", 0, cost=1.0)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            limiter.try_acquire("a", 0, cost=False)  # type: ignore[arg-type]

    def test_rejects_wrong_key_type(self) -> None:
        with self.assertRaises(TypeError):
            _limiter().try_acquire(["a"], 0)  # type: ignore[arg-type]

    def test_rejects_empty_key(self) -> None:
        with self.assertRaises(ValueError):
            _limiter().try_acquire("", 0)

    def test_rejects_negative_now(self) -> None:
        with self.assertRaises(ValueError):
            _limiter().try_acquire("a", -0.1)

    def test_rejects_non_finite_now(self) -> None:
        for now in (float("nan"), float("inf")):
            with self.subTest(now=now):
                with self.assertRaises(ValueError):
                    _limiter().try_acquire("a", now)

    def test_rejects_wrong_now_type(self) -> None:
        for now in ("0", None, True):
            with self.subTest(now=now):
                with self.assertRaises(TypeError):
                    _limiter().try_acquire("a", now)  # type: ignore[arg-type]

    def test_rejects_huge_int_now_with_value_error(self) -> None:
        with self.assertRaises(ValueError):
            _limiter().try_acquire("a", 10**400)

    def test_time_moving_backwards_is_rejected(self) -> None:
        limiter = _limiter()
        limiter.try_acquire("a", 5)
        with self.assertRaises(ValueError):
            limiter.try_acquire("a", 4)
        with self.assertRaises(ValueError):
            limiter.peek("a", 4)

    def test_backwards_time_on_other_key_is_allowed(self) -> None:
        limiter = _limiter()
        limiter.try_acquire("a", 5)
        self.assertTrue(limiter.try_acquire("b", 1).allowed)


class TestWaitTimeAndPeek(unittest.TestCase):
    def test_wait_time_zero_when_available(self) -> None:
        limiter = _limiter(burst=2)
        self.assertEqual(limiter.wait_time("a", 2, 0), 0.0)

    def test_wait_time_for_empty_bucket(self) -> None:
        limiter = _limiter(rate=2, burst=2)
        limiter.try_acquire("a", 0, cost=2)
        self.assertEqual(limiter.wait_time("a", 1, 0), 0.5)
        self.assertEqual(limiter.wait_time("a", 2, 0), 1.0)

    def test_wait_time_accounts_for_elapsed_refill(self) -> None:
        limiter = _limiter(rate=2, burst=2)
        limiter.try_acquire("a", 0, cost=2)
        self.assertEqual(limiter.wait_time("a", 2, 0.5), 0.5)
        self.assertEqual(limiter.wait_time("a", 2, 1.0), 0.0)

    def test_wait_time_does_not_mutate_state(self) -> None:
        limiter = _limiter(rate=1, burst=2)
        limiter.try_acquire("a", 0, cost=2)
        limiter.wait_time("a", 1, 1)
        self.assertEqual(limiter.peek("a", 1), 1.0)

    def test_wait_time_rejects_cost_above_burst(self) -> None:
        with self.assertRaises(ValueError):
            _limiter(burst=2).wait_time("a", 3, 0)

    def test_wait_time_rejects_invalid_arguments(self) -> None:
        limiter = _limiter()
        with self.assertRaises(TypeError):
            limiter.wait_time("a", "1", 0)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            limiter.wait_time("a", 0, 0)
        with self.assertRaises(ValueError):
            limiter.wait_time("a", 1, -1)

    def test_peek_does_not_consume(self) -> None:
        limiter = _limiter(burst=2)
        self.assertEqual(limiter.peek("a", 0), 2.0)
        self.assertEqual(limiter.peek("a", 0), 2.0)
        self.assertTrue(limiter.try_acquire("a", 0, cost=2).allowed)

    def test_peek_rejects_bad_arguments(self) -> None:
        with self.assertRaises(TypeError):
            _limiter().peek(3, 0)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            _limiter().peek("a", float("nan"))


class TestKeysAndOrdering(unittest.TestCase):
    def test_keys_empty_when_untouched(self) -> None:
        self.assertEqual(_limiter().keys(), [])

    def test_keys_sorted_and_only_acquired(self) -> None:
        limiter = _limiter()
        limiter.peek("zeta", 0)
        limiter.try_acquire("zeta", 0)
        limiter.try_acquire("alpha", 0)
        limiter.wait_time("mid", 1, 0)
        self.assertEqual(limiter.keys(), ["alpha", "zeta"])

    def test_simulate_empty_returns_empty_list(self) -> None:
        self.assertEqual(simulate(_limiter(), []), [])

    def test_simulate_orders_by_time_then_input_index(self) -> None:
        limiter = _limiter(rate=1, burst=1)
        requests = [
            Request(key="b", at=1),
            Request(key="a", at=0),
            Request(key="a", at=1),
            Request(key="b", at=0),
        ]
        results = simulate(limiter, requests)
        self.assertEqual([(r.key, r.allowed) for r in results],
                         [("a", True), ("b", True), ("b", True), ("a", True)])

    def test_simulate_same_time_keeps_input_order(self) -> None:
        limiter = _limiter(rate=1, burst=1)
        results = simulate(limiter, [Request("a", 0), Request("a", 0), Request("a", 0)])
        self.assertEqual([r.allowed for r in results], [True, False, False])

    def test_simulate_is_deterministic(self) -> None:
        requests = [Request("a", 0, 2), Request("b", 0.5, 1), Request("a", 1.5, 1)]
        first = simulate(_limiter(rate=1, burst=2), requests)
        second = simulate(_limiter(rate=1, burst=2), requests)
        self.assertEqual(first, second)

    def test_simulate_rejects_bad_containers(self) -> None:
        with self.assertRaises(TypeError):
            simulate("not a list", [])  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            simulate(_limiter(), None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            simulate("abc", [])  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            simulate(object(), [])  # type: ignore[arg-type]

    def test_simulate_rejects_malformed_record(self) -> None:
        with self.assertRaises(TypeError):
            simulate(_limiter(), [Request("a", 0), ("a", 0)])  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            simulate(_limiter(), [{"key": "a", "at": 0}])  # type: ignore[list-item]

    def test_simulate_rejects_request_with_cost_above_burst(self) -> None:
        with self.assertRaises(ValueError):
            simulate(_limiter(burst=1), [Request("a", 0, cost=2)])


if __name__ == "__main__":
    unittest.main()
