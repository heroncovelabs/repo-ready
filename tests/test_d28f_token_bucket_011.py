import dataclasses
import unittest

from repo_ready.d28f_token_bucket_011 import (
    AcquireResult,
    BucketSpec,
    TokenBucketLimiter,
    specs_from_records,
)


def limiter(*specs: BucketSpec) -> TokenBucketLimiter:
    return TokenBucketLimiter(specs)


class TestBucketSpec(unittest.TestCase):
    def test_valid_spec_normalises_rate_to_float(self) -> None:
        spec = BucketSpec(key="a", rate=2, burst=5)
        self.assertEqual(spec.rate, 2.0)
        self.assertIsInstance(spec.rate, float)

    def test_spec_is_frozen(self) -> None:
        spec = BucketSpec(key="a", rate=1.0, burst=1)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            spec.burst = 2  # type: ignore[misc]

    def test_rejects_non_string_key(self) -> None:
        with self.assertRaises(TypeError):
            BucketSpec(key=7, rate=1.0, burst=1)  # type: ignore[arg-type]

    def test_rejects_empty_key(self) -> None:
        with self.assertRaises(ValueError):
            BucketSpec(key="", rate=1.0, burst=1)

    def test_rejects_bool_rate(self) -> None:
        with self.assertRaises(TypeError):
            BucketSpec(key="a", rate=True, burst=1)

    def test_rejects_string_rate(self) -> None:
        with self.assertRaises(TypeError):
            BucketSpec(key="a", rate="1", burst=1)  # type: ignore[arg-type]

    def test_rejects_zero_and_negative_rate(self) -> None:
        with self.assertRaises(ValueError):
            BucketSpec(key="a", rate=0, burst=1)
        with self.assertRaises(ValueError):
            BucketSpec(key="a", rate=-0.5, burst=1)

    def test_rejects_non_finite_rate(self) -> None:
        for bad in (float("nan"), float("inf")):
            with self.subTest(rate=bad), self.assertRaises(ValueError):
                BucketSpec(key="a", rate=bad, burst=1)

    def test_rejects_rate_too_large_for_float(self) -> None:
        with self.assertRaises(ValueError):
            BucketSpec(key="a", rate=10**400, burst=1)

    def test_rejects_float_burst(self) -> None:
        with self.assertRaises(TypeError):
            BucketSpec(key="a", rate=1.0, burst=2.0)  # type: ignore[arg-type]

    def test_rejects_bool_burst(self) -> None:
        with self.assertRaises(TypeError):
            BucketSpec(key="a", rate=1.0, burst=True)

    def test_rejects_burst_below_one(self) -> None:
        with self.assertRaises(ValueError):
            BucketSpec(key="a", rate=1.0, burst=0)

    def test_rejects_burst_too_large_for_float(self) -> None:
        with self.assertRaises(ValueError):
            BucketSpec(key="a", rate=1.0, burst=10**400)


class TestAcquire(unittest.TestCase):
    def test_bucket_starts_full_and_drains(self) -> None:
        lim = limiter(BucketSpec(key="api", rate=1.0, burst=3))
        results = [lim.acquire("api", now=0.0) for _ in range(4)]
        self.assertEqual([r.allowed for r in results], [True, True, True, False])
        self.assertEqual([r.remaining for r in results[:3]], [2.0, 1.0, 0.0])

    def test_denied_result_reports_retry_after(self) -> None:
        lim = limiter(BucketSpec(key="api", rate=2.0, burst=1))
        self.assertTrue(lim.acquire("api", now=0.0).allowed)
        denied = lim.acquire("api", now=0.0)
        self.assertEqual(
            denied,
            AcquireResult(key="api", allowed=False, remaining=0.0, retry_after=0.5),
        )

    def test_allowed_result_has_zero_retry_after(self) -> None:
        lim = limiter(BucketSpec(key="api", rate=1.0, burst=2))
        result = lim.acquire("api", now=0.0)
        self.assertEqual(result.retry_after, 0.0)
        self.assertTrue(result.allowed)

    def test_denied_request_does_not_consume(self) -> None:
        lim = limiter(BucketSpec(key="api", rate=1.0, burst=2))
        lim.acquire("api", now=0.0, cost=2)
        self.assertFalse(lim.acquire("api", now=0.0, cost=1).allowed)
        self.assertFalse(lim.acquire("api", now=0.5, cost=1).allowed)
        self.assertTrue(lim.acquire("api", now=1.0, cost=1).allowed)

    def test_custom_cost(self) -> None:
        lim = limiter(BucketSpec(key="bulk", rate=10.0, burst=10))
        self.assertEqual(lim.acquire("bulk", now=0.0, cost=4).remaining, 6.0)
        self.assertEqual(lim.acquire("bulk", now=0.0, cost=6.0).remaining, 0.0)

    def test_cost_equal_to_burst_is_allowed_once(self) -> None:
        lim = limiter(BucketSpec(key="bulk", rate=1.0, burst=5))
        self.assertTrue(lim.acquire("bulk", now=0.0, cost=5).allowed)
        self.assertFalse(lim.acquire("bulk", now=0.0, cost=5).allowed)


class TestRefill(unittest.TestCase):
    def test_refill_is_rate_times_elapsed(self) -> None:
        lim = limiter(BucketSpec(key="k", rate=2.0, burst=10))
        lim.acquire("k", now=0.0, cost=10)
        self.assertEqual(lim.available("k", now=1.5), 3.0)

    def test_refill_caps_at_burst(self) -> None:
        lim = limiter(BucketSpec(key="k", rate=5.0, burst=4))
        lim.acquire("k", now=0.0, cost=4)
        self.assertEqual(lim.available("k", now=1000.0), 4.0)

    def test_fractional_refill_accumulates(self) -> None:
        lim = limiter(BucketSpec(key="k", rate=1.0, burst=2))
        lim.acquire("k", now=0.0, cost=2)
        self.assertFalse(lim.acquire("k", now=0.4).allowed)
        self.assertTrue(lim.acquire("k", now=1.0).allowed)

    def test_same_now_twice_refills_nothing(self) -> None:
        lim = limiter(BucketSpec(key="k", rate=1.0, burst=1))
        lim.acquire("k", now=0.0)
        self.assertEqual(lim.available("k", now=3.0), 1.0)
        self.assertEqual(lim.available("k", now=3.0), 1.0)

    def test_integer_time_is_accepted(self) -> None:
        lim = limiter(BucketSpec(key="k", rate=1.0, burst=1))
        lim.acquire("k", now=0)
        self.assertTrue(lim.acquire("k", now=2).allowed)

    def test_time_going_backwards_is_rejected(self) -> None:
        lim = limiter(BucketSpec(key="k", rate=1.0, burst=1))
        lim.acquire("k", now=5.0)
        with self.assertRaises(ValueError):
            lim.acquire("k", now=4.0)


class TestWaitTime(unittest.TestCase):
    def test_zero_when_available(self) -> None:
        lim = limiter(BucketSpec(key="k", rate=1.0, burst=2))
        self.assertEqual(lim.wait_time("k", now=0.0), 0.0)

    def test_estimates_time_until_cost_available(self) -> None:
        lim = limiter(BucketSpec(key="k", rate=4.0, burst=2))
        lim.acquire("k", now=0.0, cost=2)
        self.assertEqual(lim.wait_time("k", now=0.0, cost=2), 0.5)
        self.assertEqual(lim.wait_time("k", now=0.25, cost=2), 0.25)

    def test_wait_time_consumes_nothing(self) -> None:
        lim = limiter(BucketSpec(key="k", rate=1.0, burst=1))
        lim.acquire("k", now=0.0)
        self.assertEqual(lim.wait_time("k", now=0.0), 1.0)
        self.assertEqual(lim.wait_time("k", now=0.0), 1.0)
        self.assertTrue(lim.acquire("k", now=1.0).allowed)

    def test_wait_time_matches_acquire_retry_after(self) -> None:
        lim = limiter(BucketSpec(key="k", rate=3.0, burst=1))
        lim.acquire("k", now=0.0)
        expected = lim.wait_time("k", now=0.1)
        self.assertEqual(lim.acquire("k", now=0.1).retry_after, expected)

    def test_wait_time_rejects_cost_above_burst(self) -> None:
        lim = limiter(BucketSpec(key="k", rate=1.0, burst=2))
        with self.assertRaises(ValueError):
            lim.wait_time("k", now=0.0, cost=3)


class TestMultiKey(unittest.TestCase):
    def test_keys_are_independent(self) -> None:
        lim = limiter(
            BucketSpec(key="a", rate=1.0, burst=1),
            BucketSpec(key="b", rate=1.0, burst=1),
        )
        self.assertTrue(lim.acquire("a", now=0.0).allowed)
        self.assertFalse(lim.acquire("a", now=0.0).allowed)
        self.assertTrue(lim.acquire("b", now=0.0).allowed)

    def test_keys_are_sorted(self) -> None:
        lim = limiter(
            BucketSpec(key="zeta", rate=1.0, burst=1),
            BucketSpec(key="alpha", rate=1.0, burst=1),
            BucketSpec(key="mid", rate=1.0, burst=1),
        )
        self.assertEqual(lim.keys(), ("alpha", "mid", "zeta"))

    def test_unknown_key_raises_key_error(self) -> None:
        lim = limiter(BucketSpec(key="a", rate=1.0, burst=1))
        with self.assertRaises(KeyError):
            lim.acquire("missing", now=0.0)
        with self.assertRaises(KeyError):
            lim.available("missing", now=0.0)
        with self.assertRaises(KeyError):
            lim.wait_time("missing", now=0.0)

    def test_result_key_matches_request(self) -> None:
        lim = limiter(BucketSpec(key="a", rate=1.0, burst=1))
        self.assertEqual(lim.acquire("a", now=0.0).key, "a")


class TestConstructionErrors(unittest.TestCase):
    def test_empty_limiter_has_no_keys(self) -> None:
        lim = TokenBucketLimiter([])
        self.assertEqual(lim.keys(), ())
        with self.assertRaises(KeyError):
            lim.acquire("anything", now=0.0)

    def test_duplicate_keys_rejected(self) -> None:
        with self.assertRaises(ValueError):
            limiter(
                BucketSpec(key="a", rate=1.0, burst=1),
                BucketSpec(key="a", rate=2.0, burst=2),
            )

    def test_non_spec_item_rejected(self) -> None:
        with self.assertRaises(TypeError):
            TokenBucketLimiter([{"key": "a", "rate": 1.0, "burst": 1}])  # type: ignore[list-item]

    def test_nested_list_item_rejected_without_hashing(self) -> None:
        with self.assertRaises(TypeError):
            TokenBucketLimiter([["a"]])  # type: ignore[list-item]

    def test_non_iterable_specs_rejected(self) -> None:
        with self.assertRaises(TypeError):
            TokenBucketLimiter(BucketSpec(key="a", rate=1.0, burst=1))  # type: ignore[arg-type]

    def test_string_specs_rejected(self) -> None:
        with self.assertRaises(TypeError):
            TokenBucketLimiter("abc")  # type: ignore[arg-type]


class TestCallArgumentErrors(unittest.TestCase):
    def setUp(self) -> None:
        self.lim = limiter(BucketSpec(key="k", rate=1.0, burst=2))

    def test_non_string_key_rejected(self) -> None:
        with self.assertRaises(TypeError):
            self.lim.acquire(["k"], now=0.0)  # type: ignore[arg-type]

    def test_empty_key_rejected(self) -> None:
        with self.assertRaises(ValueError):
            self.lim.available("", now=0.0)

    def test_bool_now_rejected(self) -> None:
        with self.assertRaises(TypeError):
            self.lim.acquire("k", now=True)  # type: ignore[arg-type]

    def test_none_now_rejected(self) -> None:
        with self.assertRaises(TypeError):
            self.lim.wait_time("k", now=None)  # type: ignore[arg-type]

    def test_nan_and_inf_now_rejected(self) -> None:
        for bad in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(now=bad), self.assertRaises(ValueError):
                self.lim.acquire("k", now=bad)

    def test_huge_integer_now_rejected(self) -> None:
        with self.assertRaises(ValueError):
            self.lim.acquire("k", now=10**400)

    def test_zero_and_negative_cost_rejected(self) -> None:
        for bad in (0, -1, -0.5):
            with self.subTest(cost=bad), self.assertRaises(ValueError):
                self.lim.acquire("k", now=0.0, cost=bad)

    def test_cost_above_burst_rejected(self) -> None:
        with self.assertRaises(ValueError):
            self.lim.acquire("k", now=0.0, cost=3)

    def test_non_numeric_cost_rejected(self) -> None:
        for bad in ("1", None, True, [1]):
            with self.subTest(cost=bad), self.assertRaises(TypeError):
                self.lim.acquire("k", now=0.0, cost=bad)  # type: ignore[arg-type]

    def test_nan_cost_rejected(self) -> None:
        with self.assertRaises(ValueError):
            self.lim.acquire("k", now=0.0, cost=float("nan"))

    def test_rejected_call_does_not_change_state(self) -> None:
        self.lim.acquire("k", now=0.0, cost=2)
        with self.assertRaises(ValueError):
            self.lim.acquire("k", now=1.0, cost=-1)
        self.assertEqual(self.lim.available("k", now=1.0), 1.0)


class TestSpecsFromRecords(unittest.TestCase):
    def test_builds_specs_sorted_by_key(self) -> None:
        specs = specs_from_records(
            [
                {"key": "b", "rate": 1, "burst": 2},
                {"key": "a", "rate": 0.5, "burst": 1},
            ]
        )
        self.assertEqual([s.key for s in specs], ["a", "b"])
        self.assertEqual(specs[1], BucketSpec(key="b", rate=1.0, burst=2))

    def test_empty_records_give_empty_tuple(self) -> None:
        self.assertEqual(specs_from_records([]), ())

    def test_builds_usable_limiter(self) -> None:
        specs = specs_from_records([{"key": "a", "rate": 1.0, "burst": 1}])
        self.assertTrue(TokenBucketLimiter(specs).acquire("a", now=0.0).allowed)

    def test_non_mapping_record_rejected(self) -> None:
        with self.assertRaises(TypeError):
            specs_from_records([("a", 1.0, 1)])  # type: ignore[list-item]

    def test_missing_field_rejected(self) -> None:
        with self.assertRaises(ValueError):
            specs_from_records([{"key": "a", "rate": 1.0}])

    def test_unexpected_field_rejected(self) -> None:
        with self.assertRaises(ValueError):
            specs_from_records([{"key": "a", "rate": 1.0, "burst": 1, "extra": 0}])

    def test_invalid_value_in_record_rejected(self) -> None:
        with self.assertRaises(ValueError):
            specs_from_records([{"key": "a", "rate": 0, "burst": 1}])

    def test_non_string_key_in_record_rejected(self) -> None:
        with self.assertRaises(TypeError):
            specs_from_records([{"key": ["a"], "rate": 1.0, "burst": 1}])

    def test_non_iterable_records_rejected(self) -> None:
        with self.assertRaises(TypeError):
            specs_from_records({"key": "a", "rate": 1.0, "burst": 1})  # type: ignore[arg-type]

    def test_duplicate_keys_rejected_by_limiter(self) -> None:
        specs = specs_from_records(
            [{"key": "a", "rate": 1.0, "burst": 1}, {"key": "a", "rate": 2.0, "burst": 1}]
        )
        with self.assertRaises(ValueError):
            TokenBucketLimiter(specs)


if __name__ == "__main__":
    unittest.main()
