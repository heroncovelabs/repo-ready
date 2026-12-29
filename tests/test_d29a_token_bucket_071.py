import math
import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d29a_token_bucket_071 import (
    MAX_SAFE_NUMBER,
    AcquireResult,
    BucketSpec,
    TokenBucketLimiter,
    parse_bucket_spec,
)


def limiter(*specs: BucketSpec) -> TokenBucketLimiter:
    return TokenBucketLimiter(specs or (BucketSpec("a", 3, 1.0),))


class TestBucketSpec(unittest.TestCase):
    def test_valid_spec_is_frozen(self) -> None:
        spec = BucketSpec("api", 5, 2.5)
        self.assertEqual((spec.key, spec.capacity, spec.refill_per_second), ("api", 5, 2.5))
        with self.assertRaises(FrozenInstanceError):
            spec.capacity = 9  # type: ignore[misc]

    def test_capacity_boundary_one_accepted_zero_rejected(self) -> None:
        self.assertEqual(BucketSpec("k", 1, 1).capacity, 1)
        with self.assertRaises(ValueError):
            BucketSpec("k", 0, 1)

    def test_capacity_upper_bound(self) -> None:
        self.assertEqual(BucketSpec("k", MAX_SAFE_NUMBER, 1).capacity, MAX_SAFE_NUMBER)
        with self.assertRaises(ValueError):
            BucketSpec("k", MAX_SAFE_NUMBER + 1, 1)

    def test_capacity_rejects_bool_float_and_str(self) -> None:
        for bad in (True, 2.0, "3", None):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                BucketSpec("k", bad, 1)  # type: ignore[arg-type]

    def test_refill_rejects_zero_negative_and_non_finite(self) -> None:
        for bad in (0, 0.0, -1, -0.5):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                BucketSpec("k", 1, bad)
        for bad in (math.nan, math.inf, -math.inf):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                BucketSpec("k", 1, bad)

    def test_refill_rejects_non_numbers(self) -> None:
        for bad in (True, "1", None, [1]):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                BucketSpec("k", 1, bad)  # type: ignore[arg-type]

    def test_refill_rejects_huge_int_without_overflow_error(self) -> None:
        with self.assertRaises(ValueError):
            BucketSpec("k", 1, 10**400)

    def test_key_must_be_non_empty_string(self) -> None:
        with self.assertRaises(ValueError):
            BucketSpec("", 1, 1)
        for bad in (None, 1, ["k"], b"k"):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                BucketSpec(bad, 1, 1)  # type: ignore[arg-type]


class TestParseBucketSpec(unittest.TestCase):
    def test_mapping_record(self) -> None:
        spec = parse_bucket_spec({"key": "u", "capacity": 2, "refill_per_second": 0.5})
        self.assertEqual(spec, BucketSpec("u", 2, 0.5))

    def test_existing_spec_passes_through(self) -> None:
        spec = BucketSpec("u", 2, 1)
        self.assertIs(parse_bucket_spec(spec), spec)

    def test_missing_field(self) -> None:
        with self.assertRaises(ValueError):
            parse_bucket_spec({"key": "u", "capacity": 2})

    def test_unknown_field(self) -> None:
        with self.assertRaises(ValueError):
            parse_bucket_spec({"key": "u", "capacity": 2, "refill_per_second": 1, "x": 1})

    def test_non_mapping_record(self) -> None:
        for bad in (["u", 2, 1], "u", None, 3):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                parse_bucket_spec(bad)


class TestLimiterConstruction(unittest.TestCase):
    def test_empty_specs_allowed(self) -> None:
        self.assertEqual(TokenBucketLimiter([]).keys(), [])

    def test_keys_sorted_regardless_of_input_order(self) -> None:
        lim = TokenBucketLimiter([BucketSpec("b", 1, 1), BucketSpec("a", 1, 1), BucketSpec("c", 1, 1)])
        self.assertEqual(lim.keys(), ["a", "b", "c"])

    def test_duplicate_key_rejected(self) -> None:
        with self.assertRaises(ValueError):
            TokenBucketLimiter([BucketSpec("a", 1, 1), BucketSpec("a", 2, 2)])

    def test_mapping_records_accepted(self) -> None:
        lim = TokenBucketLimiter([{"key": "a", "capacity": 2, "refill_per_second": 1}])
        self.assertEqual(lim.spec("a"), BucketSpec("a", 2, 1))

    def test_specs_must_be_iterable(self) -> None:
        for bad in (None, 5, "abc", {"key": "a"}):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                TokenBucketLimiter(bad)  # type: ignore[arg-type]

    def test_malformed_record_in_specs_rejected(self) -> None:
        with self.assertRaises(TypeError):
            TokenBucketLimiter([BucketSpec("a", 1, 1), ["a", 1, 1]])  # type: ignore[list-item]


class TestAcquire(unittest.TestCase):
    def test_bucket_starts_full_and_drains(self) -> None:
        lim = limiter(BucketSpec("a", 3, 1.0))
        results = [lim.try_acquire("a", 0) for _ in range(4)]
        self.assertEqual([r.allowed for r in results], [True, True, True, False])
        self.assertEqual([r.remaining for r in results[:3]], [2.0, 1.0, 0.0])

    def test_refusal_reports_retry_after(self) -> None:
        lim = limiter(BucketSpec("a", 1, 2.0))
        lim.try_acquire("a", 0)
        denied = lim.try_acquire("a", 0.1)
        self.assertFalse(denied.allowed)
        self.assertAlmostEqual(denied.retry_after, 0.4)
        self.assertEqual(denied.remaining, 0.2)

    def test_refused_call_does_not_consume(self) -> None:
        lim = limiter(BucketSpec("a", 2, 1.0))
        lim.try_acquire("a", 0, cost=2)
        self.assertFalse(lim.try_acquire("a", 0, cost=1).allowed)
        self.assertFalse(lim.try_acquire("a", 0.5, cost=1).allowed)
        self.assertTrue(lim.try_acquire("a", 1.0, cost=1).allowed)

    def test_refill_capped_at_capacity(self) -> None:
        lim = limiter(BucketSpec("a", 3, 10.0))
        lim.try_acquire("a", 0, cost=3)
        self.assertEqual(lim.available("a", 100), 3.0)

    def test_fractional_refill_is_exact(self) -> None:
        lim = limiter(BucketSpec("a", 10, 0.5))
        lim.try_acquire("a", 0, cost=10)
        self.assertEqual(lim.available("a", 3), 1.5)
        self.assertEqual(lim.wait_time("a", 3, cost=2), 1.0)

    def test_result_is_typed_record(self) -> None:
        r = limiter().try_acquire("a", 0, cost=2)
        self.assertIsInstance(r, AcquireResult)
        self.assertEqual((r.key, r.allowed, r.cost, r.remaining, r.retry_after),
                         ("a", True, 2, 1.0, 0.0))

    def test_cost_boundaries(self) -> None:
        lim = limiter(BucketSpec("a", 4, 1.0))
        self.assertEqual(lim.try_acquire("a", 0, cost=4).remaining, 0.0)
        with self.assertRaises(ValueError):
            lim.try_acquire("a", 0, cost=5)  # exceeds burst ceiling
        with self.assertRaises(ValueError):
            lim.try_acquire("a", 0, cost=0)

    def test_cost_type_checked(self) -> None:
        lim = limiter()
        for bad in (True, 1.0, "1", None):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                lim.try_acquire("a", 0, cost=bad)  # type: ignore[arg-type]

    def test_default_cost_is_one(self) -> None:
        self.assertEqual(limiter().try_acquire("a", 0).cost, 1)


class TestKeysAreIndependent(unittest.TestCase):
    def test_draining_one_key_leaves_others_full(self) -> None:
        lim = TokenBucketLimiter([BucketSpec("a", 1, 1), BucketSpec("b", 1, 1)])
        self.assertTrue(lim.try_acquire("a", 0).allowed)
        self.assertFalse(lim.try_acquire("a", 0).allowed)
        self.assertTrue(lim.try_acquire("b", 0).allowed)

    def test_unknown_key_rejected(self) -> None:
        with self.assertRaises(ValueError):
            limiter().try_acquire("zzz", 0)
        with self.assertRaises(ValueError):
            limiter().available("zzz", 0)
        with self.assertRaises(ValueError):
            limiter().spec("zzz")

    def test_key_type_checked(self) -> None:
        for bad in (None, 1, ["a"], ""):
            with self.subTest(bad=bad), self.assertRaises((TypeError, ValueError)):
                limiter().try_acquire(bad, 0)  # type: ignore[arg-type]


class TestWaitTime(unittest.TestCase):
    def test_zero_when_enough_tokens(self) -> None:
        self.assertEqual(limiter().wait_time("a", 0), 0.0)

    def test_wait_does_not_consume(self) -> None:
        lim = limiter(BucketSpec("a", 1, 1.0))
        lim.try_acquire("a", 0)
        self.assertEqual(lim.wait_time("a", 0.25), 0.75)
        self.assertEqual(lim.wait_time("a", 0.25), 0.75)
        self.assertTrue(lim.try_acquire("a", 1.0).allowed)

    def test_wait_matches_retry_after(self) -> None:
        lim = limiter(BucketSpec("a", 5, 3.0))
        lim.try_acquire("a", 0, cost=5)
        expected = lim.wait_time("a", 0, cost=4)
        self.assertEqual(lim.try_acquire("a", 0, cost=4).retry_after, expected)
        self.assertAlmostEqual(expected, 4 / 3)

    def test_wait_after_acquire_is_exact_boundary(self) -> None:
        lim = limiter(BucketSpec("a", 1, 4.0))
        lim.try_acquire("a", 0)
        self.assertFalse(lim.try_acquire("a", 0.24).allowed)
        self.assertTrue(lim.try_acquire("a", 0.25).allowed)

    def test_huge_wait_becomes_inf_not_overflow(self) -> None:
        lim = limiter(BucketSpec("a", MAX_SAFE_NUMBER, 5e-324))
        lim.try_acquire("a", 0, cost=MAX_SAFE_NUMBER)
        self.assertEqual(lim.wait_time("a", 0, cost=MAX_SAFE_NUMBER), math.inf)


class TestTimeHandling(unittest.TestCase):
    def test_time_backwards_rejected(self) -> None:
        lim = limiter()
        lim.try_acquire("a", 10)
        with self.assertRaises(ValueError):
            lim.try_acquire("a", 9)
        with self.assertRaises(ValueError):
            lim.available("a", 9)
        with self.assertRaises(ValueError):
            lim.wait_time("a", 9)

    def test_same_time_allowed(self) -> None:
        lim = limiter(BucketSpec("a", 1, 1.0))
        lim.try_acquire("a", 5)
        self.assertFalse(lim.try_acquire("a", 5).allowed)

    def test_int_and_float_now_accepted(self) -> None:
        lim = limiter(BucketSpec("a", 2, 1.0))
        lim.try_acquire("a", 0)
        self.assertEqual(lim.available("a", 1), 2.0)
        self.assertEqual(lim.available("a", 1.5), 2.0)

    def test_now_rejects_bad_values(self) -> None:
        lim = limiter()
        for bad in (math.nan, math.inf, -math.inf):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                lim.try_acquire("a", bad)
        for bad in (True, "0", None, [0]):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                lim.try_acquire("a", bad)  # type: ignore[arg-type]

    def test_now_huge_int_rejected_without_overflow_error(self) -> None:
        with self.assertRaises(ValueError):
            limiter().try_acquire("a", 10**400)

    def test_negative_now_is_a_valid_timeline(self) -> None:
        lim = limiter(BucketSpec("a", 1, 1.0))
        lim.try_acquire("a", -5)
        self.assertTrue(lim.try_acquire("a", -4).allowed)


class TestAvailable(unittest.TestCase):
    def test_available_is_read_only(self) -> None:
        lim = limiter(BucketSpec("a", 2, 1.0))
        lim.try_acquire("a", 0)
        self.assertEqual(lim.available("a", 0.5), 1.5)
        self.assertEqual(lim.available("a", 0.5), 1.5)
        self.assertEqual(lim.try_acquire("a", 0.5, cost=2).allowed, False)
        self.assertEqual(lim.try_acquire("a", 0.5, cost=1).remaining, 0.5)


if __name__ == "__main__":
    unittest.main()
