import math
import unittest
from dataclasses import FrozenInstanceError
from fractions import Fraction

from repo_ready.d30b_token_bucket_011 import (
    AcquireResult,
    BucketSpec,
    BucketState,
    TokenBucketLimiter,
    refill,
    specs_from_records,
)

FAST = BucketSpec(capacity=3, refill_tokens=1, refill_interval_ms=100)
SLOW = BucketSpec(capacity=2, refill_tokens=3, refill_interval_ms=1000)


def record(**overrides: object) -> dict[str, object]:
    base: dict[str, object] = {
        "key": "api",
        "capacity": 5,
        "refill_tokens": 2,
        "refill_interval_ms": 50,
    }
    base.update(overrides)
    return base


class TestBucketSpec(unittest.TestCase):
    def test_valid_spec_is_frozen(self) -> None:
        spec = BucketSpec(1, 1, 1)
        with self.assertRaises(FrozenInstanceError):
            spec.capacity = 2  # type: ignore[misc]

    def test_minimum_values_accepted(self) -> None:
        self.assertEqual(BucketSpec(1, 1, 1).capacity, 1)

    def test_rejects_zero_and_negative(self) -> None:
        for args in [(0, 1, 1), (1, 0, 1), (1, 1, 0), (-1, 1, 1), (1, -5, 1), (1, 1, -1)]:
            with self.subTest(args=args), self.assertRaises(ValueError):
                BucketSpec(*args)

    def test_rejects_bool_float_and_str(self) -> None:
        for args in [(True, 1, 1), (1, False, 1), (1, 1, 1.0), ("3", 1, 1), (None, 1, 1)]:
            with self.subTest(args=args), self.assertRaises(TypeError):
                BucketSpec(*args)  # type: ignore[arg-type]

    def test_huge_int_is_allowed_without_overflow(self) -> None:
        spec = BucketSpec(10**400, 1, 1)
        self.assertEqual(spec.capacity, 10**400)


class TestBucketStateAndRefill(unittest.TestCase):
    def test_state_requires_fraction_tokens(self) -> None:
        with self.assertRaises(TypeError):
            BucketState("k", 3, 0)  # type: ignore[arg-type]

    def test_state_rejects_bad_key_and_time(self) -> None:
        with self.assertRaises(ValueError):
            BucketState("", Fraction(1), 0)
        with self.assertRaises(TypeError):
            BucketState(None, Fraction(1), 0)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            BucketState("k", Fraction(1), -1)
        with self.assertRaises(TypeError):
            BucketState("k", Fraction(1), 1.5)  # type: ignore[arg-type]

    def test_refill_adds_fractional_tokens_exactly(self) -> None:
        state = BucketState("k", Fraction(0), 0)
        out = refill(state, SLOW, 500)
        self.assertEqual(out.tokens, Fraction(3, 2))
        self.assertEqual(out.updated_at_ms, 500)

    def test_refill_caps_at_capacity(self) -> None:
        state = BucketState("k", Fraction(0), 0)
        out = refill(state, FAST, 10_000)
        self.assertEqual(out.tokens, Fraction(3))

    def test_refill_same_time_is_noop(self) -> None:
        state = BucketState("k", Fraction(1, 2), 40)
        self.assertEqual(refill(state, FAST, 40), state)

    def test_refill_rejects_backwards_time(self) -> None:
        state = BucketState("k", Fraction(1), 100)
        with self.assertRaises(ValueError):
            refill(state, FAST, 99)

    def test_refill_rejects_wrong_types(self) -> None:
        state = BucketState("k", Fraction(1), 0)
        with self.assertRaises(TypeError):
            refill({"k": 1}, FAST, 0)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            refill(state, [1, 2], 0)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            refill(state, FAST, 1.0)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            refill(state, FAST, -1)


class TestLimiterAcquire(unittest.TestCase):
    def test_new_key_starts_full_and_burst_is_limited(self) -> None:
        limiter = TokenBucketLimiter({"a": FAST})
        results = [limiter.acquire("a", 0) for _ in range(4)]
        self.assertEqual([r.allowed for r in results], [True, True, True, False])
        self.assertEqual(results[-1].retry_after_ms, 100)
        self.assertEqual(results[-1].remaining, Fraction(0))

    def test_result_fields(self) -> None:
        limiter = TokenBucketLimiter({"a": FAST})
        result = limiter.acquire("a", 0, cost=2)
        self.assertEqual(result, AcquireResult("a", True, 2, Fraction(1), 0))

    def test_refill_restores_tokens_over_time(self) -> None:
        limiter = TokenBucketLimiter({"a": FAST})
        for _ in range(3):
            limiter.acquire("a", 0)
        self.assertFalse(limiter.acquire("a", 99).allowed)
        self.assertTrue(limiter.acquire("a", 100).allowed)

    def test_retry_after_is_sufficient_and_minimal(self) -> None:
        spec = BucketSpec(capacity=4, refill_tokens=3, refill_interval_ms=1000)
        limiter = TokenBucketLimiter({"a": spec})
        limiter.acquire("a", 0, cost=4)
        denied = limiter.acquire("a", 0, cost=2)
        self.assertFalse(denied.allowed)
        # 2 tokens at 3 per 1000 ms need ceil(2000 / 3) = 667 ms.
        self.assertEqual(denied.retry_after_ms, 667)
        self.assertTrue(limiter.acquire("a", 667, cost=2).allowed)

    def test_denied_request_does_not_consume(self) -> None:
        limiter = TokenBucketLimiter({"a": FAST})
        limiter.acquire("a", 0, cost=3)
        self.assertFalse(limiter.acquire("a", 0, cost=1).allowed)
        self.assertFalse(limiter.acquire("a", 0, cost=1).allowed)
        self.assertTrue(limiter.acquire("a", 100, cost=1).allowed)

    def test_keys_are_independent(self) -> None:
        limiter = TokenBucketLimiter({"a": FAST, "b": FAST})
        for _ in range(3):
            limiter.acquire("a", 0)
        self.assertFalse(limiter.acquire("a", 0).allowed)
        self.assertTrue(limiter.acquire("b", 0).allowed)

    def test_cost_equal_to_capacity_allowed(self) -> None:
        limiter = TokenBucketLimiter({"a": FAST})
        self.assertTrue(limiter.acquire("a", 0, cost=3).allowed)

    def test_cost_above_capacity_rejected(self) -> None:
        limiter = TokenBucketLimiter({"a": FAST})
        with self.assertRaises(ValueError):
            limiter.acquire("a", 0, cost=4)
        with self.assertRaises(ValueError):
            limiter.wait_time_ms("a", 0, cost=4)

    def test_invalid_cost_rejected(self) -> None:
        limiter = TokenBucketLimiter({"a": FAST})
        for cost in [0, -1, True, 1.0, "1", None]:
            with self.subTest(cost=cost), self.assertRaises((TypeError, ValueError)):
                limiter.acquire("a", 0, cost=cost)  # type: ignore[arg-type]

    def test_unknown_key_raises_key_error(self) -> None:
        limiter = TokenBucketLimiter({"a": FAST})
        with self.assertRaises(KeyError):
            limiter.acquire("zzz", 0)

    def test_malformed_key_rejected_before_lookup(self) -> None:
        limiter = TokenBucketLimiter({"a": FAST})
        with self.assertRaises(TypeError):
            limiter.acquire(["a"], 0)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            limiter.acquire(None, 0)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            limiter.acquire("", 0)

    def test_invalid_now_rejected(self) -> None:
        limiter = TokenBucketLimiter({"a": FAST})
        with self.assertRaises(TypeError):
            limiter.acquire("a", 1.5)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            limiter.acquire("a", True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            limiter.acquire("a", -1)

    def test_backwards_clock_for_key_rejected(self) -> None:
        limiter = TokenBucketLimiter({"a": FAST})
        limiter.acquire("a", 500)
        with self.assertRaises(ValueError):
            limiter.acquire("a", 499)

    def test_huge_time_values_do_not_overflow(self) -> None:
        limiter = TokenBucketLimiter({"a": FAST})
        limiter.acquire("a", 0, cost=3)
        self.assertTrue(limiter.acquire("a", 10**30).allowed)


class TestWaitTime(unittest.TestCase):
    def test_wait_zero_when_available(self) -> None:
        limiter = TokenBucketLimiter({"a": FAST})
        self.assertEqual(limiter.wait_time_ms("a", 0, cost=3), 0)

    def test_wait_time_does_not_consume(self) -> None:
        limiter = TokenBucketLimiter({"a": FAST})
        limiter.acquire("a", 0, cost=3)
        self.assertEqual(limiter.wait_time_ms("a", 0, cost=2), 200)
        self.assertEqual(limiter.wait_time_ms("a", 0, cost=2), 200)
        self.assertEqual(limiter.wait_time_ms("a", 200, cost=2), 0)

    def test_wait_time_matches_acquire_retry(self) -> None:
        limiter = TokenBucketLimiter({"a": SLOW})
        limiter.acquire("a", 0, cost=2)
        expected = limiter.wait_time_ms("a", 10, cost=2)
        self.assertEqual(limiter.acquire("a", 10, cost=2).retry_after_ms, expected)

    def test_wait_time_is_ceiling(self) -> None:
        spec = BucketSpec(capacity=10, refill_tokens=7, refill_interval_ms=11)
        limiter = TokenBucketLimiter({"a": spec})
        limiter.acquire("a", 0, cost=10)
        wait = limiter.wait_time_ms("a", 0, cost=10)
        self.assertEqual(wait, math.ceil(Fraction(10 * 11, 7)))
        self.assertTrue(limiter.acquire("a", wait, cost=10).allowed)
        limiter2 = TokenBucketLimiter({"a": spec})
        limiter2.acquire("a", 0, cost=10)
        self.assertFalse(limiter2.acquire("a", wait - 1, cost=10).allowed)

    def test_wait_time_unknown_key(self) -> None:
        limiter = TokenBucketLimiter({"a": FAST})
        with self.assertRaises(KeyError):
            limiter.wait_time_ms("b", 0)


class TestLimiterConstruction(unittest.TestCase):
    def test_keys_sorted(self) -> None:
        limiter = TokenBucketLimiter({"zeta": FAST, "alpha": SLOW, "mid": FAST})
        self.assertEqual(limiter.keys, ("alpha", "mid", "zeta"))

    def test_empty_specs_allowed_but_every_key_unknown(self) -> None:
        limiter = TokenBucketLimiter({})
        self.assertEqual(limiter.keys, ())
        with self.assertRaises(KeyError):
            limiter.acquire("a", 0)

    def test_specs_must_be_mapping(self) -> None:
        with self.assertRaises(TypeError):
            TokenBucketLimiter([("a", FAST)])  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            TokenBucketLimiter(None)  # type: ignore[arg-type]

    def test_spec_values_must_be_bucket_specs(self) -> None:
        with self.assertRaises(TypeError):
            TokenBucketLimiter({"a": {"capacity": 1}})  # type: ignore[dict-item]
        with self.assertRaises(TypeError):
            TokenBucketLimiter({"a": [1, 1, 1]})  # type: ignore[dict-item]

    def test_spec_keys_must_be_nonempty_str(self) -> None:
        with self.assertRaises(TypeError):
            TokenBucketLimiter({1: FAST})  # type: ignore[dict-item]
        with self.assertRaises(ValueError):
            TokenBucketLimiter({"": FAST})

    def test_snapshot_sorted_and_only_touched_keys(self) -> None:
        limiter = TokenBucketLimiter({"b": FAST, "a": FAST, "c": FAST})
        self.assertEqual(limiter.snapshot(), ())
        limiter.acquire("c", 0)
        limiter.acquire("a", 5)
        snap = limiter.snapshot()
        self.assertEqual([s.key for s in snap], ["a", "c"])
        self.assertEqual(snap[0].updated_at_ms, 5)
        self.assertEqual(snap[1].tokens, Fraction(2))

    def test_is_deterministic_across_instances(self) -> None:
        def run() -> list[tuple[bool, int]]:
            limiter = TokenBucketLimiter({"x": FAST, "y": SLOW})
            out = []
            for t, key in [(0, "x"), (0, "y"), (50, "x"), (60, "x"), (900, "y"), (1000, "y")]:
                r = limiter.acquire(key, t)
                out.append((r.allowed, r.retry_after_ms))
            return out

        self.assertEqual(run(), run())


class TestSpecsFromRecords(unittest.TestCase):
    def test_happy_path_sorted_by_key(self) -> None:
        specs = specs_from_records([record(key="zeta"), record(key="alpha", capacity=9)])
        self.assertEqual(list(specs), ["alpha", "zeta"])
        self.assertEqual(specs["alpha"], BucketSpec(9, 2, 50))

    def test_empty_records_gives_empty_mapping(self) -> None:
        self.assertEqual(specs_from_records([]), {})

    def test_records_feed_limiter(self) -> None:
        limiter = TokenBucketLimiter(specs_from_records([record()]))
        self.assertEqual(limiter.keys, ("api",))
        self.assertTrue(limiter.acquire("api", 0, cost=5).allowed)

    def test_records_must_be_iterable_not_text_or_mapping(self) -> None:
        with self.assertRaises(TypeError):
            specs_from_records("abc")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            specs_from_records(record())  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            specs_from_records(None)  # type: ignore[arg-type]

    def test_record_must_be_mapping(self) -> None:
        for bad in [["api", 5, 2, 50], "api", None, 3]:
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                specs_from_records([bad])  # type: ignore[list-item]

    def test_missing_field_rejected(self) -> None:
        for field in ["key", "capacity", "refill_tokens", "refill_interval_ms"]:
            rec = record()
            del rec[field]
            with self.subTest(field=field), self.assertRaises(ValueError):
                specs_from_records([rec])

    def test_unknown_field_rejected(self) -> None:
        with self.assertRaises(ValueError):
            specs_from_records([record(extra=1)])

    def test_duplicate_key_rejected(self) -> None:
        with self.assertRaises(ValueError):
            specs_from_records([record(), record(capacity=7)])

    def test_bad_field_values_rejected(self) -> None:
        cases = [
            record(key=""),
            record(key=None),
            record(key=["api"]),
            record(capacity=0),
            record(capacity=True),
            record(refill_tokens="2"),
            record(refill_interval_ms=2.0),
            record(refill_interval_ms=-50),
        ]
        for rec in cases:
            with self.subTest(rec=rec):
                with self.assertRaises((TypeError, ValueError)):
                    specs_from_records([rec])

    def test_bad_record_after_good_one_still_fails(self) -> None:
        with self.assertRaises(TypeError):
            specs_from_records([record(key="a"), 42])  # type: ignore[list-item]


if __name__ == "__main__":
    unittest.main()
