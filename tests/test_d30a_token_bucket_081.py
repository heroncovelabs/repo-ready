import dataclasses
import unittest

from repo_ready.d30a_token_bucket_081 import (
    MAX_INT,
    AcquireResult,
    BucketSpec,
    BucketState,
    MultiKeyTokenBucket,
    refill,
    wait_time_ms,
)


class TestBucketSpec(unittest.TestCase):
    def test_valid_spec(self) -> None:
        spec = BucketSpec(capacity=5, refill_tokens=2, refill_interval_ms=100)
        self.assertEqual(spec.capacity, 5)
        self.assertEqual(spec.refill_tokens, 2)
        self.assertEqual(spec.refill_interval_ms, 100)

    def test_boundary_values_accepted(self) -> None:
        BucketSpec(capacity=1, refill_tokens=1, refill_interval_ms=1)
        BucketSpec(capacity=MAX_INT, refill_tokens=MAX_INT, refill_interval_ms=MAX_INT)

    def test_zero_or_negative_rejected(self) -> None:
        for field in ("capacity", "refill_tokens", "refill_interval_ms"):
            for bad in (0, -1):
                kwargs = {"capacity": 1, "refill_tokens": 1, "refill_interval_ms": 1}
                kwargs[field] = bad
                with self.subTest(field=field, value=bad):
                    with self.assertRaises(ValueError):
                        BucketSpec(**kwargs)

    def test_above_max_rejected(self) -> None:
        with self.assertRaises(ValueError):
            BucketSpec(capacity=MAX_INT + 1, refill_tokens=1, refill_interval_ms=1)

    def test_wrong_types_rejected(self) -> None:
        for bad in (1.0, "1", None, True, [1]):
            with self.subTest(value=bad):
                with self.assertRaises(TypeError):
                    BucketSpec(capacity=bad, refill_tokens=1, refill_interval_ms=1)

    def test_frozen(self) -> None:
        spec = BucketSpec(capacity=1, refill_tokens=1, refill_interval_ms=1)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            spec.capacity = 2  # type: ignore[misc]


class TestBucketState(unittest.TestCase):
    def test_valid_state(self) -> None:
        state = BucketState(tokens=0, last_refill_ms=0)
        self.assertEqual(state.tokens, 0)

    def test_negative_rejected(self) -> None:
        with self.assertRaises(ValueError):
            BucketState(tokens=-1, last_refill_ms=0)
        with self.assertRaises(ValueError):
            BucketState(tokens=0, last_refill_ms=-1)

    def test_wrong_type_rejected(self) -> None:
        with self.assertRaises(TypeError):
            BucketState(tokens=1.5, last_refill_ms=0)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            BucketState(tokens=1, last_refill_ms=False)  # type: ignore[arg-type]


class TestRefill(unittest.TestCase):
    def setUp(self) -> None:
        self.spec = BucketSpec(capacity=5, refill_tokens=2, refill_interval_ms=100)

    def test_no_full_interval_no_change(self) -> None:
        state = BucketState(tokens=1, last_refill_ms=0)
        self.assertIs(refill(state, self.spec, 99), state)

    def test_whole_intervals_credited(self) -> None:
        state = refill(BucketState(tokens=0, last_refill_ms=0), self.spec, 250)
        self.assertEqual(state, BucketState(tokens=4, last_refill_ms=200))

    def test_partial_interval_carried_over(self) -> None:
        state = refill(BucketState(tokens=0, last_refill_ms=0), self.spec, 150)
        self.assertEqual(state, BucketState(tokens=2, last_refill_ms=100))
        state = refill(state, self.spec, 200)
        self.assertEqual(state, BucketState(tokens=4, last_refill_ms=200))

    def test_capped_at_capacity_resets_clock(self) -> None:
        state = refill(BucketState(tokens=3, last_refill_ms=0), self.spec, 1000)
        self.assertEqual(state, BucketState(tokens=5, last_refill_ms=1000))

    def test_exact_capacity_reached(self) -> None:
        state = refill(BucketState(tokens=3, last_refill_ms=0), self.spec, 100)
        self.assertEqual(state, BucketState(tokens=5, last_refill_ms=100))

    def test_already_full_resets_clock(self) -> None:
        state = refill(BucketState(tokens=5, last_refill_ms=0), self.spec, 50)
        self.assertEqual(state, BucketState(tokens=5, last_refill_ms=50))

    def test_clock_going_backwards_rejected(self) -> None:
        with self.assertRaises(ValueError):
            refill(BucketState(tokens=0, last_refill_ms=10), self.spec, 9)

    def test_bad_arguments_rejected(self) -> None:
        state = BucketState(tokens=0, last_refill_ms=0)
        with self.assertRaises(TypeError):
            refill({"tokens": 0}, self.spec, 0)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            refill(state, None, 0)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            refill(state, self.spec, 1.0)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            refill(state, self.spec, -1)

    def test_huge_time_no_overflow_error(self) -> None:
        state = refill(BucketState(tokens=0, last_refill_ms=0), self.spec, MAX_INT)
        self.assertEqual(state.tokens, 5)
        self.assertEqual(state.last_refill_ms, MAX_INT)


class TestWaitTime(unittest.TestCase):
    def setUp(self) -> None:
        self.spec = BucketSpec(capacity=5, refill_tokens=2, refill_interval_ms=100)

    def test_enough_tokens_zero_wait(self) -> None:
        self.assertEqual(wait_time_ms(BucketState(3, 0), self.spec, 0, cost=3), 0)

    def test_one_interval_needed(self) -> None:
        self.assertEqual(wait_time_ms(BucketState(0, 0), self.spec, 0, cost=1), 100)

    def test_multiple_intervals_needed(self) -> None:
        # need 5 tokens, 2 per interval -> 3 intervals
        self.assertEqual(wait_time_ms(BucketState(0, 0), self.spec, 0, cost=5), 300)

    def test_wait_accounts_for_elapsed_time(self) -> None:
        self.assertEqual(wait_time_ms(BucketState(0, 0), self.spec, 30, cost=1), 70)

    def test_cost_above_capacity_rejected(self) -> None:
        with self.assertRaises(ValueError):
            wait_time_ms(BucketState(0, 0), self.spec, 0, cost=6)

    def test_bad_cost_rejected(self) -> None:
        with self.assertRaises(ValueError):
            wait_time_ms(BucketState(0, 0), self.spec, 0, cost=0)
        with self.assertRaises(TypeError):
            wait_time_ms(BucketState(0, 0), self.spec, 0, cost=1.0)  # type: ignore[arg-type]


class TestMultiKeyTokenBucket(unittest.TestCase):
    def setUp(self) -> None:
        self.spec = BucketSpec(capacity=2, refill_tokens=1, refill_interval_ms=10)

    def test_buckets_start_full(self) -> None:
        limiter = MultiKeyTokenBucket(self.spec)
        self.assertEqual(limiter.available("a", 0), 2)

    def test_burst_then_deny(self) -> None:
        limiter = MultiKeyTokenBucket(self.spec)
        first = limiter.try_acquire("a", 0)
        second = limiter.try_acquire("a", 0)
        third = limiter.try_acquire("a", 0)
        self.assertEqual(first, AcquireResult("a", True, 1, 1, 0))
        self.assertEqual(second, AcquireResult("a", True, 1, 0, 0))
        self.assertEqual(third, AcquireResult("a", False, 1, 0, 10))

    def test_denied_request_takes_nothing(self) -> None:
        limiter = MultiKeyTokenBucket(self.spec)
        limiter.try_acquire("a", 0, cost=2)
        limiter.try_acquire("a", 0, cost=1)
        self.assertEqual(limiter.available("a", 0), 0)

    def test_refill_restores_tokens(self) -> None:
        limiter = MultiKeyTokenBucket(self.spec)
        limiter.try_acquire("a", 0, cost=2)
        self.assertFalse(limiter.try_acquire("a", 9).allowed)
        self.assertTrue(limiter.try_acquire("a", 10).allowed)

    def test_keys_are_independent(self) -> None:
        limiter = MultiKeyTokenBucket(self.spec)
        limiter.try_acquire("a", 0, cost=2)
        self.assertTrue(limiter.try_acquire("b", 0, cost=2).allowed)
        self.assertFalse(limiter.try_acquire("a", 0).allowed)

    def test_wait_time_matches_retry_after(self) -> None:
        limiter = MultiKeyTokenBucket(self.spec)
        limiter.try_acquire("a", 0, cost=2)
        self.assertEqual(limiter.wait_time("a", 4, cost=2), 16)
        denied = limiter.try_acquire("a", 4, cost=2)
        self.assertEqual(denied.retry_after_ms, 16)
        self.assertTrue(limiter.try_acquire("a", 20, cost=2).allowed)

    def test_wait_time_zero_when_available(self) -> None:
        limiter = MultiKeyTokenBucket(self.spec)
        self.assertEqual(limiter.wait_time("a", 0), 0)

    def test_cost_above_capacity_rejected(self) -> None:
        limiter = MultiKeyTokenBucket(self.spec)
        with self.assertRaises(ValueError):
            limiter.try_acquire("a", 0, cost=3)
        with self.assertRaises(ValueError):
            limiter.wait_time("a", 0, cost=3)

    def test_clock_monotonic_across_keys(self) -> None:
        limiter = MultiKeyTokenBucket(self.spec)
        limiter.try_acquire("a", 50)
        with self.assertRaises(ValueError):
            limiter.try_acquire("b", 49)
        self.assertEqual(limiter.clock_ms, 50)

    def test_start_ms_sets_clock(self) -> None:
        limiter = MultiKeyTokenBucket(self.spec, start_ms=100)
        self.assertEqual(limiter.clock_ms, 100)
        with self.assertRaises(ValueError):
            limiter.available("a", 99)

    def test_invalid_key_rejected(self) -> None:
        limiter = MultiKeyTokenBucket(self.spec)
        with self.assertRaises(ValueError):
            limiter.try_acquire("", 0)
        for bad in (None, 1, b"a", ("a",), ["a"]):
            with self.subTest(key=bad):
                with self.assertRaises(TypeError):
                    limiter.try_acquire(bad, 0)  # type: ignore[arg-type]
                with self.assertRaises(TypeError):
                    limiter.available(bad, 0)  # type: ignore[arg-type]

    def test_invalid_time_rejected_without_state_change(self) -> None:
        limiter = MultiKeyTokenBucket(self.spec)
        for bad in (-1, 1.0, "0", None, True):
            with self.subTest(now=bad):
                with self.assertRaises((TypeError, ValueError)):
                    limiter.try_acquire("a", bad)  # type: ignore[arg-type]
        self.assertEqual(limiter.snapshot(), ())
        self.assertEqual(limiter.clock_ms, 0)

    def test_invalid_cost_rejected(self) -> None:
        limiter = MultiKeyTokenBucket(self.spec)
        with self.assertRaises(ValueError):
            limiter.try_acquire("a", 0, cost=0)
        with self.assertRaises(TypeError):
            limiter.try_acquire("a", 0, cost=True)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            limiter.try_acquire("a", 0, cost=[1])  # type: ignore[arg-type]

    def test_bad_spec_rejected(self) -> None:
        with self.assertRaises(TypeError):
            MultiKeyTokenBucket({"capacity": 1})  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            MultiKeyTokenBucket(self.spec, start_ms=None)  # type: ignore[arg-type]

    def test_snapshot_sorted_by_key(self) -> None:
        limiter = MultiKeyTokenBucket(self.spec)
        limiter.try_acquire("zeta", 0)
        limiter.try_acquire("alpha", 0)
        limiter.try_acquire("mid", 0)
        keys = [k for k, _ in limiter.snapshot()]
        self.assertEqual(keys, ["alpha", "mid", "zeta"])

    def test_snapshot_empty(self) -> None:
        self.assertEqual(MultiKeyTokenBucket(self.spec).snapshot(), ())

    def test_load_round_trip(self) -> None:
        source = MultiKeyTokenBucket(self.spec)
        source.try_acquire("a", 5, cost=2)
        source.try_acquire("b", 7)
        target = MultiKeyTokenBucket(self.spec, start_ms=7)
        target.load(source.snapshot())
        self.assertEqual(target.snapshot(), source.snapshot())

    def test_load_accepts_empty(self) -> None:
        limiter = MultiKeyTokenBucket(self.spec)
        limiter.try_acquire("a", 0)
        limiter.load([])
        self.assertEqual(limiter.snapshot(), ())

    def test_load_rejects_malformed_records(self) -> None:
        limiter = MultiKeyTokenBucket(self.spec)
        good = ("a", BucketState(1, 0))
        cases = {
            "not a tuple": [["a", BucketState(1, 0)]],
            "wrong length": [("a", BucketState(1, 0), 3)],
            "bad key type": [(1, BucketState(1, 0))],
            "empty key": [("", BucketState(1, 0))],
            "bad state type": [("a", (1, 0))],
            "too many tokens": [("a", BucketState(3, 0))],
            "future clock": [("a", BucketState(1, 1))],
            "duplicate": [good, good],
        }
        for label, records in cases.items():
            with self.subTest(case=label):
                with self.assertRaises((TypeError, ValueError)):
                    limiter.load(records)  # type: ignore[arg-type]
        self.assertEqual(limiter.snapshot(), ())

    def test_load_rejects_non_iterable(self) -> None:
        limiter = MultiKeyTokenBucket(self.spec)
        for bad in (None, 5, "ab", {"a": BucketState(1, 0)}):
            with self.subTest(value=bad):
                with self.assertRaises(TypeError):
                    limiter.load(bad)  # type: ignore[arg-type]

    def test_deterministic_sequence(self) -> None:
        def run() -> list[AcquireResult]:
            limiter = MultiKeyTokenBucket(self.spec)
            out = []
            for now, key in [(0, "a"), (0, "a"), (0, "b"), (5, "a"), (10, "a"), (25, "b")]:
                out.append(limiter.try_acquire(key, now))
            return out

        self.assertEqual(run(), run())


if __name__ == "__main__":
    unittest.main()
