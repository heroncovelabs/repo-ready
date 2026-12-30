import unittest
from fractions import Fraction

from repo_ready.d30b_token_bucket_061 import (
    AcquireResult,
    BucketSpec,
    MultiKeyTokenBucket,
    refill_tokens,
    wait_ticks_for,
)


def spec(key="a", capacity=10, rate=1):
    return BucketSpec(key, capacity, rate)


class TestBucketSpec(unittest.TestCase):
    def test_valid_spec_normalises_rate_to_fraction(self):
        s = BucketSpec("k", 5, 2)
        self.assertEqual(s.refill_rate, Fraction(2))
        self.assertIsInstance(s.refill_rate, Fraction)

    def test_fraction_rate_accepted(self):
        self.assertEqual(BucketSpec("k", 5, Fraction(1, 3)).refill_rate, Fraction(1, 3))

    def test_rejects_non_str_key(self):
        with self.assertRaises(TypeError):
            BucketSpec(None, 1, 1)

    def test_rejects_empty_key(self):
        with self.assertRaises(ValueError):
            BucketSpec("", 1, 1)

    def test_rejects_control_characters_in_key(self):
        with self.assertRaises(ValueError):
            BucketSpec("a\nb", 1, 1)

    def test_rejects_trailing_newline_in_key(self):
        with self.assertRaises(ValueError):
            BucketSpec("a\n", 1, 1)

    def test_rejects_bool_capacity(self):
        with self.assertRaises(TypeError):
            BucketSpec("k", True, 1)

    def test_rejects_float_capacity(self):
        with self.assertRaises(TypeError):
            BucketSpec("k", 1.0, 1)

    def test_rejects_zero_capacity(self):
        with self.assertRaises(ValueError):
            BucketSpec("k", 0, 1)

    def test_rejects_float_rate(self):
        with self.assertRaises(TypeError):
            BucketSpec("k", 1, 0.5)

    def test_rejects_bool_rate(self):
        with self.assertRaises(TypeError):
            BucketSpec("k", 1, True)

    def test_rejects_zero_and_negative_rate(self):
        for rate in (0, -1, Fraction(-1, 2)):
            with self.subTest(rate=rate):
                with self.assertRaises(ValueError):
                    BucketSpec("k", 1, rate)


class TestRefillTokens(unittest.TestCase):
    def test_adds_rate_times_elapsed(self):
        self.assertEqual(refill_tokens(2, 3, 1, 10), Fraction(5))

    def test_caps_at_capacity(self):
        self.assertEqual(refill_tokens(9, 100, 1, 10), Fraction(10))

    def test_fractional_refill_is_exact(self):
        self.assertEqual(refill_tokens(0, 1, Fraction(1, 3), 5), Fraction(1, 3))

    def test_zero_elapsed_is_identity(self):
        self.assertEqual(refill_tokens(4, 0, 7, 10), Fraction(4))

    def test_rejects_tokens_above_capacity(self):
        with self.assertRaises(ValueError):
            refill_tokens(11, 0, 1, 10)

    def test_rejects_negative_tokens(self):
        with self.assertRaises(ValueError):
            refill_tokens(-1, 0, 1, 10)

    def test_rejects_float_tokens(self):
        with self.assertRaises(TypeError):
            refill_tokens(1.0, 0, 1, 10)

    def test_rejects_negative_elapsed(self):
        with self.assertRaises(ValueError):
            refill_tokens(1, -1, 1, 10)

    def test_rejects_bool_elapsed(self):
        with self.assertRaises(TypeError):
            refill_tokens(1, True, 1, 10)

    def test_rejects_huge_values_without_overflow(self):
        self.assertEqual(refill_tokens(0, 10**30, 1, 10), Fraction(10))


class TestWaitTicksFor(unittest.TestCase):
    def test_zero_when_available(self):
        self.assertEqual(wait_ticks_for(5, 3, 1, 10), 0)

    def test_ceils_fractional_wait(self):
        # need 1 token at 1/3 per tick -> 3 ticks exactly
        self.assertEqual(wait_ticks_for(0, 1, Fraction(1, 3), 5), 3)
        # need 1 token at 2/3 per tick -> ceil(1.5) = 2
        self.assertEqual(wait_ticks_for(0, 1, Fraction(2, 3), 5), 2)

    def test_rejects_cost_above_capacity(self):
        with self.assertRaises(ValueError):
            wait_ticks_for(0, 11, 1, 10)

    def test_rejects_zero_cost(self):
        with self.assertRaises(ValueError):
            wait_ticks_for(0, 0, 1, 10)

    def test_rejects_non_int_cost(self):
        with self.assertRaises(TypeError):
            wait_ticks_for(0, 1.5, 1, 10)

    def test_rejects_invalid_capacity(self):
        with self.assertRaises(ValueError):
            wait_ticks_for(0, 1, 1, 0)


class TestConstruction(unittest.TestCase):
    def test_keys_sorted(self):
        b = MultiKeyTokenBucket([spec("z"), spec("a"), spec("m")])
        self.assertEqual(b.keys(), ["a", "m", "z"])

    def test_empty_specs_allowed(self):
        self.assertEqual(MultiKeyTokenBucket([]).keys(), [])
        self.assertEqual(MultiKeyTokenBucket(()).keys(), [])

    def test_rejects_non_sequence(self):
        for bad in (None, {"a": 1}, spec(), "ab", iter([spec()])):
            with self.subTest(bad=type(bad).__name__):
                with self.assertRaises(TypeError):
                    MultiKeyTokenBucket(bad)

    def test_rejects_non_spec_record(self):
        for bad in (("a", 1, 1), None, ["a", 10, 1]):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    MultiKeyTokenBucket([spec(), bad])

    def test_rejects_duplicate_keys(self):
        with self.assertRaises(ValueError):
            MultiKeyTokenBucket([spec("a"), spec("a", 5, 2)])


class TestTryAcquire(unittest.TestCase):
    def test_starts_full_and_spends(self):
        b = MultiKeyTokenBucket([spec("a", 3, 1)])
        r = b.try_acquire("a", 0)
        self.assertEqual(r, AcquireResult("a", True, Fraction(2), 0))

    def test_burst_ceiling_enforced(self):
        b = MultiKeyTokenBucket([spec("a", 2, 1)])
        self.assertTrue(b.try_acquire("a", 0).allowed)
        self.assertTrue(b.try_acquire("a", 0).allowed)
        denied = b.try_acquire("a", 0)
        self.assertFalse(denied.allowed)
        self.assertEqual(denied.wait_ticks, 1)

    def test_idle_time_cannot_exceed_capacity(self):
        b = MultiKeyTokenBucket([spec("a", 2, 1)])
        b.try_acquire("a", 0, 2)
        self.assertEqual(b.available("a", 1000), Fraction(2))

    def test_denied_request_spends_nothing(self):
        b = MultiKeyTokenBucket([spec("a", 5, 1)])
        b.try_acquire("a", 0, 5)
        denied = b.try_acquire("a", 0, 1)
        self.assertFalse(denied.allowed)
        self.assertEqual(b.available("a", 0), Fraction(0))

    def test_refill_over_time(self):
        b = MultiKeyTokenBucket([spec("a", 5, Fraction(1, 2))])
        b.try_acquire("a", 0, 5)
        self.assertFalse(b.try_acquire("a", 3, 2).allowed)
        self.assertTrue(b.try_acquire("a", 4, 2).allowed)

    def test_wait_ticks_matches_wait_time(self):
        b = MultiKeyTokenBucket([spec("a", 4, Fraction(1, 3))])
        b.try_acquire("a", 0, 4)
        self.assertEqual(b.wait_time("a", 0, 2), 6)
        self.assertEqual(b.try_acquire("a", 0, 2).wait_ticks, 6)

    def test_cost_above_capacity_rejected(self):
        b = MultiKeyTokenBucket([spec("a", 2, 1)])
        with self.assertRaises(ValueError):
            b.try_acquire("a", 0, 3)

    def test_default_cost_is_one(self):
        b = MultiKeyTokenBucket([spec("a", 1, 1)])
        self.assertTrue(b.try_acquire("a", 0).allowed)
        self.assertFalse(b.try_acquire("a", 0).allowed)

    def test_keys_are_independent(self):
        b = MultiKeyTokenBucket([spec("a", 1, 1), spec("b", 1, 1)])
        self.assertTrue(b.try_acquire("a", 0).allowed)
        self.assertTrue(b.try_acquire("b", 0).allowed)

    def test_unknown_key_raises_key_error(self):
        b = MultiKeyTokenBucket([spec("a")])
        with self.assertRaises(KeyError):
            b.try_acquire("nope", 0)

    def test_rejects_invalid_key_type(self):
        b = MultiKeyTokenBucket([spec("a")])
        for bad in (None, 1, ["a"], b"a"):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    b.try_acquire(bad, 0)

    def test_rejects_backwards_time(self):
        b = MultiKeyTokenBucket([spec("a")])
        b.try_acquire("a", 10)
        with self.assertRaises(ValueError):
            b.try_acquire("a", 5)

    def test_rejects_bad_time_types(self):
        b = MultiKeyTokenBucket([spec("a")])
        for bad in (1.0, True, None, "3"):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    b.try_acquire("a", bad)
        with self.assertRaises(ValueError):
            b.try_acquire("a", -1)

    def test_rejects_bool_and_float_cost(self):
        b = MultiKeyTokenBucket([spec("a", 5, 1)])
        for bad in (True, 1.0, "1", None):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    b.try_acquire("a", 0, bad)
        with self.assertRaises(ValueError):
            b.try_acquire("a", 0, 0)

    def test_huge_integers_do_not_overflow(self):
        b = MultiKeyTokenBucket([spec("a", 10**20, 10**20)])
        self.assertEqual(b.available("a", 10**30), Fraction(10**20))


class TestAvailableAndSnapshot(unittest.TestCase):
    def test_available_does_not_mutate(self):
        b = MultiKeyTokenBucket([spec("a", 5, 1)])
        b.try_acquire("a", 0, 5)
        self.assertEqual(b.available("a", 2), Fraction(2))
        self.assertEqual(b.available("a", 2), Fraction(2))
        self.assertEqual(b.available("a", 3), Fraction(3))

    def test_available_rejects_backwards_time_after_spend(self):
        b = MultiKeyTokenBucket([spec("a", 5, 1)])
        b.try_acquire("a", 10)
        with self.assertRaises(ValueError):
            b.available("a", 9)

    def test_snapshot_sorted_and_complete(self):
        b = MultiKeyTokenBucket([spec("b", 2, 1), spec("a", 3, 1)])
        b.try_acquire("b", 0, 2)
        snap = b.snapshot(1)
        self.assertEqual([s.key for s in snap], ["a", "b"])
        self.assertEqual(snap[0].tokens, Fraction(3))
        self.assertEqual(snap[1].tokens, Fraction(1))
        self.assertEqual(snap[1].capacity, 2)

    def test_snapshot_empty(self):
        self.assertEqual(MultiKeyTokenBucket([]).snapshot(0), ())

    def test_snapshot_rejects_bad_now(self):
        with self.assertRaises(TypeError):
            MultiKeyTokenBucket([spec()]).snapshot("0")


class TestTryAcquireMany(unittest.TestCase):
    def test_all_or_nothing_success(self):
        b = MultiKeyTokenBucket([spec("a", 3, 1), spec("b", 3, 1)])
        r = b.try_acquire_many([("b", 2), ("a", 1)], 0)
        self.assertTrue(r.allowed)
        self.assertEqual(r.wait_ticks, 0)
        self.assertEqual([x.key for x in r.results], ["a", "b"])
        self.assertEqual(b.available("a", 0), Fraction(2))
        self.assertEqual(b.available("b", 0), Fraction(1))

    def test_failure_changes_nothing(self):
        b = MultiKeyTokenBucket([spec("a", 3, 1), spec("b", 1, Fraction(1, 2))])
        b.try_acquire("b", 0)  # b now empty
        r = b.try_acquire_many([("a", 1), ("b", 1)], 0)
        self.assertFalse(r.allowed)
        self.assertEqual(r.wait_ticks, 2)
        self.assertEqual(b.available("a", 0), Fraction(3))

    def test_wait_is_longest_across_keys(self):
        b = MultiKeyTokenBucket([spec("a", 2, 1), spec("b", 10, Fraction(1, 4))])
        b.try_acquire("a", 0, 2)
        b.try_acquire("b", 0, 10)
        r = b.try_acquire_many([("a", 1), ("b", 1)], 0)
        self.assertFalse(r.allowed)
        self.assertEqual(r.wait_ticks, 4)

    def test_empty_request_list_is_trivially_allowed(self):
        r = MultiKeyTokenBucket([spec()]).try_acquire_many([], 0)
        self.assertTrue(r.allowed)
        self.assertEqual(r.results, ())
        self.assertEqual(r.wait_ticks, 0)

    def test_duplicate_key_rejected(self):
        b = MultiKeyTokenBucket([spec("a")])
        with self.assertRaises(ValueError):
            b.try_acquire_many([("a", 1), ("a", 1)], 0)

    def test_unknown_key_rejected(self):
        b = MultiKeyTokenBucket([spec("a")])
        with self.assertRaises(KeyError):
            b.try_acquire_many([("a", 1), ("zz", 1)], 0)

    def test_malformed_record_rejected(self):
        b = MultiKeyTokenBucket([spec("a")])
        for bad in ([("a",)], [("a", 1, 2)], ["a"], [None], [{"a": 1}]):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    b.try_acquire_many(bad, 0)

    def test_bad_record_fields_rejected(self):
        b = MultiKeyTokenBucket([spec("a", 5, 1)])
        with self.assertRaises(TypeError):
            b.try_acquire_many([(1, 1)], 0)
        with self.assertRaises(TypeError):
            b.try_acquire_many([("a", 1.0)], 0)
        with self.assertRaises(ValueError):
            b.try_acquire_many([("a", 0)], 0)
        with self.assertRaises(ValueError):
            b.try_acquire_many([("a", 6)], 0)

    def test_requests_must_be_list_or_tuple(self):
        b = MultiKeyTokenBucket([spec("a")])
        for bad in (None, {"a": 1}, "a", iter([("a", 1)]), 5):
            with self.subTest(bad=type(bad).__name__):
                with self.assertRaises(TypeError):
                    b.try_acquire_many(bad, 0)

    def test_bad_record_does_not_partially_spend(self):
        b = MultiKeyTokenBucket([spec("a", 5, 1)])
        with self.assertRaises(ValueError):
            b.try_acquire_many([("a", 2), ("a", 2)], 0)
        self.assertEqual(b.available("a", 0), Fraction(5))

    def test_results_deterministic_regardless_of_input_order(self):
        b1 = MultiKeyTokenBucket([spec("a", 5, 1), spec("b", 5, 1)])
        b2 = MultiKeyTokenBucket([spec("b", 5, 1), spec("a", 5, 1)])
        self.assertEqual(
            b1.try_acquire_many([("a", 1), ("b", 2)], 0),
            b2.try_acquire_many([("b", 2), ("a", 1)], 0),
        )

    def test_backwards_time_rejected(self):
        b = MultiKeyTokenBucket([spec("a", 5, 1)])
        b.try_acquire("a", 10)
        with self.assertRaises(ValueError):
            b.try_acquire_many([("a", 1)], 9)


if __name__ == "__main__":
    unittest.main()
