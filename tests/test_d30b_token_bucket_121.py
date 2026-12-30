import unittest

from repo_ready.d30b_token_bucket_121 import (
    MILLI_PER_TOKEN,
    AcquireResult,
    BucketConfig,
    BucketState,
    TokenBucketLimiter,
    refill,
)


class TestBucketConfig(unittest.TestCase):
    def test_valid_config(self) -> None:
        cfg = BucketConfig(capacity=5, refill_per_second=2)
        self.assertEqual(cfg.capacity, 5)
        self.assertEqual(cfg.refill_per_second, 2)

    def test_rejects_zero_capacity(self) -> None:
        with self.assertRaises(ValueError):
            BucketConfig(capacity=0, refill_per_second=1)

    def test_rejects_zero_refill(self) -> None:
        with self.assertRaises(ValueError):
            BucketConfig(capacity=1, refill_per_second=0)

    def test_rejects_negative_capacity(self) -> None:
        with self.assertRaises(ValueError):
            BucketConfig(capacity=-3, refill_per_second=1)

    def test_rejects_negative_refill(self) -> None:
        with self.assertRaises(ValueError):
            BucketConfig(capacity=1, refill_per_second=-1)

    def test_rejects_bool_capacity(self) -> None:
        with self.assertRaises(TypeError):
            BucketConfig(capacity=True, refill_per_second=1)

    def test_rejects_bool_refill(self) -> None:
        with self.assertRaises(TypeError):
            BucketConfig(capacity=1, refill_per_second=False)

    def test_rejects_float_capacity(self) -> None:
        with self.assertRaises(TypeError):
            BucketConfig(capacity=2.0, refill_per_second=1)

    def test_rejects_string_refill(self) -> None:
        with self.assertRaises(TypeError):
            BucketConfig(capacity=1, refill_per_second="1")

    def test_rejects_none_capacity(self) -> None:
        with self.assertRaises(TypeError):
            BucketConfig(capacity=None, refill_per_second=1)


class TestBucketState(unittest.TestCase):
    def test_tokens_floor_fractional_part(self) -> None:
        self.assertEqual(BucketState(milli_tokens=2999, last_ms=0).tokens, 2)

    def test_rejects_negative_milli_tokens(self) -> None:
        with self.assertRaises(ValueError):
            BucketState(milli_tokens=-1, last_ms=0)

    def test_rejects_negative_last_ms(self) -> None:
        with self.assertRaises(ValueError):
            BucketState(milli_tokens=0, last_ms=-1)

    def test_rejects_float_last_ms(self) -> None:
        with self.assertRaises(TypeError):
            BucketState(milli_tokens=0, last_ms=1.5)


class TestRefill(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = BucketConfig(capacity=3, refill_per_second=2)

    def test_adds_elapsed_times_rate(self) -> None:
        state = BucketState(milli_tokens=0, last_ms=1000)
        out = refill(state, 1500, self.cfg)
        # 500 ms * 2 tokens/s = 1000 milli-tokens = 1 token
        self.assertEqual(out.milli_tokens, 1000)
        self.assertEqual(out.last_ms, 1500)

    def test_fractional_refill_is_kept_exactly(self) -> None:
        state = BucketState(milli_tokens=0, last_ms=0)
        out = refill(state, 1, self.cfg)
        self.assertEqual(out.milli_tokens, 2)

    def test_clamps_at_capacity(self) -> None:
        state = BucketState(milli_tokens=0, last_ms=0)
        out = refill(state, 10**9, self.cfg)
        self.assertEqual(out.milli_tokens, 3 * MILLI_PER_TOKEN)

    def test_same_time_is_noop(self) -> None:
        state = BucketState(milli_tokens=500, last_ms=7)
        self.assertEqual(refill(state, 7, self.cfg), state)

    def test_rejects_backwards_time(self) -> None:
        state = BucketState(milli_tokens=0, last_ms=10)
        with self.assertRaises(ValueError):
            refill(state, 9, self.cfg)

    def test_rejects_wrong_state_type(self) -> None:
        with self.assertRaises(TypeError):
            refill({"milli_tokens": 0}, 1, self.cfg)  # type: ignore[arg-type]

    def test_rejects_wrong_config_type(self) -> None:
        state = BucketState(milli_tokens=0, last_ms=0)
        with self.assertRaises(TypeError):
            refill(state, 1, ("3", "2"))  # type: ignore[arg-type]

    def test_rejects_bool_now(self) -> None:
        state = BucketState(milli_tokens=0, last_ms=0)
        with self.assertRaises(TypeError):
            refill(state, True, self.cfg)  # type: ignore[arg-type]

    def test_rejects_float_now(self) -> None:
        state = BucketState(milli_tokens=0, last_ms=0)
        with self.assertRaises(TypeError):
            refill(state, 1.0, self.cfg)  # type: ignore[arg-type]


class TestLimiterAcquire(unittest.TestCase):
    def test_new_key_starts_full(self) -> None:
        lim = TokenBucketLimiter(BucketConfig(capacity=3, refill_per_second=1))
        res = lim.try_acquire("a", now_ms=0)
        self.assertEqual(
            res,
            AcquireResult(key="a", allowed=True, cost=1, remaining=2, retry_after_ms=0),
        )

    def test_burst_up_to_capacity_then_denied(self) -> None:
        lim = TokenBucketLimiter(BucketConfig(capacity=2, refill_per_second=1))
        self.assertTrue(lim.try_acquire("a", 0).allowed)
        self.assertTrue(lim.try_acquire("a", 0).allowed)
        denied = lim.try_acquire("a", 0)
        self.assertFalse(denied.allowed)
        self.assertEqual(denied.remaining, 0)
        self.assertEqual(denied.retry_after_ms, 1000)

    def test_denied_attempt_consumes_nothing(self) -> None:
        lim = TokenBucketLimiter(BucketConfig(capacity=1, refill_per_second=1))
        lim.try_acquire("a", 0)
        lim.try_acquire("a", 0)
        lim.try_acquire("a", 500)
        # 500 ms refilled half a token; 500 ms more completes it
        res = lim.try_acquire("a", 1000)
        self.assertTrue(res.allowed)

    def test_refill_restores_tokens_over_time(self) -> None:
        lim = TokenBucketLimiter(BucketConfig(capacity=2, refill_per_second=2))
        lim.try_acquire("a", 0, cost=2)
        self.assertFalse(lim.try_acquire("a", 0).allowed)
        self.assertTrue(lim.try_acquire("a", 500).allowed)
        self.assertFalse(lim.try_acquire("a", 500).allowed)

    def test_cost_consumes_multiple_tokens(self) -> None:
        lim = TokenBucketLimiter(BucketConfig(capacity=5, refill_per_second=1))
        res = lim.try_acquire("a", 0, cost=3)
        self.assertTrue(res.allowed)
        self.assertEqual(res.remaining, 2)
        self.assertEqual(res.cost, 3)

    def test_cost_equal_to_capacity_allowed(self) -> None:
        lim = TokenBucketLimiter(BucketConfig(capacity=4, refill_per_second=1))
        self.assertTrue(lim.try_acquire("a", 0, cost=4).allowed)

    def test_cost_above_capacity_rejected(self) -> None:
        lim = TokenBucketLimiter(BucketConfig(capacity=4, refill_per_second=1))
        with self.assertRaises(ValueError):
            lim.try_acquire("a", 0, cost=5)

    def test_zero_cost_rejected(self) -> None:
        lim = TokenBucketLimiter(BucketConfig(capacity=4, refill_per_second=1))
        with self.assertRaises(ValueError):
            lim.try_acquire("a", 0, cost=0)

    def test_bool_cost_rejected(self) -> None:
        lim = TokenBucketLimiter(BucketConfig(capacity=4, refill_per_second=1))
        with self.assertRaises(TypeError):
            lim.try_acquire("a", 0, cost=True)  # type: ignore[arg-type]

    def test_float_cost_rejected(self) -> None:
        lim = TokenBucketLimiter(BucketConfig(capacity=4, refill_per_second=1))
        with self.assertRaises(TypeError):
            lim.try_acquire("a", 0, cost=1.0)  # type: ignore[arg-type]

    def test_huge_cost_rejected_without_overflow(self) -> None:
        lim = TokenBucketLimiter(BucketConfig(capacity=4, refill_per_second=1))
        with self.assertRaises(ValueError):
            lim.try_acquire("a", 0, cost=10**400)

    def test_retry_after_rounds_up(self) -> None:
        lim = TokenBucketLimiter(BucketConfig(capacity=1, refill_per_second=3))
        lim.try_acquire("a", 0)
        # need 1000 milli, 3 per ms -> 333.33.. ms -> 334
        self.assertEqual(lim.try_acquire("a", 0).retry_after_ms, 334)


class TestMultiKey(unittest.TestCase):
    def test_keys_are_independent(self) -> None:
        lim = TokenBucketLimiter(BucketConfig(capacity=1, refill_per_second=1))
        self.assertTrue(lim.try_acquire("a", 0).allowed)
        self.assertFalse(lim.try_acquire("a", 0).allowed)
        self.assertTrue(lim.try_acquire("b", 0).allowed)

    def test_keys_listed_sorted(self) -> None:
        lim = TokenBucketLimiter(BucketConfig(capacity=1, refill_per_second=1))
        for key in ("zeta", "alpha", "mid"):
            lim.try_acquire(key, 0)
        self.assertEqual(lim.keys(), ("alpha", "mid", "zeta"))

    def test_empty_limiter_has_no_keys(self) -> None:
        lim = TokenBucketLimiter(BucketConfig(capacity=1, refill_per_second=1))
        self.assertEqual(lim.keys(), ())
        self.assertIsNone(lim.state("a"))

    def test_state_returns_stored_state(self) -> None:
        lim = TokenBucketLimiter(BucketConfig(capacity=2, refill_per_second=1))
        lim.try_acquire("a", 5)
        self.assertEqual(lim.state("a"), BucketState(milli_tokens=1000, last_ms=5))

    def test_clock_backwards_for_key_rejected(self) -> None:
        lim = TokenBucketLimiter(BucketConfig(capacity=2, refill_per_second=1))
        lim.try_acquire("a", 100)
        with self.assertRaises(ValueError):
            lim.try_acquire("a", 99)

    def test_other_key_clock_unaffected(self) -> None:
        lim = TokenBucketLimiter(BucketConfig(capacity=2, refill_per_second=1))
        lim.try_acquire("a", 100)
        self.assertTrue(lim.try_acquire("b", 0).allowed)


class TestWaitTime(unittest.TestCase):
    def test_zero_when_available(self) -> None:
        lim = TokenBucketLimiter(BucketConfig(capacity=2, refill_per_second=1))
        self.assertEqual(lim.wait_time_ms("a", 0), 0)

    def test_estimates_until_available(self) -> None:
        lim = TokenBucketLimiter(BucketConfig(capacity=1, refill_per_second=4))
        lim.try_acquire("a", 0)
        self.assertEqual(lim.wait_time_ms("a", 0), 250)
        self.assertEqual(lim.wait_time_ms("a", 100), 150)

    def test_wait_matches_acquire_retry(self) -> None:
        lim = TokenBucketLimiter(BucketConfig(capacity=3, refill_per_second=7))
        lim.try_acquire("a", 0, cost=3)
        wait = lim.wait_time_ms("a", 0, cost=2)
        self.assertEqual(lim.try_acquire("a", 0, cost=2).retry_after_ms, wait)

    def test_wait_time_does_not_mutate(self) -> None:
        lim = TokenBucketLimiter(BucketConfig(capacity=1, refill_per_second=1))
        lim.try_acquire("a", 0)
        before = lim.state("a")
        lim.wait_time_ms("a", 500)
        self.assertEqual(lim.state("a"), before)

    def test_wait_for_unseen_key_is_zero(self) -> None:
        lim = TokenBucketLimiter(BucketConfig(capacity=1, refill_per_second=1))
        self.assertEqual(lim.wait_time_ms("new", 0), 0)
        self.assertIsNone(lim.state("new"))

    def test_wait_cost_above_capacity_rejected(self) -> None:
        lim = TokenBucketLimiter(BucketConfig(capacity=1, refill_per_second=1))
        with self.assertRaises(ValueError):
            lim.wait_time_ms("a", 0, cost=2)


class TestBatch(unittest.TestCase):
    def test_processes_in_order(self) -> None:
        lim = TokenBucketLimiter(BucketConfig(capacity=2, refill_per_second=1))
        out = lim.try_acquire_batch([("a", 1), ("b", 2), ("a", 1), ("a", 1)], 0)
        self.assertEqual([r.allowed for r in out], [True, True, True, False])
        self.assertEqual([r.key for r in out], ["a", "b", "a", "a"])

    def test_accepts_lists_as_records(self) -> None:
        lim = TokenBucketLimiter(BucketConfig(capacity=2, refill_per_second=1))
        out = lim.try_acquire_batch([["a", 2]], 0)
        self.assertTrue(out[0].allowed)

    def test_empty_batch_returns_empty_tuple(self) -> None:
        lim = TokenBucketLimiter(BucketConfig(capacity=2, refill_per_second=1))
        self.assertEqual(lim.try_acquire_batch([], 0), ())
        self.assertEqual(lim.keys(), ())

    def test_malformed_record_leaves_state_untouched(self) -> None:
        lim = TokenBucketLimiter(BucketConfig(capacity=2, refill_per_second=1))
        with self.assertRaises(ValueError):
            lim.try_acquire_batch([("a", 1), ("b", 1, 9)], 0)
        self.assertEqual(lim.keys(), ())

    def test_record_not_a_sequence_rejected(self) -> None:
        lim = TokenBucketLimiter(BucketConfig(capacity=2, refill_per_second=1))
        with self.assertRaises(TypeError):
            lim.try_acquire_batch([{"a": 1}], 0)
        with self.assertRaises(TypeError):
            lim.try_acquire_batch(["ab"], 0)
        with self.assertRaises(TypeError):
            lim.try_acquire_batch([None], 0)

    def test_record_wrong_length_rejected(self) -> None:
        lim = TokenBucketLimiter(BucketConfig(capacity=2, refill_per_second=1))
        with self.assertRaises(ValueError):
            lim.try_acquire_batch([("a",)], 0)

    def test_record_key_type_rejected(self) -> None:
        lim = TokenBucketLimiter(BucketConfig(capacity=2, refill_per_second=1))
        with self.assertRaises(TypeError):
            lim.try_acquire_batch([(["a"], 1)], 0)

    def test_record_cost_type_rejected(self) -> None:
        lim = TokenBucketLimiter(BucketConfig(capacity=2, refill_per_second=1))
        with self.assertRaises(TypeError):
            lim.try_acquire_batch([("a", "1")], 0)
        with self.assertRaises(TypeError):
            lim.try_acquire_batch([("a", False)], 0)

    def test_record_cost_out_of_range_rejected(self) -> None:
        lim = TokenBucketLimiter(BucketConfig(capacity=2, refill_per_second=1))
        with self.assertRaises(ValueError):
            lim.try_acquire_batch([("a", 0)], 0)
        with self.assertRaises(ValueError):
            lim.try_acquire_batch([("a", 3)], 0)

    def test_requests_must_be_iterable(self) -> None:
        lim = TokenBucketLimiter(BucketConfig(capacity=2, refill_per_second=1))
        with self.assertRaises(TypeError):
            lim.try_acquire_batch(None, 0)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            lim.try_acquire_batch("ab", 0)  # type: ignore[arg-type]


class TestKeyValidation(unittest.TestCase):
    def setUp(self) -> None:
        self.lim = TokenBucketLimiter(BucketConfig(capacity=2, refill_per_second=1))

    def test_empty_key_rejected(self) -> None:
        with self.assertRaises(ValueError):
            self.lim.try_acquire("", 0)

    def test_non_string_key_rejected(self) -> None:
        for key in (None, 1, b"a", ("a",)):
            with self.subTest(key=key):
                with self.assertRaises(TypeError):
                    self.lim.try_acquire(key, 0)  # type: ignore[arg-type]

    def test_key_validated_in_wait_and_state(self) -> None:
        with self.assertRaises(TypeError):
            self.lim.wait_time_ms(["a"], 0)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            self.lim.state("")


class TestTimeValidation(unittest.TestCase):
    def setUp(self) -> None:
        self.lim = TokenBucketLimiter(BucketConfig(capacity=2, refill_per_second=1))

    def test_negative_now_rejected(self) -> None:
        with self.assertRaises(ValueError):
            self.lim.try_acquire("a", -1)

    def test_bool_now_rejected(self) -> None:
        with self.assertRaises(TypeError):
            self.lim.try_acquire("a", False)  # type: ignore[arg-type]

    def test_float_now_rejected(self) -> None:
        with self.assertRaises(TypeError):
            self.lim.try_acquire("a", 1.0)  # type: ignore[arg-type]

    def test_none_now_rejected(self) -> None:
        with self.assertRaises(TypeError):
            self.lim.wait_time_ms("a", None)  # type: ignore[arg-type]


class TestLimiterConstruction(unittest.TestCase):
    def test_rejects_non_config(self) -> None:
        with self.assertRaises(TypeError):
            TokenBucketLimiter({"capacity": 1, "refill_per_second": 1})  # type: ignore[arg-type]

    def test_config_property(self) -> None:
        cfg = BucketConfig(capacity=2, refill_per_second=1)
        self.assertIs(TokenBucketLimiter(cfg).config, cfg)


if __name__ == "__main__":
    unittest.main()
