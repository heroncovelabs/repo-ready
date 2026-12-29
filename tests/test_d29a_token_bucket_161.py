import unittest
from fractions import Fraction

from repo_ready.d29a_token_bucket_161 import (
    AcquireResult,
    BucketConfig,
    BucketState,
    TokenBucketLimiter,
    refill,
    wait_time_ms,
)


def _cfg(rate=1, capacity=3):
    return BucketConfig(rate_per_second=rate, capacity=capacity)


class TestBucketConfig(unittest.TestCase):
    def test_valid_config_normalises_rate_to_fraction(self) -> None:
        cfg = BucketConfig(rate_per_second=2, capacity=5)
        self.assertEqual(cfg.rate_per_second, Fraction(2))
        self.assertEqual(cfg.capacity, 5)

    def test_float_rate_is_accepted_exactly(self) -> None:
        cfg = BucketConfig(rate_per_second=0.5, capacity=1)
        self.assertEqual(cfg.rate_per_second, Fraction(1, 2))

    def test_equal_configs_compare_equal(self) -> None:
        self.assertEqual(BucketConfig(2, 3), BucketConfig(2.0, 3))

    def test_rejects_non_numeric_rate(self) -> None:
        with self.assertRaises(TypeError):
            BucketConfig(rate_per_second="1", capacity=1)

    def test_rejects_none_rate(self) -> None:
        with self.assertRaises(TypeError):
            BucketConfig(rate_per_second=None, capacity=1)

    def test_rejects_bool_rate(self) -> None:
        with self.assertRaises(TypeError):
            BucketConfig(rate_per_second=True, capacity=1)

    def test_rejects_nan_rate(self) -> None:
        with self.assertRaises(ValueError):
            BucketConfig(rate_per_second=float("nan"), capacity=1)

    def test_rejects_infinite_rate(self) -> None:
        with self.assertRaises(ValueError):
            BucketConfig(rate_per_second=float("inf"), capacity=1)

    def test_rejects_negative_infinite_rate(self) -> None:
        with self.assertRaises(ValueError):
            BucketConfig(rate_per_second=float("-inf"), capacity=1)

    def test_rejects_zero_rate(self) -> None:
        with self.assertRaises(ValueError):
            BucketConfig(rate_per_second=0, capacity=1)

    def test_rejects_negative_rate(self) -> None:
        with self.assertRaises(ValueError):
            BucketConfig(rate_per_second=-1, capacity=1)

    def test_huge_int_rate_does_not_overflow(self) -> None:
        cfg = BucketConfig(rate_per_second=10 ** 400, capacity=1)
        self.assertEqual(cfg.rate_per_second, Fraction(10 ** 400))

    def test_rejects_non_int_capacity(self) -> None:
        with self.assertRaises(TypeError):
            BucketConfig(rate_per_second=1, capacity=2.0)

    def test_rejects_bool_capacity(self) -> None:
        with self.assertRaises(TypeError):
            BucketConfig(rate_per_second=1, capacity=True)

    def test_rejects_zero_capacity(self) -> None:
        with self.assertRaises(ValueError):
            BucketConfig(rate_per_second=1, capacity=0)

    def test_rejects_negative_capacity(self) -> None:
        with self.assertRaises(ValueError):
            BucketConfig(rate_per_second=1, capacity=-1)


class TestBucketState(unittest.TestCase):
    def test_valid_state(self) -> None:
        st = BucketState(tokens=Fraction(1, 2), updated_at_ms=0)
        self.assertEqual(st.updated_at_ms, 0)

    def test_rejects_float_tokens(self) -> None:
        with self.assertRaises(TypeError):
            BucketState(tokens=1.0, updated_at_ms=0)

    def test_rejects_negative_tokens(self) -> None:
        with self.assertRaises(ValueError):
            BucketState(tokens=Fraction(-1), updated_at_ms=0)

    def test_rejects_negative_time(self) -> None:
        with self.assertRaises(ValueError):
            BucketState(tokens=Fraction(0), updated_at_ms=-1)

    def test_rejects_float_time(self) -> None:
        with self.assertRaises(TypeError):
            BucketState(tokens=Fraction(0), updated_at_ms=1.5)


class TestRefill(unittest.TestCase):
    def test_refills_linearly(self) -> None:
        st = BucketState(tokens=Fraction(0), updated_at_ms=0)
        out = refill(st, _cfg(rate=2, capacity=10), 1500)
        self.assertEqual(out.tokens, Fraction(3))
        self.assertEqual(out.updated_at_ms, 1500)

    def test_fractional_refill_is_exact(self) -> None:
        st = BucketState(tokens=Fraction(0), updated_at_ms=0)
        out = refill(st, _cfg(rate=1, capacity=10), 1)
        self.assertEqual(out.tokens, Fraction(1, 1000))

    def test_caps_at_capacity(self) -> None:
        st = BucketState(tokens=Fraction(0), updated_at_ms=0)
        out = refill(st, _cfg(rate=100, capacity=4), 10_000)
        self.assertEqual(out.tokens, Fraction(4))

    def test_same_time_is_noop(self) -> None:
        st = BucketState(tokens=Fraction(2), updated_at_ms=50)
        self.assertEqual(refill(st, _cfg(), 50).tokens, Fraction(2))

    def test_rejects_time_going_backwards(self) -> None:
        st = BucketState(tokens=Fraction(0), updated_at_ms=50)
        with self.assertRaises(ValueError):
            refill(st, _cfg(), 49)

    def test_rejects_float_now(self) -> None:
        st = BucketState(tokens=Fraction(0), updated_at_ms=0)
        with self.assertRaises(TypeError):
            refill(st, _cfg(), 1.0)

    def test_rejects_bool_now(self) -> None:
        st = BucketState(tokens=Fraction(0), updated_at_ms=0)
        with self.assertRaises(TypeError):
            refill(st, _cfg(), True)

    def test_rejects_wrong_state_type(self) -> None:
        with self.assertRaises(TypeError):
            refill(("x",), _cfg(), 0)

    def test_rejects_wrong_config_type(self) -> None:
        st = BucketState(tokens=Fraction(0), updated_at_ms=0)
        with self.assertRaises(TypeError):
            refill(st, {"rate": 1}, 0)


class TestWaitTimeMs(unittest.TestCase):
    def test_zero_when_enough_tokens(self) -> None:
        self.assertEqual(wait_time_ms(Fraction(2), _cfg(), 2), 0)

    def test_whole_wait(self) -> None:
        self.assertEqual(wait_time_ms(Fraction(0), _cfg(rate=2), 1), 500)

    def test_rounds_up_partial_milliseconds(self) -> None:
        # 1 token missing at 3/s needs 333.33... ms -> 334.
        self.assertEqual(wait_time_ms(Fraction(0), _cfg(rate=3), 1), 334)

    def test_partial_tokens_reduce_wait(self) -> None:
        self.assertEqual(wait_time_ms(Fraction(1, 2), _cfg(rate=1), 1), 500)

    def test_rejects_cost_above_capacity(self) -> None:
        with self.assertRaises(ValueError):
            wait_time_ms(Fraction(0), _cfg(capacity=2), 3)

    def test_rejects_zero_cost(self) -> None:
        with self.assertRaises(ValueError):
            wait_time_ms(Fraction(0), _cfg(), 0)

    def test_rejects_float_cost(self) -> None:
        with self.assertRaises(TypeError):
            wait_time_ms(Fraction(0), _cfg(), 1.0)

    def test_rejects_float_tokens(self) -> None:
        with self.assertRaises(TypeError):
            wait_time_ms(0.0, _cfg(), 1)

    def test_rejects_negative_tokens(self) -> None:
        with self.assertRaises(ValueError):
            wait_time_ms(Fraction(-1), _cfg(), 1)


class TestTokenBucketLimiter(unittest.TestCase):
    def test_new_bucket_starts_full(self) -> None:
        lim = TokenBucketLimiter(_cfg(capacity=3))
        self.assertEqual(lim.available("a", 0), 3)

    def test_burst_then_deny(self) -> None:
        lim = TokenBucketLimiter(_cfg(rate=1, capacity=2))
        self.assertTrue(lim.try_acquire("a", 0).allowed)
        self.assertTrue(lim.try_acquire("a", 0).allowed)
        denied = lim.try_acquire("a", 0)
        self.assertFalse(denied.allowed)
        self.assertEqual(denied.retry_after_ms, 1000)
        self.assertEqual(denied.remaining, 0)

    def test_result_fields(self) -> None:
        lim = TokenBucketLimiter(_cfg(rate=1, capacity=3))
        res = lim.try_acquire("a", 0, cost=2)
        self.assertEqual(res, AcquireResult(key="a", allowed=True, cost=2,
                                            remaining=1, retry_after_ms=0))

    def test_denied_attempt_does_not_consume(self) -> None:
        lim = TokenBucketLimiter(_cfg(rate=1, capacity=1))
        self.assertTrue(lim.try_acquire("a", 0).allowed)
        self.assertFalse(lim.try_acquire("a", 0).allowed)
        self.assertFalse(lim.try_acquire("a", 500).allowed)
        self.assertTrue(lim.try_acquire("a", 1000).allowed)

    def test_refill_restores_access(self) -> None:
        lim = TokenBucketLimiter(_cfg(rate=2, capacity=1))
        lim.try_acquire("a", 0)
        self.assertFalse(lim.try_acquire("a", 100).allowed)
        self.assertTrue(lim.try_acquire("a", 500).allowed)

    def test_keys_are_independent(self) -> None:
        lim = TokenBucketLimiter(_cfg(rate=1, capacity=1))
        self.assertTrue(lim.try_acquire("a", 0).allowed)
        self.assertFalse(lim.try_acquire("a", 0).allowed)
        self.assertTrue(lim.try_acquire("b", 0).allowed)

    def test_per_key_override(self) -> None:
        lim = TokenBucketLimiter(
            _cfg(rate=1, capacity=1),
            overrides={"vip": _cfg(rate=1, capacity=5)},
        )
        self.assertEqual(lim.config_for("vip").capacity, 5)
        self.assertEqual(lim.config_for("other").capacity, 1)
        self.assertEqual(lim.available("vip", 0), 5)
        self.assertEqual(lim.available("other", 0), 1)

    def test_none_overrides_means_no_overrides(self) -> None:
        lim = TokenBucketLimiter(_cfg(), overrides=None)
        self.assertEqual(lim.config_for("x"), _cfg())

    def test_empty_overrides_mapping_is_accepted(self) -> None:
        lim = TokenBucketLimiter(_cfg(), overrides={})
        self.assertEqual(lim.available("x", 0), 3)

    def test_rejects_non_mapping_overrides(self) -> None:
        with self.assertRaises(TypeError):
            TokenBucketLimiter(_cfg(), overrides=[("a", _cfg())])

    def test_rejects_non_config_default(self) -> None:
        with self.assertRaises(TypeError):
            TokenBucketLimiter({"rate": 1})

    def test_rejects_non_config_override_value(self) -> None:
        with self.assertRaises(TypeError):
            TokenBucketLimiter(_cfg(), overrides={"a": (1, 2)})

    def test_rejects_non_str_override_key(self) -> None:
        with self.assertRaises(TypeError):
            TokenBucketLimiter(_cfg(), overrides={1: _cfg()})

    def test_rejects_mixed_type_override_keys_cleanly(self) -> None:
        with self.assertRaises(TypeError):
            TokenBucketLimiter(_cfg(), overrides={"a": _cfg(), 1: _cfg()})

    def test_rejects_empty_override_key(self) -> None:
        with self.assertRaises(ValueError):
            TokenBucketLimiter(_cfg(), overrides={"": _cfg()})

    def test_rejects_non_str_key(self) -> None:
        lim = TokenBucketLimiter(_cfg())
        with self.assertRaises(TypeError):
            lim.try_acquire(["a"], 0)

    def test_rejects_list_key_without_hashing_error(self) -> None:
        lim = TokenBucketLimiter(_cfg())
        with self.assertRaises(TypeError):
            lim.available(["a", ["b"]], 0)

    def test_rejects_empty_key(self) -> None:
        lim = TokenBucketLimiter(_cfg())
        with self.assertRaises(ValueError):
            lim.try_acquire("", 0)

    def test_rejects_none_key(self) -> None:
        lim = TokenBucketLimiter(_cfg())
        with self.assertRaises(TypeError):
            lim.available(None, 0)

    def test_rejects_float_cost(self) -> None:
        lim = TokenBucketLimiter(_cfg())
        with self.assertRaises(TypeError):
            lim.try_acquire("a", 0, cost=1.0)

    def test_rejects_zero_cost(self) -> None:
        lim = TokenBucketLimiter(_cfg())
        with self.assertRaises(ValueError):
            lim.try_acquire("a", 0, cost=0)

    def test_rejects_cost_above_capacity(self) -> None:
        lim = TokenBucketLimiter(_cfg(capacity=2))
        with self.assertRaises(ValueError):
            lim.try_acquire("a", 0, cost=3)

    def test_rejects_negative_time(self) -> None:
        lim = TokenBucketLimiter(_cfg())
        with self.assertRaises(ValueError):
            lim.try_acquire("a", -1)

    def test_rejects_float_time(self) -> None:
        lim = TokenBucketLimiter(_cfg())
        with self.assertRaises(TypeError):
            lim.try_acquire("a", 1.0)

    def test_rejects_time_going_backwards_for_key(self) -> None:
        lim = TokenBucketLimiter(_cfg())
        lim.try_acquire("a", 100)
        with self.assertRaises(ValueError):
            lim.try_acquire("a", 99)

    def test_rejects_float_time_on_first_use(self) -> None:
        lim = TokenBucketLimiter(_cfg())
        with self.assertRaises(TypeError):
            lim.available("new", 2.5)

    def test_wait_time_ms_does_not_change_state(self) -> None:
        lim = TokenBucketLimiter(_cfg(rate=1, capacity=1))
        lim.try_acquire("a", 0)
        self.assertEqual(lim.wait_time_ms("a", 0), 1000)
        self.assertEqual(lim.wait_time_ms("a", 400), 600)
        self.assertTrue(lim.try_acquire("a", 1000).allowed)

    def test_wait_time_ms_zero_when_available(self) -> None:
        lim = TokenBucketLimiter(_cfg())
        self.assertEqual(lim.wait_time_ms("a", 0), 0)

    def test_wait_time_ms_rejects_cost_above_capacity(self) -> None:
        lim = TokenBucketLimiter(_cfg(capacity=2))
        with self.assertRaises(ValueError):
            lim.wait_time_ms("a", 0, cost=3)

    def test_available_does_not_change_state(self) -> None:
        lim = TokenBucketLimiter(_cfg(rate=1, capacity=2))
        lim.try_acquire("a", 0)
        self.assertEqual(lim.available("a", 1000), 2)
        self.assertEqual(lim.available("a", 1000), 2)
        self.assertEqual(lim.snapshot()[0][1].updated_at_ms, 0)

    def test_keys_are_sorted_and_only_tracked(self) -> None:
        lim = TokenBucketLimiter(_cfg())
        lim.available("zeta", 0)
        lim.try_acquire("beta", 0)
        lim.try_acquire("alpha", 0)
        self.assertEqual(lim.keys(), ("alpha", "beta"))

    def test_snapshot_is_sorted_by_key(self) -> None:
        lim = TokenBucketLimiter(_cfg(capacity=4))
        lim.try_acquire("b", 0, cost=2)
        lim.try_acquire("a", 0, cost=1)
        snap = lim.snapshot()
        self.assertEqual([k for k, _ in snap], ["a", "b"])
        self.assertEqual(snap[0][1].tokens, Fraction(3))
        self.assertEqual(snap[1][1].tokens, Fraction(2))

    def test_empty_limiter_has_no_keys(self) -> None:
        lim = TokenBucketLimiter(_cfg())
        self.assertEqual(lim.keys(), ())
        self.assertEqual(lim.snapshot(), ())

    def test_huge_int_rate_does_not_overflow(self) -> None:
        lim = TokenBucketLimiter(BucketConfig(rate_per_second=10 ** 400, capacity=2))
        lim.try_acquire("a", 0, cost=2)
        self.assertEqual(lim.wait_time_ms("a", 0), 1)

    def test_identical_sequences_are_deterministic(self) -> None:
        def run() -> list:
            lim = TokenBucketLimiter(_cfg(rate=3, capacity=2))
            out = []
            for t in (0, 100, 200, 333, 334, 1000):
                out.append(lim.try_acquire("k", t))
            return out

        self.assertEqual(run(), run())


if __name__ == "__main__":
    unittest.main()
