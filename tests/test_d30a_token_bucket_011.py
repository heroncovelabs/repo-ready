from dataclasses import FrozenInstanceError
from fractions import Fraction
import unittest

from repo_ready.d30a_token_bucket_011 import (
    BucketDecision,
    TokenBucket,
    TokenBucketLimiter,
    token_bucket,
)


class TestTokenBucket(unittest.TestCase):
    def test_begins_full_and_burst_ceiling(self):
        limiter = TokenBucketLimiter(rate=2, burst=3)
        results = [limiter.consume("client", 0) for _ in range(4)]
        self.assertEqual([r.allowed for r in results], [True, True, True, False])
        self.assertEqual(results[-1].tokens_remaining, 0)
        self.assertEqual(results[-1].retry_after, Fraction(1, 2))

    def test_refill_and_partial_token_accounting(self):
        limiter = TokenBucketLimiter(Fraction(3, 2), 2)
        limiter.consume("a", 10, 2)
        result = limiter.consume("a", Fraction(11), 1)
        self.assertTrue(result.allowed)
        self.assertEqual(result.tokens_remaining, Fraction(1, 2))

    def test_exact_retry_edge_with_decimal_float_rates_and_times(self):
        for rate in (0.1, 0.3, 1 / 3):
            with self.subTest(rate=rate):
                limiter = TokenBucketLimiter(rate, 1)
                self.assertTrue(limiter.consume("x", 0).allowed)
                denied = limiter.consume("x", 0)
                self.assertFalse(denied.allowed)
                self.assertGreater(denied.retry_after, 0)
                if rate == 0.1:
                    edge_time = 10.0
                elif rate == 0.3:
                    edge_time = 10 / 3
                else:
                    edge_time = denied.retry_after
                edge = limiter.consume("x", edge_time)
                self.assertTrue(edge.allowed)
                self.assertEqual(edge.retry_after, 0)

    def test_refill_is_capped_and_idle_time_does_not_overflow(self):
        limiter = TokenBucketLimiter(Fraction(1, 3), 2)
        limiter.consume("k", 0, 2)
        result = limiter.consume("k", 100, 2)
        self.assertTrue(result.allowed)
        self.assertEqual(result.tokens_remaining, 0)

    def test_keys_are_independent_and_ordered(self):
        limiter = TokenBucketLimiter(1, 1)
        self.assertTrue(limiter.consume("z", 0).allowed)
        self.assertTrue(limiter.consume("a", 0).allowed)
        self.assertFalse(limiter.consume("z", 0).allowed)
        self.assertEqual(list(limiter.snapshot()), ["a", "z"])
        self.assertEqual(limiter.snapshot(), {"a": Fraction(0), "z": Fraction(0)})

    def test_refused_request_does_not_consume_or_report_zero_wait(self):
        limiter = TokenBucketLimiter(Fraction(1, 3), 2)
        limiter.consume("k", 0, 2)
        refused = limiter.consume("k", 0, 2)
        self.assertFalse(refused.allowed)
        self.assertEqual(refused.retry_after, 6)
        self.assertGreater(refused.retry_after, 0)
        self.assertEqual(limiter.consume("k", 3, 1).tokens_remaining, 0)
        self.assertFalse(limiter.consume("k", 3, 2).allowed)

    def test_exact_fraction_float_conversion(self):
        limiter = TokenBucketLimiter(0.3, 2)
        self.assertEqual(limiter.rate, Fraction(3, 10))
        limiter.consume("k", 0, 2)
        self.assertTrue(limiter.consume("k", 10 / 3).allowed)

    def test_decision_is_typed_immutable_and_has_aliases(self):
        decision = token_bucket(1, 2).consume("k", 0)
        self.assertIsInstance(decision, BucketDecision)
        self.assertTrue(decision.allowed)
        self.assertTrue(decision.admitted)
        self.assertEqual(decision.remaining, decision.tokens_remaining)
        with self.assertRaises(FrozenInstanceError):
            decision.allowed = False  # type: ignore[misc]

    def test_clear_one_and_all(self):
        limiter = TokenBucketLimiter(1, 1)
        limiter.consume("a", 0)
        limiter.consume("b", 0)
        limiter.clear("a")
        self.assertEqual(limiter.snapshot(), {"b": Fraction(0)})
        self.assertTrue(limiter.consume("a", 0).allowed)
        limiter.clear()
        self.assertEqual(limiter.snapshot(), {})

    def test_empty_key_errors(self):
        limiter = TokenBucketLimiter(1, 1)
        for bad in ("", "  "):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                limiter.consume(bad, 0)

    def test_wrong_key_type_errors(self):
        limiter = TokenBucketLimiter(1, 1)
        for bad in (None, 1, b"x"):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                limiter.consume(bad, 0)  # type: ignore[arg-type]

    def test_rate_validation(self):
        for bad in (0, -1, 0.0):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                TokenBucketLimiter(bad, 1)
        for bad in (True, "1", None, float("inf"), float("nan")):
            with self.subTest(bad=bad), self.assertRaises((TypeError, ValueError)):
                TokenBucketLimiter(bad, 1)

    def test_burst_validation(self):
        for bad in (0, -1):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                TokenBucketLimiter(1, bad)
        for bad in (True, 1.5, "1", None):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                TokenBucketLimiter(1, bad)

    def test_timestamp_validation_and_monotonicity(self):
        limiter = TokenBucketLimiter(1, 2)
        for bad in (-1, Fraction(-1, 2)):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                limiter.consume("k", bad)
        for bad in (True, "0", None, float("inf"), float("nan")):
            with self.subTest(bad=bad), self.assertRaises((TypeError, ValueError)):
                limiter.consume("k", bad)
        limiter.consume("k", 2)
        with self.assertRaises(ValueError):
            limiter.consume("k", 1)

    def test_token_count_validation(self):
        limiter = TokenBucketLimiter(1, 3)
        for bad in (0, -1, 4):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                limiter.consume("k", 0, bad)
        for bad in (True, 1.0, "1", None):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                limiter.consume("k", 0, bad)
        self.assertEqual(limiter.snapshot(), {})

    def test_clear_validates_key(self):
        limiter = TokenBucketLimiter(1, 1)
        with self.assertRaises(TypeError):
            limiter.clear(3)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            limiter.clear("")

    def test_alias_class(self):
        self.assertIs(TokenBucket, TokenBucketLimiter)


if __name__ == "__main__":
    unittest.main()
