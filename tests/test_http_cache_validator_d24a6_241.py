import unittest

from repo_ready.http_cache_validator_d24a6_241 import (
    BYPASS, REVALIDATE, SERVE_STALE, STORE_FRESH,
    current_age, decide, freshness_lifetime, parse_cache_control,
)


class ParseTests(unittest.TestCase):
    def test_case_insensitive(self):
        cc = parse_cache_control("Max-Age=60, NO-CACHE, Public, IMMUTABLE")
        self.assertEqual(cc.max_age, 60)
        self.assertTrue(cc.no_cache and cc.public and cc.immutable)

    def test_malformed(self):
        cc = parse_cache_control("max-age=-5, s-maxage=abc, stale-while-revalidate=1.5, =x")
        self.assertIsNone(cc.max_age)
        self.assertIsNone(cc.s_maxage)
        self.assertIsNone(cc.stale_while_revalidate)
        self.assertEqual(len(cc.errors), 4)
        self.assertEqual(parse_cache_control(None).errors, [])
        parse_cache_control(123)


class DecideTests(unittest.TestCase):
    def test_s_maxage_override(self):
        cc = parse_cache_control("max-age=10, s-maxage=100")
        self.assertEqual(freshness_lifetime(cc, shared=True), 100)
        self.assertEqual(freshness_lifetime(cc, shared=False), 10)
        self.assertEqual(decide(cc, 50, shared=True), STORE_FRESH)
        self.assertEqual(decide(cc, 50, shared=False), REVALIDATE)

    def test_no_store_precedence(self):
        cc = parse_cache_control("no-store, no-cache, max-age=100")
        self.assertEqual(decide(cc, 0), BYPASS)

    def test_private_shared(self):
        cc = parse_cache_control("private, max-age=100")
        self.assertEqual(decide(cc, 1, shared=True), BYPASS)
        self.assertEqual(decide(cc, 1, shared=False), STORE_FRESH)

    def test_stale_while_revalidate(self):
        cc = parse_cache_control("max-age=10, stale-while-revalidate=30")
        self.assertEqual(decide(cc, 20), SERVE_STALE)
        self.assertEqual(decide(cc, 41), REVALIDATE)

    def test_no_cache_and_must_revalidate(self):
        self.assertEqual(decide("no-cache, max-age=100", 1), REVALIDATE)
        self.assertEqual(
            decide("max-age=1, must-revalidate, stale-while-revalidate=99", 5), REVALIDATE)

    def test_malformed_is_not_fresh(self):
        self.assertEqual(decide("max-age=-1", 0), REVALIDATE)

    def test_age(self):
        self.assertEqual(current_age("10", 100, 105), 15)
        self.assertEqual(current_age("-3", 100, 105), 5)
        self.assertEqual(current_age("x", 100, 90), 0)


if __name__ == "__main__":
    unittest.main()
