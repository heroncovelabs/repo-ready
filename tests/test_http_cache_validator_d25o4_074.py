import unittest

from repo_ready.http_cache_validator_d25o4_074 import (
    BYPASS,
    REVALIDATE,
    SERVE_STALE,
    STORE_FRESH,
    current_age,
    decide,
    freshness_lifetime,
    parse_cache_control,
)


class TestParse(unittest.TestCase):
    def test_case_insensitive(self):
        cc = parse_cache_control("Max-Age=60, NO-CACHE, Public, IMMUTABLE")
        self.assertEqual(cc.max_age, 60)
        self.assertTrue(cc.no_cache and cc.public and cc.immutable)

    def test_quoted_value_and_extension(self):
        cc = parse_cache_control('max-age="30", foo="a,b", private')
        self.assertEqual(cc.max_age, 30)
        self.assertEqual(cc.extensions["foo"], "a,b")
        self.assertTrue(cc.private)

    def test_malformed(self):
        for bad in ("max-age=-5", "max-age=abc", "max-age=", "max-age", "s-maxage=1.5"):
            cc = parse_cache_control(bad)
            self.assertIsNone(cc.max_age)
            self.assertIsNone(cc.s_maxage)
            self.assertTrue(cc.errors, bad)

    def test_garbage_does_not_crash(self):
        for v in (None, "", ",,,", "=", '"unterminated', 123):
            parse_cache_control(v)


class TestDecide(unittest.TestCase):
    def test_s_maxage_override(self):
        cc = parse_cache_control("max-age=10, s-maxage=100")
        self.assertEqual(freshness_lifetime(cc, shared=True), 100)
        self.assertEqual(freshness_lifetime(cc, shared=False), 10)
        self.assertEqual(decide(cc, shared=True, age=50), STORE_FRESH)
        self.assertEqual(decide(cc, shared=False, age=50), REVALIDATE)

    def test_no_store_precedence(self):
        cc = parse_cache_control("no-store, max-age=100, public, stale-while-revalidate=50")
        self.assertEqual(decide(cc, age=1), BYPASS)
        self.assertEqual(decide("max-age=100", "no-store", age=1), BYPASS)

    def test_private_in_shared(self):
        self.assertEqual(decide("private, max-age=100", shared=True), BYPASS)
        self.assertEqual(decide("private, max-age=100", shared=False), STORE_FRESH)

    def test_stale_while_revalidate(self):
        cc = parse_cache_control("max-age=10, stale-while-revalidate=5")
        self.assertEqual(decide(cc, age=12), SERVE_STALE)
        self.assertEqual(decide(cc, age=16), REVALIDATE)

    def test_no_cache_and_malformed(self):
        self.assertEqual(decide("no-cache, max-age=100"), REVALIDATE)
        self.assertEqual(decide("max-age=-1"), REVALIDATE)

    def test_current_age(self):
        self.assertEqual(current_age("10", response_time=100, now=105), 15)
        self.assertEqual(current_age("-3", response_time=100, now=100), 0)
        self.assertEqual(current_age("x", response_time=100, now=100, date_value=90), 10)


if __name__ == "__main__":
    unittest.main()
