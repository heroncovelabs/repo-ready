import unittest

from repo_ready.http_cache_validator_d24a6_017 import (
    BYPASS, REVALIDATE, SERVE_STALE, STORE_FRESH,
    current_age, decide, freshness_lifetime, parse_cache_control,
)


class TestCacheValidator(unittest.TestCase):
    def test_case_insensitive_parse(self):
        cc = parse_cache_control("Max-Age=10, NO-Cache, Immutable, PUBLIC")
        self.assertEqual(cc.max_age, 10)
        self.assertTrue(cc.no_cache and cc.immutable and cc.public)

    def test_s_maxage_override(self):
        cc = parse_cache_control("max-age=10, s-maxage=100")
        self.assertEqual(freshness_lifetime(cc, shared=True), 100)
        self.assertEqual(freshness_lifetime(cc, shared=False), 10)
        self.assertEqual(decide("max-age=10, s-maxage=100", age_s=50), STORE_FRESH)
        self.assertEqual(decide("max-age=10, s-maxage=100", shared=False, age_s=50), REVALIDATE)

    def test_no_store_precedence(self):
        self.assertEqual(decide("no-store, max-age=100"), BYPASS)
        self.assertEqual(decide("max-age=100", "no-store"), BYPASS)

    def test_private_shared(self):
        self.assertEqual(decide("private, max-age=100"), BYPASS)
        self.assertEqual(decide("private, max-age=100", shared=False), STORE_FRESH)

    def test_swr(self):
        h = "max-age=10, stale-while-revalidate=5"
        self.assertEqual(decide(h, age_s=12), SERVE_STALE)
        self.assertEqual(decide(h, age_s=15), REVALIDATE)

    def test_no_cache(self):
        self.assertEqual(decide("no-cache, max-age=100"), REVALIDATE)

    def test_malformed(self):
        for h in ("max-age=-5", "max-age=abc", "max-age", "max-age=1.5", "max-age="):
            cc = parse_cache_control(h)
            self.assertIsNone(cc.max_age)
            self.assertTrue(cc.errors)
            self.assertEqual(decide(h, age_s=0), REVALIDATE)
        self.assertEqual(decide(None), REVALIDATE)

    def test_current_age(self):
        self.assertEqual(current_age(10, 4, 2, 3), 15)
        self.assertEqual(current_age(-1, 4), 4)


if __name__ == "__main__":
    unittest.main()
