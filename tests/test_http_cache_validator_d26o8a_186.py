import unittest

from repo_ready.http_cache_validator_d26o8a_186 import (
    BYPASS, REVALIDATE, SERVE_STALE, STORE_FRESH,
    current_age, decide, freshness_lifetime, parse_cache_control,
)


class TestCacheControl(unittest.TestCase):
    def test_parse_case_insensitive(self):
        d = parse_cache_control("Max-Age=60, S-MaxAge=\"120\", PUBLIC, Immutable, No-Cache")
        self.assertEqual((d.max_age, d.s_maxage), (60, 120))
        self.assertTrue(d.public and d.immutable and d.no_cache)
        self.assertEqual(d.errors, [])

    def test_s_maxage_override(self):
        d = parse_cache_control("max-age=10, s-maxage=100")
        self.assertEqual(freshness_lifetime(d, shared=True), 100)
        self.assertEqual(freshness_lifetime(d, shared=False), 10)
        self.assertEqual(decide(None, "max-age=10, s-maxage=100", shared=True, age=50), STORE_FRESH)
        self.assertEqual(decide(None, "max-age=10, s-maxage=100", shared=False, age=50), REVALIDATE)

    def test_no_store_precedence(self):
        self.assertEqual(decide(None, "no-store, max-age=100", shared=False, age=1), BYPASS)
        self.assertEqual(decide("no-store", "max-age=100", shared=True, age=1), BYPASS)

    def test_private_shared(self):
        self.assertEqual(decide(None, "private, max-age=100", shared=True, age=1), BYPASS)
        self.assertEqual(decide(None, "private, max-age=100", shared=False, age=1), STORE_FRESH)

    def test_no_cache(self):
        self.assertEqual(decide(None, "no-cache, max-age=100", shared=False, age=1), REVALIDATE)

    def test_stale_while_revalidate(self):
        h = "max-age=10, stale-while-revalidate=20"
        self.assertEqual(decide(None, h, shared=False, age=5), STORE_FRESH)
        self.assertEqual(decide(None, h, shared=False, age=25), SERVE_STALE)
        self.assertEqual(decide(None, h, shared=False, age=30), REVALIDATE)

    def test_malformed(self):
        for h in ("max-age=-5", "max-age=abc", "max-age=", "max-age", "max-age=1.5"):
            d = parse_cache_control(h)
            self.assertIsNone(d.max_age)
            self.assertTrue(d.errors)
            self.assertEqual(decide(None, h, shared=False, age=0), REVALIDATE)
        d = parse_cache_control("max-age=10, max-age=20")
        self.assertIsNone(d.max_age)
        self.assertTrue(d.errors)
        self.assertTrue(parse_cache_control(", =5").errors)
        self.assertEqual(parse_cache_control(None).errors, [])
        self.assertTrue(parse_cache_control(5).errors)

    def test_current_age(self):
        self.assertEqual(current_age("10", date=100, response_time=100, now=130), 40)
        self.assertEqual(current_age("-3", date=100, response_time=105, now=105), 5)
        self.assertEqual(current_age("x", None, 0, 7), 7)


if __name__ == "__main__":
    unittest.main()
