import unittest

from repo_ready.http_cache_validator_d26o8b_174 import (
    BYPASS, REVALIDATE, SERVE_STALE, STORE_FRESH,
    current_age, decide, freshness_lifetime, parse_cache_control,
)


class TestCache(unittest.TestCase):
    def test_case_insensitive(self):
        cc = parse_cache_control("Max-Age=10, PUBLIC, Immutable")
        self.assertEqual(cc.max_age, 10)
        self.assertTrue(cc.public and cc.immutable)

    def test_s_maxage_override(self):
        cc = parse_cache_control("max-age=10, s-maxage=100")
        self.assertEqual(freshness_lifetime(cc, shared=True), 100)
        self.assertEqual(freshness_lifetime(cc, shared=False), 10)

    def test_no_store_precedence(self):
        cc = parse_cache_control("no-store, max-age=100")
        self.assertEqual(decide(cc, age=1), BYPASS)
        self.assertEqual(decide(parse_cache_control("max-age=100"),
                                parse_cache_control("no-store")), BYPASS)

    def test_swr(self):
        cc = parse_cache_control("max-age=10, stale-while-revalidate=5")
        self.assertEqual(decide(cc, age=5), STORE_FRESH)
        self.assertEqual(decide(cc, age=14), SERVE_STALE)
        self.assertEqual(decide(cc, age=16), REVALIDATE)

    def test_private_shared(self):
        cc = parse_cache_control("private, max-age=10")
        self.assertEqual(decide(cc, shared=True), BYPASS)
        self.assertEqual(decide(cc, shared=False), STORE_FRESH)

    def test_no_cache(self):
        self.assertEqual(decide(parse_cache_control("no-cache, max-age=9")), REVALIDATE)

    def test_malformed(self):
        for h in ("max-age=-1", "max-age=abc", "s-maxage=", "max-age", "max-age=1.5"):
            cc = parse_cache_control(h)
            self.assertTrue(cc.malformed, h)
            self.assertIsNone(cc.max_age)
            self.assertEqual(decide(cc, age=0), REVALIDATE)
        self.assertFalse(parse_cache_control(None).malformed)

    def test_age(self):
        self.assertEqual(current_age(age_header=10, date=100, request_time=100,
                                     response_time=100, now=105), 15)
        self.assertEqual(current_age(age_header=-5, now=0), 0)


if __name__ == "__main__":
    unittest.main()
