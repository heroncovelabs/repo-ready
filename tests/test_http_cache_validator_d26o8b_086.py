import unittest

from repo_ready.http_cache_validator_d26o8b_086 import (
    BYPASS,
    REVALIDATE,
    SERVE_STALE,
    STORE_FRESH,
    current_age,
    decide_action,
    freshness_lifetime,
    parse_cache_control,
)


class TestCache(unittest.TestCase):
    def test_parse_case_insensitive(self):
        cc = parse_cache_control("Max-Age=10, NO-CACHE, Public, Immutable")
        self.assertEqual(cc.max_age, 10)
        self.assertTrue(cc.no_cache and cc.public and cc.immutable)

    def test_s_maxage_override(self):
        cc = parse_cache_control("max-age=10, s-maxage=100")
        self.assertEqual(freshness_lifetime(cc, shared=True), 100)
        self.assertEqual(freshness_lifetime(cc, shared=False), 10)

    def test_no_store_precedence(self):
        cc = parse_cache_control("no-store, max-age=100, public")
        self.assertEqual(decide_action(cc, age=1), BYPASS)
        req = parse_cache_control("no-store")
        self.assertEqual(decide_action(parse_cache_control("max-age=9"), req), BYPASS)

    def test_private_shared(self):
        cc = parse_cache_control("private, max-age=100")
        self.assertEqual(decide_action(cc, shared=True), BYPASS)
        self.assertEqual(decide_action(cc, shared=False), STORE_FRESH)

    def test_swr(self):
        cc = parse_cache_control("max-age=10, stale-while-revalidate=5")
        self.assertEqual(decide_action(cc, age=5), STORE_FRESH)
        self.assertEqual(decide_action(cc, age=12), SERVE_STALE)
        self.assertEqual(decide_action(cc, age=15), REVALIDATE)

    def test_no_cache_revalidate(self):
        cc = parse_cache_control("max-age=100, no-cache")
        self.assertEqual(decide_action(cc, age=1), REVALIDATE)

    def test_malformed(self):
        for h in ("max-age=-5", "max-age=abc", "s-maxage=1.5", "max-age", "max-age=", ",=x"):
            cc = parse_cache_control(h)
            self.assertTrue(cc.errors, h)
            self.assertIsNone(cc.max_age)
            self.assertIsNone(cc.s_maxage)
        self.assertEqual(parse_cache_control(None).errors, [])
        self.assertTrue(parse_cache_control(5).errors)
        self.assertEqual(decide_action(parse_cache_control("max-age=-1"), age=1), REVALIDATE)

    def test_age(self):
        self.assertEqual(current_age(age_header=10, resident_time=5), 15)
        self.assertEqual(current_age(age_header=-3, date_delta=4), 4)


if __name__ == "__main__":
    unittest.main()
