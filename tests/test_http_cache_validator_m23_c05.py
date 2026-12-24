import unittest

from repo_ready.http_cache_validator_m23_c05 import (
    BYPASS,
    REVALIDATE,
    SERVE_STALE,
    STORE_FRESH,
    current_age,
    decide,
    freshness_lifetime,
    parse_cache_control,
)


class TestCacheControl(unittest.TestCase):
    def test_case_insensitive(self):
        cc = parse_cache_control("Max-Age=10, PUBLIC, Immutable")
        self.assertEqual(cc.max_age, 10)
        self.assertTrue(cc.public and cc.immutable)

    def test_s_maxage_override(self):
        cc = parse_cache_control("max-age=10, s-maxage=100")
        self.assertEqual(freshness_lifetime(cc, shared=True), 100)
        self.assertEqual(freshness_lifetime(cc, shared=False), 10)

    def test_no_store_precedence(self):
        cc = parse_cache_control("max-age=100, no-store, no-cache")
        self.assertEqual(decide(cc, age=1), BYPASS)
        self.assertEqual(decide(parse_cache_control("max-age=5"), parse_cache_control("no-store")), BYPASS)

    def test_private_shared(self):
        cc = parse_cache_control("private, max-age=100")
        self.assertEqual(decide(cc, shared=True), BYPASS)
        self.assertEqual(decide(cc, shared=False), STORE_FRESH)

    def test_stale_while_revalidate(self):
        cc = parse_cache_control("max-age=10, stale-while-revalidate=5")
        self.assertEqual(decide(cc, age=9), STORE_FRESH)
        self.assertEqual(decide(cc, age=15), SERVE_STALE)
        self.assertEqual(decide(cc, age=16), REVALIDATE)

    def test_no_cache_and_request_max_age(self):
        self.assertEqual(decide(parse_cache_control("no-cache, max-age=9")), REVALIDATE)
        self.assertEqual(
            decide(parse_cache_control("max-age=100"), parse_cache_control("max-age=5"), age=6),
            REVALIDATE,
        )

    def test_malformed(self):
        for h in ("max-age=-1", "max-age=abc", "s-maxage=", "max-age", "max-age=1.5", "max-age=+5"):
            cc = parse_cache_control(h)
            self.assertIsNone(cc.max_age if "s-" not in h else cc.s_maxage)
            self.assertTrue(cc.errors, h)
        self.assertEqual(decide(parse_cache_control("max-age=x"), age=1), REVALIDATE)
        cc = parse_cache_control(None)
        self.assertEqual(cc.errors, ())
        self.assertEqual(parse_cache_control(",,").errors, ())

    def test_quoted_and_unknown(self):
        cc = parse_cache_control('max-age="30", ext="a,b", foo')
        self.assertEqual(cc.max_age, 30)
        self.assertEqual(cc.unknown, ("ext", "foo"))

    def test_current_age(self):
        self.assertEqual(current_age(age_header=10, date_age=3, resident_time=5), 15)
        self.assertEqual(current_age(age_header=-4), 0)


if __name__ == "__main__":
    unittest.main()
