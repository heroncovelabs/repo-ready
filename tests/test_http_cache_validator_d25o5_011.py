import unittest

from repo_ready.http_cache_validator_d25o5_011 import (
    BYPASS,
    REVALIDATE,
    SERVE_STALE,
    STORE_FRESH,
    current_age,
    decide,
    freshness_lifetime,
    parse_cache_control,
)


class ParseTests(unittest.TestCase):
    def test_case_insensitive_and_flags(self):
        cc = parse_cache_control('Max-Age=60, NO-CACHE, Immutable, public, Stale-While-Revalidate="30"')
        self.assertEqual(cc.max_age, 60)
        self.assertTrue(cc.no_cache and cc.immutable and cc.public)
        self.assertEqual(cc.stale_while_revalidate, 30)

    def test_malformed_values_do_not_crash(self):
        for bad in ("max-age=-5", "max-age=abc", "max-age=", "max-age", "s-maxage=1.5", ",,=,"):
            cc = parse_cache_control(bad)
            self.assertIsNone(cc.max_age)
            self.assertIsNone(cc.s_maxage)
        self.assertTrue(parse_cache_control("max-age=-5").errors)
        self.assertIsNone(parse_cache_control(None).max_age)
        self.assertTrue(parse_cache_control(42).errors)

    def test_quoted_comma_and_extensions(self):
        cc = parse_cache_control('private="a,b", foo="x,y", max-age=5')
        self.assertTrue(cc.private)
        self.assertEqual(cc.extensions["foo"], "x,y")
        self.assertEqual(cc.max_age, 5)


class DecisionTests(unittest.TestCase):
    def test_s_maxage_overrides_for_shared_only(self):
        cc = parse_cache_control("max-age=10, s-maxage=100")
        self.assertEqual(freshness_lifetime(cc, shared=True), 100)
        self.assertEqual(freshness_lifetime(cc, shared=False), 10)
        self.assertEqual(decide(cc, age=50, shared=True).action, STORE_FRESH)
        self.assertEqual(decide(cc, age=50, shared=False).action, REVALIDATE)

    def test_no_store_precedence(self):
        d = decide("no-store, max-age=1000, immutable, public", age=0)
        self.assertEqual(d.action, BYPASS)
        self.assertEqual(decide("max-age=100", 0, request_header="no-store").action, BYPASS)

    def test_private_bypassed_in_shared_cache(self):
        self.assertEqual(decide("private, max-age=60", 1, shared=True).action, BYPASS)
        self.assertEqual(decide("private, max-age=60", 1, shared=False).action, STORE_FRESH)

    def test_stale_while_revalidate(self):
        hdr = "max-age=10, stale-while-revalidate=20"
        self.assertEqual(decide(hdr, 5).action, STORE_FRESH)
        self.assertEqual(decide(hdr, 20).action, SERVE_STALE)
        self.assertEqual(decide(hdr, 30).action, REVALIDATE)
        self.assertEqual(decide(hdr + ", must-revalidate", 20).action, REVALIDATE)

    def test_no_cache_and_malformed(self):
        self.assertEqual(decide("no-cache, max-age=60", 1).action, REVALIDATE)
        self.assertEqual(decide("max-age=-1", 0).action, REVALIDATE)
        self.assertEqual(decide("max-age=abc", 0).action, REVALIDATE)

    def test_immutable_and_request_directives(self):
        self.assertEqual(decide("max-age=100, immutable", 50, request_header="max-age=0").action, STORE_FRESH)
        self.assertEqual(decide("max-age=100", 50, request_header="max-age=10").action, REVALIDATE)
        self.assertEqual(decide("max-age=100", 50, request_header="min-fresh=60").action, REVALIDATE)
        self.assertEqual(decide("max-age=10", 15, request_header="max-stale=10").action, SERVE_STALE)


class AgeTests(unittest.TestCase):
    def test_current_age(self):
        self.assertEqual(current_age(age_header="10", response_time=100, request_time=98, now=105), 17)
        self.assertEqual(current_age(age_header="-3", response_time=100, request_time=100, now=100), 0)
        self.assertEqual(current_age(age_header="x", response_time=100, request_time=100, now=100), 0)
        self.assertEqual(current_age(response_time=100, request_time=100, now=100, date_value=90), 10)


if __name__ == "__main__":
    unittest.main()
