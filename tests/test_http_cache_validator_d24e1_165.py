import unittest

from repo_ready.http_cache_validator_d24e1_165 import (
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
    def test_case_insensitive(self) -> None:
        cc = parse_cache_control("Max-Age=60, S-MaxAge=120, NO-CACHE, Immutable, PUBLIC")
        self.assertEqual((cc.max_age, cc.s_maxage), (60, 120))
        self.assertTrue(cc.no_cache and cc.immutable and cc.public)

    def test_swr_and_quoted(self) -> None:
        cc = parse_cache_control('max-age="30", stale-while-revalidate=10, ext="a,b"')
        self.assertEqual((cc.max_age, cc.stale_while_revalidate), (30, 10))
        self.assertEqual(cc.extensions["ext"], '"a,b"')

    def test_malformed(self) -> None:
        for h in ("max-age=-5", "max-age=abc", "max-age=", "max-age=1.5", ",,=,", None, ""):
            self.assertIsNone(parse_cache_control(h).max_age)
        self.assertTrue(parse_cache_control("max-age=-5").errors)
        cc = parse_cache_control("max-age=-5, no-store")
        self.assertIsNone(cc.max_age)
        self.assertTrue(cc.no_store)


class TestDecide(unittest.TestCase):
    def test_smaxage_override(self) -> None:
        h = "max-age=10, s-maxage=100"
        self.assertEqual(freshness_lifetime(parse_cache_control(h), shared=True), 100)
        self.assertEqual(freshness_lifetime(parse_cache_control(h), shared=False), 10)
        self.assertEqual(decide(h, age=50, shared=True).action, STORE_FRESH)
        self.assertEqual(decide(h, age=50, shared=False).action, REVALIDATE)

    def test_no_store_precedence(self) -> None:
        self.assertEqual(decide("no-store, max-age=100, immutable", age=0).action, BYPASS)
        self.assertEqual(decide("max-age=100", "no-store").action, BYPASS)

    def test_private_shared(self) -> None:
        self.assertEqual(decide("private, max-age=100", shared=True).action, BYPASS)
        self.assertEqual(decide("private, max-age=100", shared=False).action, STORE_FRESH)

    def test_swr(self) -> None:
        h = "max-age=10, stale-while-revalidate=20"
        self.assertEqual(decide(h, age=15).action, SERVE_STALE)
        self.assertEqual(decide(h, age=40).action, REVALIDATE)
        self.assertEqual(decide(h + ", must-revalidate", age=15).action, REVALIDATE)

    def test_no_cache_and_malformed(self) -> None:
        self.assertEqual(decide("no-cache, max-age=100").action, REVALIDATE)
        self.assertEqual(decide("max-age=-1", age=0).action, REVALIDATE)
        self.assertEqual(decide("max-age=zzz").action, REVALIDATE)

    def test_current_age(self) -> None:
        self.assertEqual(current_age("10", response_time=100, now=105), 15)
        self.assertEqual(current_age("-3", response_time=100, now=105), 5)
        self.assertEqual(current_age("x", response_time=100, now=100, date_value=90), 10)


if __name__ == "__main__":
    unittest.main()
