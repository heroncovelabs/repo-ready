import unittest

from repo_ready.http_cache_validator_m23_b05 import (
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
    def test_parse_case_insensitive(self) -> None:
        cc = parse_cache_control("Max-Age=60, S-MaxAge=120, NO-Cache, Immutable, Public")
        self.assertEqual((cc.max_age, cc.s_maxage), (60, 120))
        self.assertTrue(cc.no_cache and cc.immutable and cc.public)

    def test_s_maxage_override(self) -> None:
        cc = parse_cache_control("max-age=10, s-maxage=100")
        self.assertEqual(freshness_lifetime(cc, shared=True), 100)
        self.assertEqual(freshness_lifetime(cc, shared=False), 10)
        self.assertEqual(decide(cc, age=50, shared=True), STORE_FRESH)
        self.assertEqual(decide(cc, age=50, shared=False), REVALIDATE)

    def test_no_store_precedence(self) -> None:
        self.assertEqual(decide("no-store, max-age=100, public"), BYPASS)
        self.assertEqual(decide("max-age=100", "no-store"), BYPASS)

    def test_private_bypass_shared_only(self) -> None:
        self.assertEqual(decide("private, max-age=100", shared=True), BYPASS)
        self.assertEqual(decide("private, max-age=100", shared=False), STORE_FRESH)

    def test_no_cache_revalidates(self) -> None:
        self.assertEqual(decide("no-cache, max-age=100"), REVALIDATE)

    def test_stale_while_revalidate(self) -> None:
        h = "max-age=10, stale-while-revalidate=30"
        self.assertEqual(decide(h, age=5), STORE_FRESH)
        self.assertEqual(decide(h, age=30), SERVE_STALE)
        self.assertEqual(decide(h, age=40), REVALIDATE)

    def test_malformed(self) -> None:
        for h in ("max-age=-5", "max-age=abc", "max-age=", "max-age", "max-age=1.5"):
            cc = parse_cache_control(h)
            self.assertIsNone(cc.max_age)
            self.assertTrue(cc.errors)
            self.assertEqual(decide(cc, age=0), REVALIDATE)
        cc = parse_cache_control("max-age=10, s-maxage=-1")
        self.assertEqual(freshness_lifetime(cc), 0)
        self.assertEqual(freshness_lifetime(cc, shared=False), 10)
        self.assertEqual(parse_cache_control(None).errors, [])
        self.assertTrue(parse_cache_control(5).errors)  # type: ignore[arg-type]

    def test_quoted_and_unknown(self) -> None:
        cc = parse_cache_control('foo="a,b", max-age="30", ,')
        self.assertEqual(cc.max_age, 30)
        self.assertEqual(cc.errors, [])

    def test_current_age(self) -> None:
        self.assertEqual(current_age("10", 5), 15)
        self.assertEqual(current_age("-3", 5), 5)
        self.assertEqual(current_age("x"), 0)


if __name__ == "__main__":
    unittest.main()
