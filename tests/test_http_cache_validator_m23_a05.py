import unittest

from repo_ready.http_cache_validator_m23_a05 import (
    BYPASS,
    REVALIDATE,
    SERVE_STALE,
    STORE_FRESH,
    current_age,
    decide,
    freshness_lifetime,
    parse_cache_control,
)


class TestCache(unittest.TestCase):
    def test_parse_case_insensitive(self) -> None:
        cc = parse_cache_control("Max-Age=60, PUBLIC, Immutable, S-MaxAge=5")
        self.assertEqual((cc.max_age, cc.s_maxage), (60, 5))
        self.assertTrue(cc.public and cc.immutable)

    def test_smaxage_override(self) -> None:
        cc = parse_cache_control("max-age=10, s-maxage=100")
        self.assertEqual(freshness_lifetime(cc, True), 100)
        self.assertEqual(freshness_lifetime(cc, False), 10)

    def test_no_store_precedence(self) -> None:
        d = decide("max-age=100, no-store", 1)
        self.assertEqual(d.action, BYPASS)
        self.assertEqual(decide("max-age=100", 1, "no-store").action, BYPASS)

    def test_private_in_shared(self) -> None:
        self.assertEqual(decide("private, max-age=9", 1, shared=True).action, BYPASS)
        self.assertEqual(decide("private, max-age=9", 1, shared=False).action, STORE_FRESH)

    def test_stale_while_revalidate(self) -> None:
        h = "max-age=10, stale-while-revalidate=5"
        self.assertEqual(decide(h, 5).action, STORE_FRESH)
        self.assertEqual(decide(h, 12).action, SERVE_STALE)
        self.assertEqual(decide(h, 16).action, REVALIDATE)

    def test_no_cache_and_request_max_age(self) -> None:
        self.assertEqual(decide("no-cache, max-age=9", 1).action, REVALIDATE)
        self.assertEqual(decide("max-age=100", 50, "max-age=10").action, REVALIDATE)

    def test_malformed(self) -> None:
        for bad in ("max-age=-1", "max-age=abc", "max-age=", "max-age", "max-age=1.5"):
            cc = parse_cache_control(bad)
            self.assertIsNone(cc.max_age)
            self.assertEqual(cc.malformed, ("max-age",))
            self.assertEqual(decide(bad, 0).action, REVALIDATE)
        self.assertEqual(parse_cache_control(None).max_age, None)
        self.assertEqual(parse_cache_control(",,").malformed, ())
        cc = parse_cache_control("s-maxage=x, max-age=50")
        self.assertEqual(freshness_lifetime(cc, True), 0)

    def test_current_age(self) -> None:
        self.assertEqual(current_age(110, 100, date=95, age_header=3), 15)
        self.assertEqual(current_age(100, 100, age_header=-4), 0)


if __name__ == "__main__":
    unittest.main()
